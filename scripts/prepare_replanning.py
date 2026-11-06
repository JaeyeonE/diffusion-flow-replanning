"""Plan 1105_replanning-budget: H=2 replanning against the reused H=8 baseline.

Read-only by default: finds the 90 completed H=8 baseline conditions (5 tasks x 2 methods x
3 training seeds x K 1/4/16) in the given baseline directories, checks them against the
checkpoint inventory, source manifest, current checkpoints, banks, environment metadata and
the evaluation source under --source-root, and prints the plan. Nothing is written unless
--write-plan names a new, empty experiment directory outside every protected path.

Stages: validation  5 tasks x 2 methods x seed 0 x K 1/4/16, H=2, first 3 validation-bank scenes
        calibration can x 2 methods x seed 0 x K 1/4/16, H=8, first 3 test-bank scenes (timing only)
        main        90 conditions x 50 test-bank scenes at H=2 (4500 episodes)

--worker (default single_gpu, the stages above) writes a fixed split plan into its own root:
  gpu0_transport  validation transport 6/18 -> timing_replay transport H=8 18/900 (GPU0 timing
                  reference only) -> main transport H=2 18/900, on GPU0
  gpu1_other      validation 4 tasks 24/72 -> calibration can 6/18 -> main 4 tasks H=2 72/3600,
                  on the baseline GPU

No GPU, torch or simulator is used. Only the standard library is imported.

    python scripts/prepare_replanning.py --baseline-dir BASE [--baseline-dir BASE2] \
        --checkpoint-inventory .../checkpoint_inventory.json \
        --source-manifest .../source_manifest.json \
        --validation-bank-dir DIR  (reads DIR/<task>/validation.json) \
        --baseline-host HOST --baseline-gpu-name "GPU NAME" [--source-root REPO] \
        [--worker single_gpu|gpu0_transport|gpu1_other] \
        [--write-plan EXPERIMENTS/1105_replanning-budget]
"""
import sys

sys.dont_write_bytecode = True  # never leave __pycache__ in the evaluated source tree

import argparse  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import struct  # noqa: E402

EXPERIMENT_ID = "1105_replanning-budget"
REPO_ROOT = Path(__file__).resolve().parents[1]

ENV_TO_TASK = {"PickPlaceCan": "can", "NutAssemblySquare": "square", "Lift": "lift",
               "ToolHang": "tool_hang", "TwoArmTransport": "transport"}
TASKS = ("can", "square", "lift", "tool_hang", "transport")
METHODS = {"diffusion": "ddim", "flow": "euler"}   # unchanged sampler per method
TRAIN_SEEDS = (0, 1, 2)
KS = (1, 4, 16)
H_NEW, H_BASE = 2, 8
EPISODES = 50
WARMUP_CALLS = 10
# Fixed for every stage; children inherit these on top of the caller's environment.
FIXED_ENV = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1",
             "NVIDIA_TF32_OVERRIDE": "0"}
STAGES = ("validation", "calibration", "main")   # single_gpu stages
ALL_STAGES = ("validation", "calibration", "timing_replay", "main")
# stage: (tasks, train seeds, H, episodes = first N scenes of the stage bank)
STAGE_SPECS = {"validation": (TASKS, (0,), H_NEW, 3),
               "calibration": (("can",), (0,), H_BASE, 3),
               "timing_replay": (("transport",), TRAIN_SEEDS, H_BASE, EPISODES),
               "main": (TASKS, TRAIN_SEEDS, H_NEW, EPISODES)}
STAGE_COUNTS = {"validation": (30, 90), "calibration": (6, 18), "main": (90, 4500)}
# Fixed two-GPU split. Each worker plan lives in its own experiment root; stages run in this order.
OTHER_TASKS = tuple(t for t in TASKS if t != "transport")
WORKERS = {"single_gpu": {"validation": TASKS, "calibration": ("can",), "main": TASKS},
           "gpu0_transport": {"validation": ("transport",), "timing_replay": ("transport",),
                              "main": ("transport",)},
           "gpu1_other": {"validation": OTHER_TASKS, "calibration": ("can",), "main": OTHER_TASKS}}
WORKER_COUNTS = {"single_gpu": STAGE_COUNTS,
                 "gpu0_transport": {"validation": (6, 18), "timing_replay": (18, 900), "main": (18, 900)},
                 "gpu1_other": {"validation": (24, 72), "calibration": (6, 18), "main": (72, 3600)}}
GPU0_UUID = "GPU-bad6ad7d-070f-3415-b752-9d0096a7b44a"   # read-only check on the baseline host
# run_config fields that must equal the baseline (H and, for derived banks, the bank differ).
SAME_AS_BASELINE = ("method", "sampler", "steps", "train_seed", "checkpoint", "checkpoint_sha256",
                    "plugin", "horizon", "device", "base_seed")
SOURCE_DIRS = ("policy_study/", "policy_models/")
INVENTORY_KEYS = ("task", "method", "train_seed", "checkpoint", "sha256")


class BlockedError(RuntimeError):
    """A condition, input or gate that must be resolved by a person; never retried."""


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        raise BlockedError(f"{path}: unreadable JSON ({exc})") from exc


def read_jsonl(path):
    records = []
    try:
        with open(path) as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    raise BlockedError(f"{path}:{n}: blank line")
                records.append(json.loads(line))
    except ValueError as exc:
        raise BlockedError(f"{path}: malformed JSONL ({exc})") from exc
    return records


def positive_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def overlaps(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def condition_name(task, method, seed, k, h):
    return f"{task}_{method}_seed{seed}_k{k}_h{h}"


def stage_matrix(stage, worker="single_gpu"):
    tasks, seeds, h, n = STAGE_SPECS[stage]
    wanted = WORKERS[worker].get(stage, ())
    return [(t, m, s, k, h, n) for t, m, s, k in itertools.product(tasks, METHODS, seeds, KS) if t in wanted]


def worker_stages(worker):
    return tuple(s for s in ALL_STAGES if s in WORKERS[worker])


def worker_hardware(baseline_hardware, worker):
    """Same host/GPU model as the baseline; gpu0_transport runs on GPU0, the others on the baseline GPU."""
    return dict(baseline_hardware,
                gpu_uuid=GPU0_UUID if worker == "gpu0_transport" else baseline_hardware["gpu_uuid"])


def check_worker_split():
    """The two worker main stages are disjoint and together are exactly the single_gpu main stage."""
    a, b = (set(stage_matrix("main", w)) for w in ("gpu0_transport", "gpu1_other"))
    if a & b or a | b != set(stage_matrix("main")) or len(a | b) != 90:
        raise BlockedError("worker main H=2 matrices must be disjoint and cover the 90 conditions")


def meta_path(jsonl):
    return Path(str(jsonl) + ".meta.json")


# ---------------------------------------------------------------- completed condition check

def verify_output(jsonl, expect, bank_ids):
    """Raise BlockedError unless jsonl + meta are a normally finished, error-free condition.

    expect: run_config fields every record and the meta must carry (must include steps=K).
    bank_ids: initial_state_id order of the bank; the record count must equal it exactly.
    """
    jsonl, mpath = Path(jsonl), meta_path(jsonl)
    if not jsonl.is_file() or not mpath.is_file():
        raise BlockedError(f"{jsonl}: output or .meta.json missing")
    meta = read_json(mpath)
    if meta.get("status") != "complete":
        raise BlockedError(f"{mpath}: status {meta.get('status')!r} != 'complete'")
    n = len(bank_ids)
    s = meta.get("summary") or {}
    got = (s.get("attempted"), s.get("valid"), s.get("errors"), s.get("artifact_errors"),
           s.get("comparison_complete"))
    if got != (n, n, 0, 0, True):
        raise BlockedError(f"{mpath}: summary attempted/valid/errors/artifact_errors/complete={got}, "
                           f"expected ({n}, {n}, 0, 0, True)")
    rc = meta.get("run_config") or {}
    for key, value in expect.items():
        if rc.get(key) != value:
            raise BlockedError(f"{mpath}: run_config.{key}={rc.get(key)!r} != {value!r}")
    records = read_jsonl(jsonl)
    if len(records) != n:
        raise BlockedError(f"{jsonl}: {len(records)} episodes, expected exactly {n}")
    k = expect["steps"]
    for i, (rec, sid) in enumerate(zip(records, bank_ids)):
        where = f"{jsonl} episode {i}"
        if rec.get("initial_state_id") != sid or rec.get("episode_seed") != rc.get("base_seed", 0) + i:
            raise BlockedError(f"{where}: initial state / episode seed order differs from the bank")
        if (rec.get("status") != "ok" or rec.get("error") is not None or rec.get("artifact_errors") != []
                or rec.get("comparison_complete") is not True):
            raise BlockedError(f"{where}: status {rec.get('status')!r}, error {rec.get('error')!r}, "
                               f"artifact_errors {rec.get('artifact_errors')!r}")
        if rec.get("timing") != "comparable":
            raise BlockedError(f"{where}: timing {rec.get('timing')!r} (video on or no warmup)")
        for key, value in expect.items():
            if rec.get(key) != value:
                raise BlockedError(f"{where}: {key}={rec.get(key)!r} != {value!r}")
        calls, lat = rec.get("n_calls"), rec.get("latency_s_per_call")
        if (not isinstance(calls, int) or isinstance(calls, bool) or calls < 1
                or rec.get("nfe_per_call") != [k] * calls or rec.get("nfe_total") != k * calls):
            raise BlockedError(f"{where}: measured NFE per call is not K={k} over n_calls={calls!r}")
        if not isinstance(lat, list) or len(lat) != calls or not all(positive_number(x) for x in lat):
            raise BlockedError(f"{where}: latency_s_per_call must be {calls} finite positive values")
    return meta, records


# ---------------------------------------------------------------- baseline

def _baseline_key(meta):
    rc = meta.get("run_config") or {}
    task = ENV_TO_TASK.get((meta.get("env_metadata") or {}).get("env_name"))
    return task, rc.get("method"), rc.get("train_seed"), rc.get("steps"), rc.get("action_horizon")


def _load_bank(path, cache):
    path = str(path)
    if path not in cache:
        if not Path(path).is_file():
            raise BlockedError(f"initial-state bank missing: {path}")
        raw = Path(path).read_bytes()
        try:
            bank = json.loads(raw)
        except ValueError as exc:
            raise BlockedError(f"{path}: unreadable bank ({exc})") from exc
        ids = [e.get("id") for e in bank.get("entries", [])]
        if bank.get("format") != "policy_study.bank.v1" or not ids or len(set(ids)) != len(ids):
            raise BlockedError(f"{path}: not a valid policy_study.bank.v1 bank")
        cache[path] = (bank, sha256_bytes(raw), ids)
    return cache[path]


def state_hash(entry):
    """Same bytes as policy_study.cli._state_hash (float64 of the flat MuJoCo state)."""
    s = entry.get("states") if isinstance(entry, dict) else None
    if not isinstance(s, list) or not s or not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                   for x in s):
        raise BlockedError("bank entry states must be a non-empty flat list of numbers")
    return sha256_bytes(struct.pack(f"<{len(s)}d", *s))


def _checkpoint_sha(path, cache):
    path = str(path)
    if path not in cache:
        if not Path(path).is_file():
            raise BlockedError(f"checkpoint missing: {path}")
        cache[path] = sha256_file(path)
    return cache[path]


def check_inventory(path, models):
    """Exactly the 30 rows (task, method, train_seed) -> checkpoint path and sha256 of the baseline."""
    rows = read_json(path)
    if not isinstance(rows, list) or len(rows) != len(models) or not all(isinstance(r, dict) for r in rows):
        raise BlockedError(f"{path}: expected a JSON list of {len(models)} checkpoint rows")
    listed = {}
    for r in rows:
        if any(key not in r for key in INVENTORY_KEYS):
            raise BlockedError(f"{path}: row lacks {INVENTORY_KEYS}: {r}")
        listed.setdefault((r["task"], r["method"], r["train_seed"]), []).append((r["checkpoint"], r["sha256"]))
    for key, (ckpt, sha, _) in sorted(models.items()):
        if listed.get(key) != [(ckpt, sha)]:
            raise BlockedError(f"{path}: {key} lists {listed.get(key)}, baseline used [({ckpt!r}, {sha!r})]")


def check_source(source_root, manifest, chosen):
    """Every policy_study/policy_models file of the source manifest and every policy_study file
    hashed by the baseline runs must be byte-identical under source_root. Files added later
    (orchestration, analysis) are not part of the baseline and are not compared."""
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if isinstance(files, list):
        files = {r.get("path"): r.get("sha256") for r in files if isinstance(r, dict)}
    if not isinstance(files, dict):
        raise BlockedError("source manifest has no files list")
    expected = {}
    for rel, sha in files.items():
        if isinstance(rel, str) and rel.startswith(SOURCE_DIRS):
            expected.setdefault(rel, set()).add(sha.get("sha256") if isinstance(sha, dict) else sha)
    if not all(any(rel.startswith(d) for rel in expected) for d in SOURCE_DIRS):
        raise BlockedError(f"source manifest lists no {' / '.join(SOURCE_DIRS)} files")
    commits = set()
    for mpath, _, meta in chosen.values():
        rt = meta.get("runtime") or {}
        commits.add(rt.get("git_commit") or "unknown")
        impl = rt.get("implementation_sha256")
        if not isinstance(impl, dict) or not impl:
            raise BlockedError(f"{mpath}: runtime.implementation_sha256 missing")
        for name, sha in impl.items():
            expected.setdefault(f"policy_study/{name}", set()).add(sha)
    src = Path(source_root).resolve()
    current, diffs = {}, []
    for rel in sorted(expected):
        current[rel] = sha256_file(src / rel) if (src / rel).is_file() else None
        if expected[rel] != {current[rel]}:
            diffs.append(rel)
    if diffs:
        raise BlockedError(f"evaluation source under {src} differs from the baseline runs / source "
                           f"manifest: {', '.join(diffs)}")
    return current, sorted(commits)


def check_validation_banks(vdir, tasks, cache):
    n = STAGE_SPECS["validation"][3]
    for task, info in tasks.items():
        path = Path(vdir) / task / "validation.json"
        vbank, vsha, vids = _load_bank(path, cache)
        test = _load_bank(info["bank"], cache)[0]
        if vbank.get("split") != "validation" or vbank.get("env_metadata") != info["env_metadata"]:
            raise BlockedError(f"{path}: split must be 'validation' with the baseline env_metadata")
        if len(vids) < n:
            raise BlockedError(f"{path}: fewer than {n} entries")
        overlap = {state_hash(e) for e in vbank["entries"]} & {state_hash(e) for e in test["entries"]}
        if overlap:
            raise BlockedError(f"{path}: {len(overlap)} physical states overlap the test bank {info['bank']}")
        info.update(validation_bank=str(path.resolve()), validation_bank_sha256=vsha)


def check_baseline(baseline_dirs, inventory_path, manifest_path, validation_bank_dir, source_root=REPO_ROOT,
                   path_mapper=lambda path: path):
    """Select and verify the 90 reused H=8 baseline conditions. Read-only."""
    wanted = set(itertools.product(TASKS, METHODS, TRAIN_SEEDS, KS, (H_BASE,)))
    candidates = {key: [] for key in wanted}
    for base in baseline_dirs:
        if not Path(base).is_dir():
            raise BlockedError(f"baseline directory missing: {base}")
        for mpath in sorted(Path(base).rglob("*.meta.json")):
            key = _baseline_key(read_json(mpath))
            if key in candidates:
                candidates[key].append(mpath)

    banks, ckpts, chosen, ignored, problems = {}, {}, {}, [], []
    for key in sorted(wanted):
        task, method, seed, k, h = key
        complete = []
        for mpath in candidates[key]:
            jsonl = Path(str(mpath)[:-len(".meta.json")])
            try:
                meta = read_json(mpath)
                rc = meta["run_config"]
                bank, bank_sha, ids = _load_bank(path_mapper(rc["bank"]), banks)
                if bank_sha != rc.get("bank_sha256"):
                    raise BlockedError(f"{mpath}: bank {rc['bank']} sha256 changed since the baseline run")
                if bank.get("split") != "test" or bank.get("env_metadata") != meta.get("env_metadata"):
                    raise BlockedError(f"{mpath}: bank split/env_metadata differ from the baseline run")
                if len(ids) != EPISODES:
                    raise BlockedError(f"{rc['bank']}: {len(ids)} entries, expected {EPISODES}")
                if rc.get("sampler") != METHODS[method]:
                    raise BlockedError(f"{mpath}: sampler {rc.get('sampler')!r} != {METHODS[method]!r}")
                if rc.get("device") not in ("cuda", "cuda:0"):
                    raise BlockedError(f"{mpath}: baseline device {rc.get('device')!r} is not a GPU run")
                am = meta.get("adapter_metadata") or {}
                if am.get("checkpoint_sha256", rc.get("checkpoint_sha256")) != rc.get("checkpoint_sha256"):
                    raise BlockedError(f"{mpath}: adapter and run_config checkpoint sha256 differ")
                if _checkpoint_sha(path_mapper(rc["checkpoint"]), ckpts) != rc.get("checkpoint_sha256"):
                    raise BlockedError(f"{mpath}: checkpoint {rc['checkpoint']} sha256 changed since the baseline run")
                expect = {"method": method, "steps": k, "action_horizon": h, "train_seed": seed,
                          "checkpoint_sha256": rc["checkpoint_sha256"], "bank_sha256": bank_sha}
                verify_output(jsonl, expect, ids)
                complete.append((mpath, jsonl, meta))
            except (BlockedError, KeyError, TypeError) as exc:
                ignored.append(f"{mpath}: {exc}")
        if len(complete) != 1:
            problems.append(f"{condition_name(task, method, seed, k, h)}: {len(complete)} complete baseline "
                            f"conditions found ({len(candidates[key])} candidates); need exactly 1")
            continue
        chosen[key] = complete[0]
    if problems:
        raise BlockedError("baseline incomplete or ambiguous:\n  " + "\n  ".join(problems + ignored))

    # per-task consistency: one bank, horizon, base_seed, device and env for all 18 conditions
    tasks = {}
    for (task, method, seed, k, h), (_, _, meta) in chosen.items():
        rc = meta["run_config"]
        shared = {"bank": str(path_mapper(rc["bank"])), "bank_sha256": rc["bank_sha256"], "horizon": rc["horizon"],
                  "base_seed": rc["base_seed"], "device": rc["device"],
                  "env_metadata": meta["env_metadata"]}
        if tasks.setdefault(task, shared) != shared:
            raise BlockedError(f"{task}: baseline conditions disagree on bank/horizon/base_seed/device/env")
    per_model = {}
    for (task, method, seed, k, h), (_, _, meta) in chosen.items():
        rc = meta["run_config"]
        model = (rc["checkpoint"], rc["checkpoint_sha256"], rc.get("plugin"))
        if per_model.setdefault((task, method, seed), model) != model:
            raise BlockedError(f"{task} {method} seed{seed}: checkpoint/plugin differ across K")

    check_inventory(inventory_path, per_model)
    manifest = read_json(manifest_path)
    gpu_uuid = manifest.get("gpu_uuid") if isinstance(manifest, dict) else None
    if not isinstance(gpu_uuid, str) or not gpu_uuid.startswith("GPU-"):
        raise BlockedError(f"{manifest_path}: gpu_uuid of the baseline GPU missing ({gpu_uuid!r})")
    code_sha256, commits = check_source(source_root, manifest, chosen)
    check_validation_banks(validation_bank_dir, tasks, banks)

    inputs = {"checkpoint_inventory": {"path": str(Path(inventory_path).resolve()),
                                       "sha256": sha256_file(inventory_path)},
              "source_manifest": {"path": str(Path(manifest_path).resolve()), "sha256": sha256_file(manifest_path)}}
    for task, info in tasks.items():
        inputs[f"validation_bank:{task}"] = {"path": info["validation_bank"], "sha256": info["validation_bank_sha256"]}
    protected = {Path(source_root).resolve(), Path(validation_bank_dir).resolve(),
                 Path(inventory_path).resolve().parent, Path(manifest_path).resolve().parent,
                 *(Path(b).resolve() for b in baseline_dirs),
                 *(Path(path_mapper(c)).resolve().parent for c, _, _ in per_model.values())}
    return {"chosen": chosen, "tasks": tasks, "models": per_model, "ignored": ignored, "inputs": inputs,
            "gpu_uuid": gpu_uuid, "source_root": str(Path(source_root).resolve()), "code_sha256": code_sha256,
            "protected": sorted(map(str, protected)), "baseline_git_commits": commits}


# ---------------------------------------------------------------- plan

def _derived_bank(path, sha, stage, n):
    bank, got, _ = _load_bank(path, {})
    if got != sha:
        raise BlockedError(f"{path}: sha256 changed")
    derived = dict(bank, entries=bank["entries"][:n],
                   derived_from={"path": str(path), "sha256": sha, "first_entries": n,
                                 "stage": stage, "experiment_id": EXPERIMENT_ID})
    data = (json.dumps(derived) + "\n").encode()
    return data, sha256_bytes(data), [e["id"] for e in derived["entries"]]


def build_plan(baseline, baseline_hardware, worker="single_gpu"):
    """Returns (plan dict, {relative bank path: bytes}) without touching the filesystem.
    Only new derived banks are produced; source banks are never modified."""
    if worker not in WORKERS:
        raise BlockedError(f"unknown worker {worker!r}")
    check_worker_split()
    stages, counts = worker_stages(worker), WORKER_COUNTS[worker]
    chosen, tasks = baseline["chosen"], baseline["tasks"]
    files, conditions, derived, cache = {}, [], {}, {}
    for stage, src in (("validation", "validation_bank"), ("calibration", "bank")):
        _, _, _, n = STAGE_SPECS[stage]
        for task in WORKERS[worker].get(stage, ()):
            data, sha, ids = _derived_bank(tasks[task][src], tasks[task][src + "_sha256"], stage, n)
            rel = f"{stage}/banks/{task}.json"
            files[rel] = data
            derived[(stage, task)] = (rel, sha, ids)

    for stage in stages:
        for task, method, seed, k, h, n in stage_matrix(stage, worker):
            if stage in ("main", "timing_replay"):  # the unchanged 50-scene baseline test bank
                bank, bank_sha = tasks[task]["bank"], tasks[task]["bank_sha256"]
                _, got, ids = _load_bank(bank, cache)
                if got != bank_sha:
                    raise BlockedError(f"{bank}: sha256 changed")
            else:
                bank, bank_sha, ids = derived[(stage, task)]
            meta_path_, jsonl, meta = chosen[(task, method, seed, k, H_BASE)]
            rc = meta["run_config"]
            name = condition_name(task, method, seed, k, h)
            conditions.append({
                "stage": stage, "name": name, "task": task, "method": method,
                "sampler": rc["sampler"], "plugin": rc.get("plugin"), "train_seed": seed, "steps": k,
                "action_horizon": h, "episodes": len(ids), "checkpoint": rc["checkpoint"],
                "checkpoint_sha256": rc["checkpoint_sha256"], "bank": bank, "bank_sha256": bank_sha,
                "bank_ids": ids, "horizon": rc["horizon"], "base_seed": rc["base_seed"],
                "device": rc["device"], "warmup_calls": WARMUP_CALLS,
                "out": f"{stage}/outputs/{name}.jsonl",
                "artifact_dir": f"{stage}/artifacts/{name}" if stage == "validation" else None,
                "baseline": {"meta": str(meta_path_), "meta_sha256": sha256_file(meta_path_),
                             "jsonl": str(jsonl), "jsonl_sha256": sha256_file(jsonl)}})

    if len(conditions) != sum(c for c, _ in counts.values()):
        raise BlockedError(f"{worker} plan has conditions outside its stages")
    for stage, (n_cond, n_ep) in counts.items():
        conds = [c for c in conditions if c["stage"] == stage]
        if (len(conds), sum(c["episodes"] for c in conds)) != (n_cond, n_ep):
            raise BlockedError(f"{stage} plan must be {n_cond} conditions / {n_ep} episodes")
    descriptions = {
        "validation": "H=2 smoke on the first 3 validation-bank scenes (disjoint from test); "
                      "execution length, per-step observation refresh, NFE=K; not analyzed",
        "calibration": "Can only, H=8, first 3 test-bank scenes: per-call latency median vs "
                       "the same baseline scenes; timing only, no guarantee for long-horizon "
                       "tasks or Transport; never replaces baseline success",
        "timing_replay": "Transport H=8 x seeds 0/1/2 x K 1/4/16 on the 50 baseline test scenes, rerun on "
                         "GPU0; only a same-GPU timing reference for the GPU0 H=2 runs; never replaces the "
                         "reused GPU1 H=8 baseline success",
        "main": "H=2 x K 1/4/16, paired with the reused H=8 baseline"}
    plan = {
        "experiment_id": EXPERIMENT_ID,
        "worker": worker,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "design": {"tasks": list(TASKS), "methods": METHODS, "train_seeds": list(TRAIN_SEEDS),
                   "ks": list(KS), "action_horizon_new": H_NEW, "action_horizon_reused": H_BASE,
                   "episodes_per_condition": EPISODES, "retraining": False,
                   "stage_counts": {s: {"conditions": c, "episodes": e} for s, (c, e) in counts.items()},
                   "reused_baseline_conditions": 90, "reused_baseline_episodes": 4500},
        "fixed": {"env": FIXED_ENV, "warmup_calls": WARMUP_CALLS, "video": False},
        "stages": {s: descriptions[s] for s in stages},
        "baseline_hardware": baseline_hardware,
        "execution_hardware": worker_hardware(baseline_hardware, worker),
        "source_root": baseline["source_root"],
        "protected": baseline["protected"],
        "inputs": baseline["inputs"],
        "source_check": {"baseline_git_commits": baseline["baseline_git_commits"]},
        "code_sha256": baseline["code_sha256"],
        "tasks": {t: {k: v for k, v in info.items() if k != "env_metadata"} for t, info in tasks.items()},
        "conditions": conditions,
    }
    return plan, files


def check_experiment_dir(exp_dir, protected):
    exp_dir = Path(exp_dir).resolve()
    if exp_dir.name != EXPERIMENT_ID:
        raise BlockedError(f"experiment directory must be named {EXPERIMENT_ID}, got {exp_dir.name}")
    for p in protected:
        if overlaps(exp_dir, p):
            raise BlockedError(f"experiment directory {exp_dir} overlaps protected path {p}")
    return exp_dir


def write_plan(exp_dir, plan, files):
    if exp_dir.exists() and any(exp_dir.iterdir()):
        raise BlockedError(f"{exp_dir} exists and is not empty; refusing to overwrite a plan")
    exp_dir.mkdir(parents=True, exist_ok=True)
    for rel, data in files.items():
        path = exp_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "xb") as f:
            f.write(data)
    with open(exp_dir / "plan.json", "x") as f:
        json.dump(plan, f, indent=2)
        f.write("\n")


def print_plan(plan, baseline, out=None):
    stages = worker_stages(plan["worker"])
    by_stage = {s: [c for c in plan["conditions"] if c["stage"] == s] for s in stages}
    print(f"{EXPERIMENT_ID} plan, worker {plan['worker']} (read-only unless --write-plan)", file=out)
    for s in stages:
        conds = by_stage[s]
        print(f"  {s:<11} {len(conds):>3} conditions, {sum(c['episodes'] for c in conds):>5} episodes", file=out)
    print(f"  reused H={H_BASE} baseline: 90 conditions, 4500 episodes (no retraining)", file=out)
    print(f"  fixed env: {plan['fixed']['env']}, warmup {WARMUP_CALLS}, video off", file=out)
    print(f"  source root: {plan['source_root']} ({len(plan['code_sha256'])} baseline files hash-checked)", file=out)
    print(f"  baseline GPU: {plan['baseline_hardware']}", file=out)
    print(f"  execution GPU: {plan['execution_hardware']}", file=out)
    if "calibration" in stages:
        print("  calibration: Can only; no timing guarantee for long-horizon tasks or Transport", file=out)
    if "timing_replay" in stages:
        print("  timing_replay: GPU0 H=8 Transport timing reference only; baseline success is not replaced",
              file=out)
    for task, info in plan["tasks"].items():
        print(f"  {task}: bank {info['bank']} sha256 {info['bank_sha256'][:12]} horizon {info['horizon']} "
              f"base_seed {info['base_seed']}; validation {info['validation_bank']}", file=out)
    print(f"  baseline git commits: {plan['source_check']['baseline_git_commits']}", file=out)
    if baseline["ignored"]:
        print(f"  ignored {len(baseline['ignored'])} non-complete baseline candidates:", file=out)
        for line in baseline["ignored"]:
            print(f"    {line}", file=out)
    for s in stages:
        print(f"[{s}]", file=out)
        for c in by_stage[s]:
            print(f"  {c['name']} episodes={c['episodes']} -> {c['out']}", file=out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--baseline-dir", action="append", required=True,
                   help="directory searched for completed H=8 .jsonl/.meta.json (repeatable)")
    p.add_argument("--checkpoint-inventory", required=True, help="JSON list of 30 checkpoint rows")
    p.add_argument("--source-manifest", required=True, help="baseline source manifest (files, gpu_uuid)")
    p.add_argument("--validation-bank-dir", required=True, help="reads DIR/<task>/validation.json")
    p.add_argument("--source-root", default=str(REPO_ROOT), help="evaluation source tree used by the runs")
    p.add_argument("--baseline-host", required=True, help="host of the baseline timing runs")
    p.add_argument("--baseline-gpu-name", required=True, help="GPU model of the baseline timing runs")
    p.add_argument("--write-plan", metavar="EXPERIMENT_DIR",
                   help=f"create a new, empty .../{EXPERIMENT_ID} with plan.json and derived stage banks")
    p.add_argument("--worker", choices=tuple(WORKERS), default="single_gpu",
                   help="fixed worker plan; each worker needs its own --write-plan root")
    a = p.parse_args(argv)
    try:
        baseline = check_baseline(a.baseline_dir, a.checkpoint_inventory, a.source_manifest,
                                  a.validation_bank_dir, a.source_root)
        plan, files = build_plan(baseline, {"host": a.baseline_host, "gpu_name": a.baseline_gpu_name,
                                            "gpu_uuid": baseline["gpu_uuid"]}, a.worker)
        print_plan(plan, baseline)
        if a.write_plan:
            exp_dir = check_experiment_dir(a.write_plan, plan["protected"])
            write_plan(exp_dir, plan, files)
            print(f"wrote {exp_dir / 'plan.json'}")
    except BlockedError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
