"""Select and verify the reused H=8 baseline (read-only).

Finds the 90 completed H=8 conditions of the shared design, checks them against the checkpoint
inventory, source manifest, current checkpoints, banks, environment metadata and the evaluation
source tree, and derives the first scenes of a bank for small stages. Standard library only.
"""
import itertools
import json
from pathlib import Path
import struct

from .common import BlockedError, read_json, sha256_bytes, sha256_file
from .design import (ENV_TO_TASK, EPISODES, H_BASE, KS, METHODS, SAMPLERS, TASKS, TRAIN_SEEDS,
                     VALIDATION_EPISODES, condition_name)
from .evaluation import verify_output

REPO_ROOT = Path(__file__).resolve().parents[1]   # source checkout containing this package
SOURCE_DIRS = ("policy_study/", "policy_models/")
INVENTORY_KEYS = ("task", "method", "train_seed", "checkpoint", "sha256")


def _baseline_key(meta):
    rc = meta.get("run_config") or {}
    task = ENV_TO_TASK.get((meta.get("env_metadata") or {}).get("env_name"))
    return task, rc.get("method"), rc.get("train_seed"), rc.get("steps"), rc.get("action_horizon")


def load_bank(path, cache):
    """(bank, sha256 of its bytes, entry ids) of a policy_study.bank.v1 file, memoized in cache."""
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


def derived_bank(path, sha, stage, n, experiment_id):
    """First n entries of a hash-checked bank as new bytes; the source bank is never modified."""
    bank, got, _ = load_bank(path, {})
    if got != sha:
        raise BlockedError(f"{path}: sha256 changed")
    derived = dict(bank, entries=bank["entries"][:n],
                   derived_from={"path": str(path), "sha256": sha, "first_entries": n,
                                 "stage": stage, "experiment_id": experiment_id})
    data = (json.dumps(derived) + "\n").encode()
    return data, sha256_bytes(data), [e["id"] for e in derived["entries"]]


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
    n = VALIDATION_EPISODES
    for task, info in tasks.items():
        path = Path(vdir) / task / "validation.json"
        vbank, vsha, vids = load_bank(path, cache)
        test = load_bank(info["bank"], cache)[0]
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
    """Select and verify the 90 reused H=8 baseline conditions. Read-only.

    path_mapper relocates recorded checkpoint/bank paths (H200 --map); recorded sidecars are unchanged.
    """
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
                bank, bank_sha, ids = load_bank(path_mapper(rc["bank"]), banks)
                if bank_sha != rc.get("bank_sha256"):
                    raise BlockedError(f"{mpath}: bank {rc['bank']} sha256 changed since the baseline run")
                if bank.get("split") != "test" or bank.get("env_metadata") != meta.get("env_metadata"):
                    raise BlockedError(f"{mpath}: bank split/env_metadata differ from the baseline run")
                if len(ids) != EPISODES:
                    raise BlockedError(f"{rc['bank']}: {len(ids)} entries, expected {EPISODES}")
                if rc.get("sampler") != SAMPLERS[method]:
                    raise BlockedError(f"{mpath}: sampler {rc.get('sampler')!r} != {SAMPLERS[method]!r}")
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
