"""Stage-gated launcher for 1105_replanning-budget (written by scripts/prepare_replanning.py).

Default is a read-only status/dry run. Stages are separate and run in order:

    validation   H=2 smoke, 5 tasks x 2 methods x K 1/4/16, 3 validation scenes; --write-receipt validation
    calibration  Can H=8 latency on the first 3 baseline test scenes; requires the validation
                 receipt; then --write-receipt calibration
    main         90 H=2 conditions x 50 episodes; requires both receipts

Split worker plans (plan.worker, from prepare --worker) run only their own stages, in order:
gpu0_transport validation -> timing_replay (Transport H=8 on the 50 test scenes; receipt holds
output hashes, no latency tolerance) -> main; gpu1_other validation -> calibration -> main.
Allocation is checked against plan.execution_hardware.

Receipts are never trusted as a flag: every gate re-audits the receipted outputs and
artifacts and requires the recomputed checks to equal the receipt.

--execute launches one stage sequentially through ``python -m policy_study.cli evaluate``
from the plan's source root. It requires --gpu-allocation, an unexpired document confirming
exclusive use of the plan's execution GPU (CUDA_VISIBLE_DEVICES must be exactly its UUID) on
the baseline host, and an interpreter whose package versions equal the baseline runtime
(queried on CPU before any GPU work). Each subprocess gets an exclusive log and an exit
receipt. Completed conditions (exact episode count, normal metadata, exit 0) are skipped;
partial, failed, interrupted or mismatching conditions block the stage. Nothing is
overwritten, deleted or retried automatically.
"""
import sys

sys.dont_write_bytecode = True  # before importing project modules: no __pycache__ in the source tree

import argparse  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_replanning import (  # noqa: E402
    ALL_STAGES, EXPERIMENT_ID, FIXED_ENV, METHODS, WARMUP_CALLS, WORKERS, SAME_AS_BASELINE, BlockedError,
    condition_name, meta_path, overlaps, positive_number, read_json, read_jsonl, sha256_file,
    stage_matrix, verify_output, worker_hardware, worker_stages)

LOCK_NAME = ".gpu_run.lock"
RUN_KEYS = ("method", "sampler", "steps", "action_horizon", "train_seed", "checkpoint",
            "checkpoint_sha256", "plugin", "bank_sha256", "horizon", "device", "base_seed")
RUNTIME_KEYS = ("python", "platform", "numpy", "torch", "robomimic", "robosuite", "mujoco", "diffusers")
LATENCY_TOLERANCE = 0.10   # fixed by design; deliberately not a CLI option
TEST_BANK_STAGES = ("main", "timing_replay")   # run on the unchanged baseline test bank
# CPU-only metadata query run with the launch interpreter; never imports torch or the simulator.
PROBE = ("import importlib.metadata as md, importlib.util as iu, json, os, platform\n"
         "v = {'python': platform.python_version(), 'platform': platform.platform()}\n"
         f"for p in {RUNTIME_KEYS[2:]!r}:\n"
         "    try: v[p] = md.version(p)\n"
         "    except md.PackageNotFoundError: v[p] = None\n"
         "s = iu.find_spec('policy_study')\n"
         "v['policy_study'] = s.origin if s else None\n"
         "v['cpu_affinity'] = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None\n"
         "print(json.dumps(v))\n")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def cpu_affinity():
    """Recorded only; affinity is set outside (taskset), never here."""
    return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None


def prereqs(plan, stage):
    stages = worker_stages(plan["worker"])
    if stage not in stages:
        raise BlockedError(f"stage {stage!r} is not part of the {plan['worker']} plan {stages}")
    return stages[:stages.index(stage)]


def resolve(exp_dir, path):
    path = Path(path)
    return path if path.is_absolute() else exp_dir / path


def check_matrix(plan):
    """The plan's stages must be exactly the experiment definition (H, K, episodes, layout)."""
    conds, worker = plan.get("conditions"), plan.get("worker")
    if not isinstance(conds, list) or not all(isinstance(c, dict) for c in conds):
        raise BlockedError("plan conditions malformed")
    if not isinstance(worker, str) or worker not in WORKERS:
        raise BlockedError(f"plan worker {worker!r} is not one of {tuple(WORKERS)}")
    try:
        for stage in ALL_STAGES:
            got = [c for c in conds if c.get("stage") == stage]
            if [(c["task"], c["method"], c["train_seed"], c["steps"], c["action_horizon"], c["episodes"])
                    for c in got] != stage_matrix(stage, worker):
                raise BlockedError(f"plan {stage} matrix differs from the {worker} experiment definition")
            for c in got:
                name = condition_name(c["task"], c["method"], c["train_seed"], c["steps"], c["action_horizon"])
                layout = (name, f"{stage}/outputs/{name}.jsonl",
                          f"{stage}/artifacts/{name}" if stage == "validation" else None,
                          METHODS[c["method"]], WARMUP_CALLS)
                ids = c["bank_ids"]
                if ((c["name"], c["out"], c["artifact_dir"], c["sampler"], c["warmup_calls"]) != layout
                        or len(ids) != c["episodes"] or len(set(ids)) != len(ids)):
                    raise BlockedError(f"plan condition {stage}/{c['name']} malformed")
        if len(conds) != sum(len(stage_matrix(s, worker)) for s in ALL_STAGES):
            raise BlockedError("plan has conditions outside the defined stages")
    except (KeyError, TypeError) as exc:
        raise BlockedError(f"plan conditions malformed ({exc!r})") from None


def load_plan(plan_path):
    plan_path = Path(plan_path).resolve()
    plan = read_json(plan_path)
    exp_dir = plan_path.parent
    if plan.get("experiment_id") != EXPERIMENT_ID or exp_dir.name != EXPERIMENT_ID:
        raise BlockedError(f"{plan_path} is not a {EXPERIMENT_ID} plan in a {EXPERIMENT_ID} directory")
    fixed = plan.get("fixed") or {}
    if fixed.get("env") != FIXED_ENV or fixed.get("warmup_calls") != WARMUP_CALLS or fixed.get("video"):
        raise BlockedError("plan fixed env/warmup/video differ from the experiment definition")
    if "worker" not in plan and "execution_hardware" not in plan:  # plans written before worker split
        plan.update(worker="single_gpu", execution_hardware=plan.get("baseline_hardware"))
    check_matrix(plan)
    try:
        expected = worker_hardware(plan["baseline_hardware"], plan["worker"])
    except (KeyError, TypeError):
        raise BlockedError("plan baseline_hardware malformed") from None
    if plan.get("execution_hardware") != expected:
        raise BlockedError(f"plan execution_hardware {plan.get('execution_hardware')!r} != {expected!r} "
                           f"for worker {plan['worker']}")
    return plan, exp_dir, sha256_file(plan_path)


def stage_conditions(plan, stage):
    return [c for c in plan["conditions"] if c["stage"] == stage]


# ---------------------------------------------------------------- per-condition state

def verify_new_output(cond, exp_dir):
    """Complete + same config as planned + only H differs from the baseline condition."""
    meta, records = verify_output(resolve(exp_dir, cond["out"]), {k: cond[k] for k in RUN_KEYS},
                                  cond["bank_ids"])
    base = read_json(cond["baseline"]["meta"])
    rc, base_rc = meta["run_config"], base["run_config"]
    same = SAME_AS_BASELINE + (("bank", "bank_sha256") if cond["stage"] in TEST_BANK_STAGES else ())
    for key in same:
        if rc.get(key) != base_rc.get(key):
            raise BlockedError(f"{cond['name']}: run_config.{key} differs from the baseline")
    if meta.get("env_metadata") != base.get("env_metadata"):
        raise BlockedError(f"{cond['name']}: env_metadata differs from the baseline")
    h = cond["action_horizon"]
    new_am, base_am = meta.get("adapter_metadata") or {}, base.get("adapter_metadata") or {}
    allowed = {"checkpoint"} | ({"action_horizon", "prediction_slice"} if h != base_rc["action_horizon"] else set())
    diff = sorted(k for k in set(new_am) & set(base_am) if new_am[k] != base_am[k] and k not in allowed)
    if diff:
        raise BlockedError(f"{cond['name']}: adapter metadata differs from the baseline beyond H: {diff}")
    if new_am.get("action_horizon") != h or new_am.get("prediction_slice", [1, 1 + h]) != [1, 1 + h]:
        raise BlockedError(f"{cond['name']}: adapter H/prediction_slice != H={h} from index 1")
    return meta, records, base


def log_paths(cond, exp_dir):
    logs = exp_dir / cond["stage"] / "logs"
    return logs / f"{cond['name']}.log", logs / f"{cond['name']}.exit.json"


def condition_paths(cond, exp_dir):
    out = resolve(exp_dir, cond["out"])
    paths = [out, meta_path(out)]
    if cond.get("artifact_dir"):
        paths.append(resolve(exp_dir, cond["artifact_dir"]))
    return paths + list(log_paths(cond, exp_dir))


def condition_state(cond, exp_dir):
    """'missing' or 'complete'; anything partial, failed or inconsistent raises BlockedError."""
    paths = condition_paths(cond, exp_dir)
    present = [p for p in paths if p.exists()]
    if not present:
        return "missing"
    if not paths[-1].is_file():
        raise BlockedError(f"{cond['name']}: partial output without an exit receipt {[str(p) for p in present]} "
                           "(interrupted launch or manual files); inspect manually, nothing is overwritten")
    code = read_json(paths[-1]).get("returncode")
    if code != 0:
        raise BlockedError(f"{cond['name']}: previous launch exit {code} (log {paths[-2]}); not retried. "
                           "Inspect it and move the files aside by hand before relaunching")
    if len(present) != len(paths):
        raise BlockedError(f"{cond['name']}: partial output {[str(p) for p in present]} despite exit 0")
    verify_new_output(cond, exp_dir)
    return "complete"


def scan(conds, exp_dir, stage):
    expected = {p.name for c in conds for p in condition_paths(c, exp_dir)}
    for sub in ("outputs", "logs"):
        d = exp_dir / stage / sub
        stray = sorted(p.name for p in d.iterdir() if p.name not in expected) if d.exists() else []
        if stray:
            raise BlockedError(f"{d}: unexpected files {stray}")
    return {c["name"]: condition_state(c, exp_dir) for c in conds}


def build_command(cond, exp_dir, python):
    cmd = [python, "-m", "policy_study.cli", "evaluate",
           "--checkpoint", cond["checkpoint"], "--bank", str(resolve(exp_dir, cond["bank"])),
           "--method", cond["method"], "--sampler", cond["sampler"],
           "--steps", str(cond["steps"]), "--action-horizon", str(cond["action_horizon"]),
           "--train-seed", str(cond["train_seed"]), "--device", cond["device"],
           "--horizon", str(cond["horizon"]), "--base-seed", str(cond["base_seed"]),
           "--warmup-calls", str(cond["warmup_calls"]), "--out", str(resolve(exp_dir, cond["out"]))]
    if cond.get("plugin"):
        cmd += ["--plugin", cond["plugin"]]
    if cond.get("artifact_dir"):
        cmd += ["--artifact-dir", str(resolve(exp_dir, cond["artifact_dir"]))]
    return cmd


# ---------------------------------------------------------------- gates

def _sha(path, cache):
    path = Path(path)
    if path not in cache:
        cache[path] = sha256_file(path) if path.is_file() else None
    return cache[path]


def check_inputs(plan, exp_dir, conds):
    """Source, checkpoints, protected baseline files and banks are exactly as planned, and every
    output/artifact path lies inside this stage of the experiment, away from protected paths."""
    for p in plan["protected"]:
        if overlaps(exp_dir, p):
            raise BlockedError(f"experiment directory {exp_dir} overlaps protected path {p}")
    for c in conds:
        root = (exp_dir / c["stage"]).resolve()
        paths = condition_paths(c, exp_dir) + ([] if c["stage"] in TEST_BANK_STAGES
                                               else [resolve(exp_dir, c["bank"])])
        for path in paths:
            if not path.resolve().is_relative_to(root):
                raise BlockedError(f"{c['name']}: {path} is outside {root}")
    src = Path(plan["source_root"])
    changed = sorted(rel for rel, sha in plan["code_sha256"].items() if _sha(src / rel, {}) != sha)
    if changed:
        raise BlockedError(f"evaluation source changed since the plan: {changed}")
    for item in plan["inputs"].values():
        if _sha(item["path"], {}) != item["sha256"]:
            raise BlockedError(f"protected input missing or changed: {item['path']}")
    files, ckpts = {}, {}
    for c in conds:
        for kind in ("meta", "jsonl"):
            if _sha(c["baseline"][kind], files) != c["baseline"][kind + "_sha256"]:
                raise BlockedError(f"protected baseline file changed: {c['baseline'][kind]}")
        if _sha(resolve(exp_dir, c["bank"]), files) != c["bank_sha256"]:
            raise BlockedError(f"bank {c['bank']} missing or changed")
        if _sha(c["checkpoint"], ckpts) != c["checkpoint_sha256"]:
            raise BlockedError(f"checkpoint missing or changed since the baseline: {c['checkpoint']}")


def check_allocation(path, plan, environ, hostname):
    if not path:
        raise BlockedError("--gpu-allocation is required to launch; nvidia-smi idle is not an allocation")
    doc = read_json(path)
    hw = plan["execution_hardware"]
    cvd = environ.get("CUDA_VISIBLE_DEVICES")
    problems = []
    if doc.get("experiment_id") != EXPERIMENT_ID:
        problems.append(f"experiment_id {doc.get('experiment_id')!r}")
    if doc.get("exclusive") is not True:
        problems.append("exclusive is not true")
    if not isinstance(doc.get("confirmed_by"), str) or not doc["confirmed_by"].strip():
        problems.append("confirmed_by missing")
    if cvd != hw["gpu_uuid"] or doc.get("gpu_uuid") != hw["gpu_uuid"]:
        problems.append(f"CUDA_VISIBLE_DEVICES={cvd!r} and gpu_uuid={doc.get('gpu_uuid')!r} must both be "
                        f"the execution GPU UUID {hw['gpu_uuid']!r} ({plan['worker']})")
    if doc.get("host") != hostname or hostname != hw["host"]:
        problems.append(f"host {doc.get('host')!r} / this host {hostname!r} != execution host {hw['host']!r}")
    try:
        expires = datetime.fromisoformat(str(doc.get("expires_at")).replace("Z", "+00:00"))
    except ValueError:
        expires = None
    if expires is None or expires.utcoffset() != timedelta(0) or expires <= datetime.now(timezone.utc):
        problems.append(f"expires_at {doc.get('expires_at')!r} must be a future UTC time")
    if problems:
        raise BlockedError(f"GPU allocation {path} rejected: " + "; ".join(problems))
    return doc


def probe_runtime(python, cwd, env):
    try:
        r = subprocess.run([python, "-B", "-c", PROBE], cwd=cwd, env=env, capture_output=True,
                           text=True, timeout=300)
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def check_runtime(plan, conds, python, env, probe):
    """CPU metadata of the launch interpreter equals the baseline runtime; it imports this source."""
    if not (os.path.isabs(python) and os.path.isfile(python) and os.access(python, os.X_OK)):
        raise BlockedError(f"--python {python!r} must be an absolute path to an executable interpreter")
    got = probe(python, plan["source_root"], env)
    if not isinstance(got, dict):
        raise BlockedError(f"{python}: runtime metadata query failed")
    pkg = Path(plan["source_root"]).resolve() / "policy_study"
    if not got.get("policy_study") or Path(got["policy_study"]).resolve().parent != pkg:
        raise BlockedError(f"{python} imports policy_study from {got.get('policy_study')!r}, not {pkg}")
    for meta in sorted({c["baseline"]["meta"] for c in conds}):
        base = read_json(meta).get("runtime") or {}
        diff = [f"{k} {got.get(k)!r} != {base.get(k)!r}" for k in RUNTIME_KEYS if got.get(k) != base.get(k)]
        if diff:
            raise BlockedError(f"{python}: runtime differs from the baseline {meta}: {'; '.join(diff)}")
    return got


def receipt_path(exp_dir, stage):
    return exp_dir / f"{stage}_receipt.json"


def audit_stage(plan, exp_dir, stage):
    """Recompute a stage's receipt checks from the actual outputs and artifacts."""
    conds = stage_conditions(plan, stage)
    check_inputs(plan, exp_dir, conds)
    missing = [name for name, state in scan(conds, exp_dir, stage).items() if state != "complete"]
    if missing:
        raise BlockedError(f"{stage} not complete: {missing}")
    if stage == "validation":
        return [validation_checks(c, exp_dir) for c in conds]
    if stage == "timing_replay":
        return [timing_replay_checks(c, exp_dir) for c in conds]
    return [calibration_checks(c, exp_dir) for c in conds]


def check_receipts(plan, exp_dir, plan_sha, stage):
    for prior in prereqs(plan, stage):
        path = receipt_path(exp_dir, prior)
        if not path.is_file():
            raise BlockedError(f"{stage} is gated on {path}")
        doc = read_json(path)
        if ((doc.get("experiment_id"), doc.get("stage"), doc.get("pass"), doc.get("plan_sha256"))
                != (EXPERIMENT_ID, prior, True, plan_sha) or doc.get("error") is not None
                or doc.get("worker", "single_gpu") != plan["worker"]
                or (prior == "calibration" and doc.get("latency_tolerance") != LATENCY_TOLERANCE)
                or (prior == "timing_replay" and (doc.get("worker") != plan["worker"]
                                                  or doc.get("execution_hardware") != plan["execution_hardware"]
                                                  or not isinstance(doc.get("created_at"), str)))):
            raise BlockedError(f"{path} is not a passing {prior} receipt for this plan")
        if json.loads(json.dumps(audit_stage(plan, exp_dir, prior))) != doc.get("checks"):
            raise BlockedError(f"{path} is stale: re-audit of the {prior} outputs differs from its checks")


def acquire_lock(exp_dir, stage, hostname):
    path = exp_dir / LOCK_NAME
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise BlockedError(f"{path} exists: another launch may be running. If it is stale, confirm "
                           "no process uses this experiment, then remove it by hand") from None
    with os.fdopen(fd, "w") as f:
        json.dump({"pid": os.getpid(), "host": hostname, "stage": stage, "started_at": now()}, f)
    return path


# ---------------------------------------------------------------- execute

def execute(plan_path, stage, allocation, python=sys.executable, runner=subprocess.run,
            probe=probe_runtime, environ=None, hostname=None):
    environ = os.environ if environ is None else environ
    hostname = hostname or socket.gethostname()
    plan, exp_dir, plan_sha = load_plan(plan_path)
    prereqs(plan, stage)
    conds = stage_conditions(plan, stage)
    doc = check_allocation(allocation, plan, environ, hostname)
    check_receipts(plan, exp_dir, plan_sha, stage)
    check_inputs(plan, exp_dir, conds)
    env = dict(environ)
    env.update(FIXED_ENV)
    runtime = check_runtime(plan, conds, python, env, probe)
    states = scan(conds, exp_dir, stage)
    todo = [c for c in conds if states[c["name"]] == "missing"]
    print(f"{stage}: {len(conds) - len(todo)} complete (skipped), {len(todo)} to run", flush=True)
    if not todo:
        return 0
    lock = acquire_lock(exp_dir, stage, hostname)
    try:
        record = exp_dir / stage / f"launch_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_{os.getpid()}.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        with open(record, "x") as f:
            json.dump({"plan_sha256": plan_sha, "worker": plan["worker"], "stage": stage, "host": hostname,
                       "execution_hardware": plan["execution_hardware"], "allocation": doc,
                       "cpu_affinity": cpu_affinity(),
                       "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"], "fixed_env": FIXED_ENV,
                       "python": python, "runtime": runtime, "source_root": plan["source_root"],
                       "conditions": [c["name"] for c in todo], "started_at": now()}, f, indent=2)
        for i, cond in enumerate(todo, 1):
            check_allocation(allocation, plan, environ, hostname)
            if condition_state(cond, exp_dir) != "missing":
                raise BlockedError(f"{cond['name']}: output appeared during the launch")
            log, exit_path = log_paths(cond, exp_dir)
            log.parent.mkdir(parents=True, exist_ok=True)
            resolve(exp_dir, cond["out"]).parent.mkdir(parents=True, exist_ok=True)
            cmd = build_command(cond, exp_dir, python)
            print(f"[{i}/{len(todo)}] {cond['name']}", flush=True)
            code = error = None
            try:
                with open(log, "x") as f:
                    code = runner(cmd, cwd=plan["source_root"], env=env, shell=False,
                                  stdout=f, stderr=subprocess.STDOUT).returncode
            except Exception as exc:
                error = repr(exc)
                raise
            finally:  # also on interrupt: returncode None blocks the next resume
                with open(exit_path, "x") as f:
                    json.dump({"returncode": code, "error": error, "cmd": cmd, "finished_at": now()}, f, indent=2)
            if code != 0:
                raise BlockedError(f"{cond['name']}: exit {code}; stopped, no retry. See {log}; "
                                   "the output is never overwritten")
            if condition_state(cond, exp_dir) != "complete":
                raise BlockedError(f"{cond['name']}: exited 0 but output is missing")
    finally:
        lock.unlink()
    return 0


# ---------------------------------------------------------------- receipts

def validation_checks(cond, exp_dir):
    """H=2 execution length, per-step replanning cadence and measured NFE, from artifacts."""
    import numpy as np
    _, records, base = verify_new_output(cond, exp_dir)
    h, k = cond["action_horizon"], cond["steps"]
    art_dir = resolve(exp_dir, cond["artifact_dir"]).resolve()
    calls = 0
    for rec in records:
        steps, n = rec["control_steps"], rec["n_calls"]
        if n != math.ceil(steps / h) or rec["nfe_per_call"] != [k] * n or len(rec["latency_s_per_call"]) != n:
            raise BlockedError(f"{cond['name']}: calls {n} / NFE {rec['nfe_per_call'][:3]} inconsistent "
                               f"with {steps} control steps at H={h}, K={k}")
        art = Path(rec.get("artifact") or "")
        if not art.is_file() or art.resolve().parent != art_dir:
            raise BlockedError(f"{cond['name']}: per-episode artifact missing for {rec['initial_state_id']}")
        with np.load(art) as z:
            idx = np.arange(steps)
            if not (np.array_equal(z["chunk_index"], idx % h) and np.array_equal(z["call_index"], idx // h)
                    and len(z["actions"]) == steps and len(z["states"]) == steps + 1):
                raise BlockedError(f"{cond['name']}: executed chunk is not {h} actions per new observation")
        calls += n
    return {"name": cond["name"], "episodes": len(records), "calls": calls,
            "sampler_grid": base["adapter_metadata"].get("sampler_grid"),
            "prediction_slice": [1, 1 + h]}


def calibration_checks(cond, exp_dir):
    meta, records, base = verify_new_output(cond, exp_dir)
    rt, base_rt = meta.get("runtime") or {}, base.get("runtime") or {}
    env_diff = sorted(k for k in RUNTIME_KEYS if rt.get(k) != base_rt.get(k))
    if env_diff:
        raise BlockedError(f"{cond['name']}: runtime differs from the baseline: {env_diff}")
    base_records = read_jsonl(cond["baseline"]["jsonl"])[:len(records)]
    if [r["initial_state_id"] for r in base_records] != [r["initial_state_id"] for r in records]:
        raise BlockedError(f"{cond['name']}: calibration scenes are not the baseline's first scenes")
    new = statistics.median(x for r in records for x in r["latency_s_per_call"])
    old = statistics.median(x for r in base_records for x in r["latency_s_per_call"])
    if not (positive_number(new) and positive_number(old)):
        raise BlockedError(f"{cond['name']}: latency medians {new!r} / {old!r} must be finite and positive")
    ratio = new / old
    if not math.isfinite(ratio) or abs(ratio - 1) > LATENCY_TOLERANCE:
        raise BlockedError(f"{cond['name']}: median latency {new:.6f}s vs baseline {old:.6f}s "
                           f"(ratio {ratio:.3f}) outside +/-{LATENCY_TOLERANCE:.0%}")
    return {"name": cond["name"], "task": cond["task"], "method": cond["method"], "steps": cond["steps"],
            "n_scenes": len(records), "episodes": len(records), "latency_median_s": new,
            "baseline_latency_median_s": old, "ratio": ratio,
            "same_success_as_baseline": sum(a["success"] == b["success"] for a, b in zip(records, base_records))}


def timing_replay_checks(cond, exp_dir):
    """GPU0 H=8 Transport rerun: complete, exact 50 baseline scenes, error-free, measured NFE=K
    (verify_new_output); the output hashes pin the audited files. No latency tolerance against
    the GPU1 baseline: this is only the same-GPU timing reference for the GPU0 H=2 runs."""
    verify_new_output(cond, exp_dir)
    out = resolve(exp_dir, cond["out"])
    return {"name": cond["name"], "task": cond["task"], "method": cond["method"],
            "train_seed": cond["train_seed"], "steps": cond["steps"], "episodes": cond["episodes"],
            "bank_sha256": cond["bank_sha256"], "checkpoint_sha256": cond["checkpoint_sha256"],
            "jsonl_sha256": sha256_file(out), "meta_sha256": sha256_file(meta_path(out))}


def write_receipt(plan_path, stage):
    plan, exp_dir, plan_sha = load_plan(plan_path)
    if stage == "main" or stage not in worker_stages(plan["worker"]):
        raise BlockedError(f"receipts exist only for {worker_stages(plan['worker'])[:-1]} in this plan")
    path = receipt_path(exp_dir, stage)
    if path.exists():
        raise BlockedError(f"{path} already exists; receipts are never overwritten")
    check_receipts(plan, exp_dir, plan_sha, stage)
    checks = audit_stage(plan, exp_dir, stage)
    receipt = {"experiment_id": EXPERIMENT_ID, "worker": plan["worker"], "stage": stage, "pass": True,
               "plan_sha256": plan_sha, "created_at": now()}
    if stage == "timing_replay":
        receipt["execution_hardware"] = plan["execution_hardware"]
    receipt["checks"] = checks
    if stage == "calibration":
        receipt.update(latency_tolerance=LATENCY_TOLERANCE,
                       note="timing only: Can, H=8, seed 0, first 3 baseline test scenes; no guarantee "
                            "for long-horizon tasks or Transport; baseline H=8 success rates are reused unchanged")
    with open(path, "x") as f:
        json.dump(receipt, f, indent=2)
    print(f"wrote {path}")
    return 0


# ---------------------------------------------------------------- dry run

def status(plan_path, stage, python=sys.executable, out=None):
    plan, exp_dir, plan_sha = load_plan(plan_path)
    prereqs(plan, stage)
    conds = stage_conditions(plan, stage)
    blocked = 0
    print(f"{EXPERIMENT_ID} {plan['worker']} {stage} (dry run, plan sha256 {plan_sha[:12]})", file=out)
    print(f"  fixed env {FIXED_ENV}, warmup {WARMUP_CALLS}, video off; requires --gpu-allocation "
          f"for {plan['execution_hardware']}; CPU affinity {cpu_affinity()}", file=out)
    gates = [("inputs", lambda: check_inputs(plan, exp_dir, conds)),
             ("receipts", lambda: check_receipts(plan, exp_dir, plan_sha, stage))]
    for name, gate in gates:
        try:
            gate()
            print(f"  gate {name}: ok", file=out)
        except BlockedError as exc:
            blocked += 1
            print(f"  gate {name}: BLOCKED {exc}", file=out)
    for cond in conds:
        try:
            state = condition_state(cond, exp_dir)
        except BlockedError as exc:
            blocked += 1
            state = f"BLOCKED {exc}"
        print(f"  {cond['name']}: {state}", file=out)
        if state == "missing":
            print("    " + " ".join(build_command(cond, exp_dir, python)), file=out)
    return 1 if blocked else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--plan", required=True, help=f".../{EXPERIMENT_ID}/plan.json")
    p.add_argument("--stage", required=True, choices=ALL_STAGES, help="must be a stage of the plan's worker")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="launch the stage on the allocated GPU")
    mode.add_argument("--write-receipt", action="store_true", help="check a finished stage (no GPU)")
    p.add_argument("--gpu-allocation", help="JSON confirming exclusive, unexpired use of the plan's execution GPU")
    p.add_argument("--python", default=sys.executable, help="absolute path of the evaluation interpreter")
    a = p.parse_args(argv)
    try:
        if a.execute:
            return execute(a.plan, a.stage, a.gpu_allocation, python=a.python)
        if a.write_receipt:
            return write_receipt(a.plan, a.stage)
        return status(a.plan, a.stage, python=a.python)
    except BlockedError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
