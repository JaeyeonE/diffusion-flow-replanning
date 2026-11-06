"""Interface to ``python -m policy_study.cli evaluate`` shared by the AGA and H200 launchers.

Output completeness check, evaluation command line, per-condition log/exit paths, the run
lock and the CPU-only runtime metadata query. Standard library only.
"""
import json
import os
from pathlib import Path

from .common import BlockedError, meta_path, now, positive_number, read_json, read_jsonl

LOCK_NAME = ".gpu_run.lock"
RUN_KEYS = ("method", "sampler", "steps", "action_horizon", "train_seed", "checkpoint",
            "checkpoint_sha256", "plugin", "bank_sha256", "horizon", "device", "base_seed")
RUNTIME_KEYS = ("python", "platform", "numpy", "torch", "robomimic", "robosuite", "mujoco", "diffusers")


def runtime_probe(packages, extra=""):
    """Python source for ``python -B -c``: package versions, policy_study origin and CPU affinity
    as one JSON line. Never imports torch or the simulator; ``extra`` is appended verbatim."""
    return ("import importlib.metadata as md, importlib.util as iu, json, os, platform\n"
            "v = {'python': platform.python_version(), 'platform': platform.platform()}\n"
            f"for p in {packages!r}:\n"
            "    try: v[p] = md.version(p)\n"
            "    except md.PackageNotFoundError: v[p] = None\n"
            "s = iu.find_spec('policy_study')\n"
            "v['policy_study'] = s.origin if s else None\n"
            "v['cpu_affinity'] = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None\n"
            "print(json.dumps(v))\n") + extra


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


def resolve(exp_dir, path):
    path = Path(path)
    return path if path.is_absolute() else exp_dir / path


def log_paths(cond, exp_dir):
    logs = exp_dir / cond["stage"] / "logs"
    return logs / f"{cond['name']}.log", logs / f"{cond['name']}.exit.json"


def condition_paths(cond, exp_dir):
    """Output, metadata, optional artifact directory, log and exit receipt (always last)."""
    out = resolve(exp_dir, cond["out"])
    paths = [out, meta_path(out)]
    if cond.get("artifact_dir"):
        paths.append(resolve(exp_dir, cond["artifact_dir"]))
    return paths + list(log_paths(cond, exp_dir))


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
