"""Audit of one evaluation condition (``.meta.json`` + JSONL records) against the evaluator schema.

Every function returns a list of error strings; nothing here reads directories or decides layouts.
"""
import json
import math
import re

from policy_study.rollout import summarize
from policy_study.tasks import TASKS as TASK_SPECS, task_from_env

from ..design import METHODS, SAMPLERS

NOISE_RE = re.compile(r"\(\s*1\s*,\s*(\d+)\s*,\s*(\d+)\s*\)")
META_SECTIONS = ("run_config", "adapter_metadata", "env_metadata", "runtime", "summary")
RECORD_RUN_KEYS = ("method", "sampler", "steps", "action_horizon", "train_seed", "checkpoint_sha256",
                   "bank_sha256", "horizon", "base_seed", "plugin")
ADAPTER_REQUIRED = ("initial_noise", "ema", "dtype", "prediction_slice", "action_normalization",
                    "sampler_grid", "start_timestep", "env_metadata")
FLOW_REQUIRED = ("u_edges", "time_scale", "time_inputs")
RUNTIME_VERSION_KEYS = ("python", "numpy", "torch", "robomimic", "robosuite", "mujoco", "diffusers", "h5py")
POLICY_PATH_FILES = ("adapters.py", "handoff.py", "rollout.py", "contracts.py")
SUMMARY_KEYS = ("attempted", "valid", "scheduled", "completed", "errors", "artifact_errors", "successes",
                "comparison_complete")
TEST_SPLIT = "test"
MAX_ERRORS = 20
MISSING = object()


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def nonempty_str(x):
    return isinstance(x, str) and bool(x)


def cap_errors(errors):
    return errors if len(errors) <= MAX_ERRORS else errors[:MAX_ERRORS] + [f"... {len(errors) - MAX_ERRORS} more"]


def read_json(path, errors):
    """Parsed JSON, or None with the problem appended to errors."""
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        errors.append(f"missing {path.name}")
    except (OSError, ValueError) as exc:
        errors.append(f"unreadable {path.name}: {exc}")
    return None


def read_jsonl(path, errors):
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    except (OSError, ValueError) as exc:
        errors.append(f"unreadable {path.name}: {exc}")
        return []


def noise_shape(text):
    """(prediction_horizon, action_dim) from the adapter's initial_noise description."""
    m = NOISE_RE.search(text) if isinstance(text, str) else None
    return (int(m[1]), int(m[2])) if m else None


def _meta_task(meta, am, err):
    try:
        env_task = task_from_env(meta["env_metadata"])
    except ValueError as exc:
        err.append(str(exc))
        env_task = None
    name = am.get("task")
    if name is None:
        return env_task
    if not isinstance(name, str) or name not in TASK_SPECS:
        err.append(f"adapter_metadata.task {name!r} is unknown")
        return env_task
    if env_task and env_task.name != name:
        err.append(f"adapter_metadata.task {name!r} != env_metadata task {env_task.name!r}")
    return TASK_SPECS[name]


def meta_errors(meta, cond):
    """Errors of a .meta.json against the condition parsed from its file name; fills cond task/method."""
    k, h, seed = cond["steps"], cond["action_horizon"], cond["train_seed"]
    missing = [s for s in META_SECTIONS if not isinstance(meta.get(s), dict)]
    if missing:
        return [f"meta missing or malformed: {', '.join(missing)}"]
    err = []
    if meta.get("status") != "complete":
        err.append(f"meta status {meta.get('status')!r} != 'complete'")
    rc, am, rt = meta["run_config"], meta["adapter_metadata"], meta["runtime"]
    method = rc.get("method")
    if method not in METHODS:
        err.append(f"run_config.method {method!r} not in {METHODS}")
    else:
        cond["method"] = method
        if am.get("method", method) != method:
            err.append(f"adapter_metadata.method {am.get('method')!r} != {method!r}")
        for name, src in (("run_config", rc), ("adapter_metadata", am)):
            if src.get("sampler") != SAMPLERS[method]:
                err.append(f"{name}.sampler {src.get('sampler')!r} != {SAMPLERS[method]!r}")
    for key, value in (("steps", k), ("action_horizon", h), ("train_seed", seed)):
        for name, src in (("run_config", rc), ("adapter_metadata", am)):
            if not is_int(src.get(key)) or src.get(key) != value:
                err.append(f"{name}.{key}={src.get(key)!r} but file name says {value}")
    for key in ("checkpoint_sha256", "bank_sha256", "horizon", "base_seed", "plugin"):
        if rc.get(key) in (None, ""):
            err.append(f"run_config.{key} missing")
    if am.get("checkpoint_sha256") != rc.get("checkpoint_sha256"):
        err.append("adapter_metadata.checkpoint_sha256 != run_config.checkpoint_sha256")

    task = _meta_task(meta, am, err)
    if task:
        if cond["task"] and cond["task"] != task.name:
            err.append(f"directory task {cond['task']!r} != metadata task {task.name!r}")
        else:
            cond["task"] = task.name

    required = ADAPTER_REQUIRED + (FLOW_REQUIRED if method == "flow" else ())
    absent = [key for key in required if key not in am]
    if absent:
        err.append(f"adapter_metadata missing {absent}")
    if am.get("ema") is not True:
        err.append("adapter_metadata.ema is not true")
    shape = noise_shape(am.get("initial_noise"))
    if shape is None:
        err.append("adapter_metadata.initial_noise has no (1, Tp, action_dim) shape")
    else:
        tp, action_dim = shape
        if task and action_dim != task.action_dim:
            err.append(f"initial_noise action_dim {action_dim} != task action_dim {task.action_dim}")
        ps = am.get("prediction_slice")
        if not (isinstance(ps, list) and len(ps) == 2 and all(is_int(x) for x in ps)
                and ps[0] >= 0 and ps[1] - ps[0] == h and ps[1] <= tp):
            err.append(f"prediction_slice {ps!r} must be [start, start+H] within Tp={tp}")
    grid = am.get("sampler_grid")
    if not isinstance(grid, list) or len(grid) != k:
        err.append(f"sampler_grid must list K={k} time inputs")
    if method == "flow":
        for key, length in (("u_edges", k + 1), ("time_inputs", k)):
            if not isinstance(am.get(key), list) or len(am[key]) != length:
                err.append(f"adapter_metadata.{key} must have length {length}")
    impl = rt.get("implementation_sha256")
    if not isinstance(impl, dict) or any(not impl.get(f) for f in POLICY_PATH_FILES):
        err.append(f"runtime.implementation_sha256 lacks policy-path hashes {POLICY_PATH_FILES}")
    empty = [key for key in RUNTIME_VERSION_KEYS if not isinstance(rt.get(key), str) or not rt.get(key)]
    if empty:
        err.append(f"runtime version keys missing or empty: {empty}")
    if meta.get("timing_provenance") is not None and not isinstance(meta["timing_provenance"], dict):
        err.append("timing_provenance must be an object when present")
    return err


def _episode_errors(r, rc, k, h):
    e = []
    if r.get("status") != "ok":
        e.append(f"status {r.get('status')!r}")
    if r.get("error") is not None:
        e.append("error recorded")
    if r.get("artifact_errors") != []:
        e.append(f"artifact_errors {r.get('artifact_errors')!r}")
    if r.get("comparison_complete") is not True:
        e.append("comparison_complete is not true")
    mixed = [key for key in RECORD_RUN_KEYS if r.get(key, MISSING) != rc.get(key, MISSING)]
    if mixed:
        e.append(f"record fields differ from meta run_config: {mixed}")
    if not isinstance(r.get("success"), bool):
        e.append("success must be boolean")
    n = r.get("n_calls")
    if not is_int(n) or n < 1:
        return e + [f"n_calls {n!r} must be a positive integer"]
    nfe, lat = r.get("nfe_per_call"), r.get("latency_s_per_call")
    if not isinstance(nfe, list):
        e.append("nfe_per_call must be a list")
    elif len(nfe) != n:
        e.append(f"len(nfe_per_call)={len(nfe)} != n_calls={n}")
    elif any(not is_int(x) for x in nfe):
        e.append("nfe_per_call entries must be integers")
    else:
        if any(x != k for x in nfe):
            e.append(f"measured NFE per call {sorted(set(nfe))} != K={k}")
        if not is_int(r.get("nfe_total")) or r["nfe_total"] != sum(nfe):
            e.append(f"nfe_total {r.get('nfe_total')!r} != sum(nfe_per_call)={sum(nfe)}")
    if not isinstance(lat, list):
        e.append("latency_s_per_call must be a list")
    elif len(lat) != n:
        e.append(f"len(latency_s_per_call)={len(lat)} != n_calls={n}")
    elif any(not is_finite_number(x) or x < 0 for x in lat):
        e.append("latency_s_per_call must be finite and nonnegative")
    steps, horizon = r.get("control_steps"), rc.get("horizon")
    if not is_int(steps) or not (n - 1) * h < steps <= n * h:
        e.append(f"control_steps {steps!r} inconsistent with n_calls={n}, H={h}")
    elif is_int(horizon) and steps > horizon:
        e.append(f"control_steps {steps} > horizon {horizon}")
    term = r.get("termination")
    if r.get("success") is True and term != "success":
        e.append("success without termination 'success'")
    elif r.get("success") is False and term not in ("done", "horizon"):
        e.append(f"failure with termination {term!r}")
    elif term == "horizon" and steps != horizon:
        e.append("termination 'horizon' before the episode horizon")
    return e


def record_errors(records, meta, cond, expected_episodes):
    """Errors of the episode records: count, scenes, seeds, split, per-episode schema, meta summary."""
    rc = meta.get("run_config") if isinstance(meta, dict) else None
    rc = rc if isinstance(rc, dict) else {}
    err = []
    if len(records) != expected_episodes:
        err.append(f"{len(records)} episodes != expected {expected_episodes}")
    if any(not isinstance(r, dict) for r in records):
        return err + ["records must be JSON objects"]
    ids = [r.get("initial_state_id") for r in records]
    seeds = [r.get("episode_seed") for r in records]
    if any(not isinstance(i, str) for i in ids) or any(not is_int(s) for s in seeds):
        return err + ["initial_state_id must be strings and episode_seed integers"]
    if len(set(ids)) != len(ids):
        err.append(f"duplicate scenes: {len(ids) - len(set(ids))} repeated initial_state_id")
    if len(set(seeds)) != len(seeds):
        err.append("duplicate episode_seed values")
    base = rc.get("base_seed")
    if is_int(base) and sorted(seeds) != list(range(base, base + len(seeds))):
        err.append(f"episode seeds are not exactly base_seed..base_seed+{len(seeds) - 1}")
    bad_splits = sorted({repr(r.get("split")) for r in records if r.get("split") != TEST_SPLIT})
    if bad_splits:
        err.append(f"split must be {TEST_SPLIT!r} for every record, got {bad_splits}")
    for i, r in enumerate(records):
        err += [f"episode {i} ({r.get('initial_state_id')}): {e}"
                for e in _episode_errors(r, rc, cond["steps"], cond["action_horizon"])]
    ms = meta.get("summary") if isinstance(meta, dict) else None
    if isinstance(ms, dict) and records and all("status" in r and "success" in r for r in records):
        s = summarize(records)
        mismatch = [key for key in SUMMARY_KEYS if ms.get(key) != s[key]]
        if mismatch:
            err.append(f"meta summary disagrees with records on {mismatch}")
    return err


def timing_flags(meta, records):
    """Seed-level timing flags. timing_provenance values are unsupported declarations, not evidence."""
    prov = meta.get("timing_provenance") if isinstance(meta.get("timing_provenance"), dict) else {}
    gpu = prov.get("physical_gpu_uuid") or prov.get("gpu_uuid")
    return {"timing_comparable": all(r.get("timing") == "comparable" for r in records),
            "device": meta["run_config"].get("device"),
            "timing_provenance_present": bool(prov),
            "physical_gpu": gpu if isinstance(gpu, str) and gpu else None,
            "no_shared_load_declared": prov.get("no_shared_load") is True or prov.get("shared_load") is False}
