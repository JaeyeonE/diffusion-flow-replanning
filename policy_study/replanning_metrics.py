"""Offline H=2 vs H=8 replanning analysis over existing evaluation outputs.

CPU only, standard library + NumPy. Reads ``<name>_seed<s>_k<K>_h<H>.jsonl`` files and
their ``.meta.json`` (written by ``policy_study.cli evaluate``) from exactly two layouts:
baseline ``<task>/main/<method>_s<s>_seed<s>_k<K>_h<H>.jsonl`` and replanning runner
``main/outputs/<task>_<method>_seed<s>_k<K>_h<H>.jsonl`` (task/method from metadata; the
file name must agree). validation/calibration outputs, smoke and video directories are
ignored. Never runs evaluation, training or external commands.

New results contribute H=2, baseline results contribute H=8 (K in {1, 4, 16}).
Every condition is audited (counts, seeds, scenes, list schemas, NFE == K, summary
completeness, metadata). The full factorial design is audited too: within a task every
condition shares bank/horizon/split/scenes, and within a task/method/training seed every
K and H shares checkpoint and inference metadata. Paired numbers are produced only when
the whole design is complete and consistent. Cross-H latency is official only with an
explicitly supplied, validated timing-evidence file (see ``validate_timing_evidence``).

Extensions (all backward compatible; defaults reproduce the original single-root, 5-task analysis):

* ``tasks``: a nonempty, unique subset of TASK_NAMES. The expected matrix, audit, design checks,
  aggregation and pairing use only the selected tasks; other tasks' files are ignored.
* ``new_results``: one root (str/Path) or a list of roots. H=2 conditions are merged across roots;
  a condition present in more than one root is invalid (even with identical content), never
  overwritten. Roots must not be identical or nested. With more than one root the report never
  makes an official latency comparison (mixed GPU workers need separate per-GPU timing reports).
* ``analysis_purpose``: ``primary`` (default) or ``timing``. Primary never reads timing_replay
  outputs and labels H=8 as the historical primary success-rate reference. Timing labels success
  rates ``timing_reference_descriptive_only`` and additionally accepts H=8 timing-replay outputs
  ``<root>/timing_replay/outputs/<task>_<method>_seed<s>_k<K>_h8.jsonl`` (or ``<root>/outputs/...``
  when the baseline root itself is named ``timing_replay``). New H=2 results are always main only.
* timing evidence (schema_version 1) ``calibration.receipt`` may be the Can6 calibration receipt
  (unchanged +/-10% operational gate) or a ``timing_replay`` receipt for the full 18-condition
  transport H=8 same-GPU replay (see ``validate_timing_replay_receipt``).
* ``baseline_role=current_environment`` declares a fresh H8 primary baseline. Timing requires
  a ``same_environment`` receipt that verifies all H8 and H2 outputs against one runtime profile.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from .metrics import paired_success_difference
from .rollout import summarize
from .tasks import TASKS, task_from_env

TASK_NAMES = ("can", "square", "lift", "tool_hang", "transport")
METHODS = ("diffusion", "flow")
SAMPLERS = {"diffusion": "ddim", "flow": "euler"}
TRAIN_SEEDS = (0, 1, 2)
STEPS = (1, 4, 16)
NEW_H, BASE_H = 2, 8
SECONDARY = (4, 16)  # K4 H2 vs K16 H8: nominal K/H = 2 on both sides

FILE_RE = re.compile(r"^(?P<name>[A-Za-z0-9_-]+)_seed(?P<seed>\d+)_k(?P<k>\d+)_h(?P<h>\d+)\.jsonl$")
SKIP_DIRS = {"smoke", "videos", "video"}
NOISE_RE = re.compile(r"\(\s*1\s*,\s*(\d+)\s*,\s*(\d+)\s*\)")

META_SECTIONS = ("run_config", "adapter_metadata", "env_metadata", "runtime", "summary")
RECORD_RUN_KEYS = ("method", "sampler", "steps", "action_horizon", "train_seed", "checkpoint_sha256",
                   "bank_sha256", "horizon", "base_seed", "plugin")
RUN_CONFIG_PAIR_KEYS = ("method", "sampler", "train_seed", "checkpoint_sha256", "plugin",
                        "bank_sha256", "horizon", "base_seed", "device")
ADAPTER_REQUIRED = ("initial_noise", "ema", "dtype", "prediction_slice", "action_normalization",
                    "sampler_grid", "start_timestep", "env_metadata")
FLOW_REQUIRED = ("u_edges", "time_scale", "time_inputs")
H_KEYS = {"action_horizon", "prediction_slice"}       # legitimately differ across H
K_KEYS = {"steps", "sampler_grid", "timestep_edges", "u_edges", "time_inputs"}  # differ across K
PATH_KEYS = {"checkpoint"}                            # compared by sha256 instead
RUNTIME_VERSION_KEYS = ("python", "numpy", "torch", "robomimic", "robosuite", "mujoco", "diffusers", "h5py")
POLICY_PATH_FILES = ("adapters.py", "handoff.py", "rollout.py", "contracts.py")
SUMMARY_KEYS = ("attempted", "valid", "scheduled", "completed", "errors", "artifact_errors", "successes",
                "comparison_complete")
TEST_SPLIT = "test"
MAX_ERRORS = 20

COST_METRICS = ("policy_calls_mean", "policy_calls_median", "policy_calls_p95",
                "nfe_total_mean", "nfe_total_median", "nfe_total_p95",
                "nfe_per_control_step", "control_steps_mean_all", "total_policy_calls", "total_nfe")
LATENCY_METRICS = ("latency_per_call_mean_s", "latency_per_call_median_s", "latency_per_call_p95_s",
                   "episode_latency_sum_mean_s", "episode_latency_sum_median_s",
                   "episode_latency_sum_p95_s", "latency_per_control_step_s", "total_recorded_latency_s")
_MISSING = object()

TIMING_EVIDENCE_SIDES = (("baseline", BASE_H), ("new", NEW_H))
CALIBRATION_TASK = "can"
CALIBRATION_EPISODES = 3
CALIBRATION_TOLERANCE = 0.10
CALIBRATION_KIND = ("operational calibration gate: for each of the 6 can method/K conditions the median "
                    "per-call latency on 3 scenes is within +/-10% of the H=8 baseline median; this is NOT a "
                    "statistical equivalence test and NOT proof of continuous exclusive GPU load")
EVIDENCE_LIMITATION = ("Timing evidence paths and SHA-256 hashes establish artifact identity only; they do not "
                       "verify the declarations themselves (GPU UUID, exclusivity, CPU threads) nor that the "
                       "GPU was exclusively loaded throughout both runs.")
CAN6_GATE = "can6_operational_calibration"

ANALYSIS_PURPOSES = ("primary", "timing")
BASELINE_ROLES = ("historical", "current_environment")
SAME_ENVIRONMENT_STAGE = "same_environment"
SAME_ENVIRONMENT_GATE = "full_same_environment_h8_h2"
SUCCESS_RATE_ROLES = {"primary": "primary", "timing": "timing_reference_descriptive_only"}
SUCCESS_RATE_NOTES = {
    "primary": "Success rates are the primary H2 vs H8 comparison; H=8 is the historical baseline "
               "(timing_replay outputs are never read in a primary report).",
    "timing": "Success rates in this timing report are descriptive timing-reference values only; they do "
              "not replace or update the primary report's success-rate comparison.",
}
BASELINE_H8_ROLES = {
    "primary": "historical H8 primary success-rate reference",
    "timing": "H8 timing reference (historical results or same-GPU timing replay)",
}
TIMING_REPLAY_DIR = "timing_replay"
TIMING_REPLAY_STAGE = "timing_replay"
TIMING_REPLAY_TASK = "transport"
TIMING_REPLAY_WORKER = "gpu0_transport"
TIMING_REPLAY_EPISODES = 50
TIMING_REPLAY_DIGESTS = ("bank_sha256", "checkpoint_sha256", "jsonl_sha256", "meta_sha256")
TIMING_REPLAY_GATE = "full_same_gpu_timing_reference_replay"
TIMING_REPLAY_KIND = ("full same-GPU timing-reference replay: all 18 transport H=8 conditions (2 methods x 3 "
                      "training seeds x K 1/4/16, 50 episodes each) were re-run on the same GPU as the new H=2 "
                      "results; every receipt check is re-verified against the loaded records/metadata and the "
                      "actual JSONL/meta SHA-256. No latency match to the historical H=8 run is required or "
                      "implied. This is NOT a statistical equivalence test and NOT proof of continuous "
                      "exclusive GPU load")
MULTI_ROOT_LATENCY_REASON = ("multiple --new-results roots (mixed GPU workers): separate per-GPU timing reports "
                             "required; latency values are raw descriptive only")
CPU_LOAD_WARNING = ("cpu_affinity is declared provenance only and is not verified; neither the calibration "
                    "gate nor the timing replay guarantees the same CPU load during both runs")

LIMITATIONS = [
    "Episode RNG streams are aligned by policy-call index, not by physics step: the n-th initial-noise "
    "draw happens after ~2n control steps at H=2 but ~8n at H=8, so the same episode seed does not give "
    "the same noise at the same simulator state across H.",
    "The observation history is updated at every control step under both H (rollout pushes every "
    "observation); H changes when the policy consumes the latest consecutive observations and replans "
    "(every 2 vs 8 control steps), not the spacing of history collection. Differences describe the whole "
    "closed-loop policy, not sampler quality in isolation.",
    "Wall-clock latency on a shared GPU is confounded by concurrent load. Cross-H latency is official only "
    "with an explicitly supplied --timing-evidence file whose artifacts exist with matching SHA-256, whose "
    "runtime/dtype match the sidecars, which declares the same GPU UUID and CPU threads and exclusive=true "
    "on both sides, and whose calibration receipt passes the operational calibration gate. Raw "
    "timing_provenance declarations and identical device strings (e.g. cuda:0) are never sufficient; "
    "otherwise timing is descriptive only.",
    EVIDENCE_LIMITATION + " The calibration gate is an operational check, not statistical equivalence.",
    "Policy-call and NFE medians/p95 and per-seed totals (calls, NFE, recorded latency) are descriptive "
    "cost metrics; totals depend on episode lengths, which H and success change.",
    "Baseline H=8 results are reused observationally. This is valid only if implementation, runtime "
    "versions, checkpoint, bank and protocol match; the audit checks recorded metadata and cannot detect "
    "unrecorded differences (drivers, hardware, uncommitted code outside the hashed policy-path files).",
    "Bootstrap intervals resample scenes within one training seed (scene uncertainty conditional on that "
    "checkpoint). Across-training-seed variation is only the sample SD (ddof=1) over 3 seeds, too few for "
    "formal inference. No superiority or equivalence conclusion is drawn.",
    "H changes episode duration on success. Success-only control steps condition on success and are not "
    "a paired cost comparison; all-episode costs include failures that run to the horizon.",
    "K4H2 vs K16H8 have approximately the same nominal NFE per control step (K/H = 2); measured cost is "
    "not equal (per-call overhead, number of calls and episode length differ).",
    "A report merging several --new-results roots (H=2 produced by different GPU workers) is never an "
    "official latency comparison from one evidence file; each GPU worker needs its own timing report.",
    "A timing_replay receipt is a full same-GPU timing-reference replay of the transport H=8 conditions, "
    "not an equivalence test against the historical H=8 run; success rates of a timing report are "
    "descriptive and do not replace the primary report.",
]


# ---------------------------------------------------------------- helpers

def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def noise_shape(text):
    """(prediction_horizon, action_dim) from the adapter's initial_noise description."""
    m = NOISE_RE.search(text) if isinstance(text, str) else None
    return (int(m[1]), int(m[2])) if m else None


def _mean_sd(values):
    """Mean and sample SD (ddof=1); None unless every value is present and n >= 2."""
    if len(values) < 2 or any(v is None for v in values):
        return None, None
    a = np.asarray(values, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1))


def _diff(a, b):
    return None if a is None or b is None else a - b


def _cap(errors):
    return errors if len(errors) <= MAX_ERRORS else errors[:MAX_ERRORS] + [f"... {len(errors) - MAX_ERRORS} more"]


# ---------------------------------------------------------------- one condition

def _read_json(path, errors):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        errors.append(f"missing {path.name}")
    except (OSError, ValueError) as exc:
        errors.append(f"unreadable {path.name}: {exc}")
    return None


def _read_jsonl(path, errors):
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    except (OSError, ValueError) as exc:
        errors.append(f"unreadable {path.name}: {exc}")
        return []


def _meta_task(meta, am, err):
    try:
        env_task = task_from_env(meta["env_metadata"])
    except ValueError as exc:
        err.append(str(exc))
        env_task = None
    name = am.get("task")
    if name is None:
        return env_task
    if not isinstance(name, str) or name not in TASKS:
        err.append(f"adapter_metadata.task {name!r} is unknown")
        return env_task
    if env_task and env_task.name != name:
        err.append(f"adapter_metadata.task {name!r} != env_metadata task {env_task.name!r}")
    return TASKS[name]


def _meta_errors(meta, cond):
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
            if not _is_int(src.get(key)) or src.get(key) != value:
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
        if not (isinstance(ps, list) and len(ps) == 2 and all(_is_int(x) for x in ps)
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
    mixed = [key for key in RECORD_RUN_KEYS if r.get(key, _MISSING) != rc.get(key, _MISSING)]
    if mixed:
        e.append(f"record fields differ from meta run_config: {mixed}")
    if not isinstance(r.get("success"), bool):
        e.append("success must be boolean")
    n = r.get("n_calls")
    if not _is_int(n) or n < 1:
        return e + [f"n_calls {n!r} must be a positive integer"]
    nfe, lat = r.get("nfe_per_call"), r.get("latency_s_per_call")
    if not isinstance(nfe, list):
        e.append("nfe_per_call must be a list")
    elif len(nfe) != n:
        e.append(f"len(nfe_per_call)={len(nfe)} != n_calls={n}")
    elif any(not _is_int(x) for x in nfe):
        e.append("nfe_per_call entries must be integers")
    else:
        if any(x != k for x in nfe):
            e.append(f"measured NFE per call {sorted(set(nfe))} != K={k}")
        if not _is_int(r.get("nfe_total")) or r["nfe_total"] != sum(nfe):
            e.append(f"nfe_total {r.get('nfe_total')!r} != sum(nfe_per_call)={sum(nfe)}")
    if not isinstance(lat, list):
        e.append("latency_s_per_call must be a list")
    elif len(lat) != n:
        e.append(f"len(latency_s_per_call)={len(lat)} != n_calls={n}")
    elif any(not _is_finite_number(x) or x < 0 for x in lat):
        e.append("latency_s_per_call must be finite and nonnegative")
    steps, horizon = r.get("control_steps"), rc.get("horizon")
    if not _is_int(steps) or not (n - 1) * h < steps <= n * h:
        e.append(f"control_steps {steps!r} inconsistent with n_calls={n}, H={h}")
    elif _is_int(horizon) and steps > horizon:
        e.append(f"control_steps {steps} > horizon {horizon}")
    term = r.get("termination")
    if r.get("success") is True and term != "success":
        e.append("success without termination 'success'")
    elif r.get("success") is False and term not in ("done", "horizon"):
        e.append(f"failure with termination {term!r}")
    elif term == "horizon" and steps != horizon:
        e.append("termination 'horizon' before the episode horizon")
    return e


def _record_errors(records, meta, cond, expected_episodes):
    rc = meta.get("run_config") if isinstance(meta, dict) else None
    rc = rc if isinstance(rc, dict) else {}
    err = []
    if len(records) != expected_episodes:
        err.append(f"{len(records)} episodes != expected {expected_episodes}")
    if any(not isinstance(r, dict) for r in records):
        return err + ["records must be JSON objects"]
    ids = [r.get("initial_state_id") for r in records]
    seeds = [r.get("episode_seed") for r in records]
    if any(not isinstance(i, str) for i in ids) or any(not _is_int(s) for s in seeds):
        return err + ["initial_state_id must be strings and episode_seed integers"]
    if len(set(ids)) != len(ids):
        err.append(f"duplicate scenes: {len(ids) - len(set(ids))} repeated initial_state_id")
    if len(set(seeds)) != len(seeds):
        err.append("duplicate episode_seed values")
    base = rc.get("base_seed")
    if _is_int(base) and sorted(seeds) != list(range(base, base + len(seeds))):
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


def condition_stats(records):
    """Descriptive per-seed statistics of one validated condition."""
    calls = np.array([r["n_calls"] for r in records], dtype=np.float64)
    nfe = np.array([r["nfe_total"] for r in records], dtype=np.float64)
    steps = np.array([r["control_steps"] for r in records], dtype=np.float64)
    lat_calls = np.array([x for r in records for x in r["latency_s_per_call"]], dtype=np.float64)
    lat_ep = np.array([sum(r["latency_s_per_call"]) for r in records], dtype=np.float64)
    success_steps = [r["control_steps"] for r in records if r["success"]]
    n, wins = len(records), sum(r["success"] for r in records)
    return {
        "episodes": n, "successes": wins, "success_rate": wins / n,
        "policy_calls_mean": float(calls.mean()), "policy_calls_median": float(np.median(calls)),
        "policy_calls_p95": float(np.percentile(calls, 95)),
        "nfe_total_mean": float(nfe.mean()), "nfe_total_median": float(np.median(nfe)),
        "nfe_total_p95": float(np.percentile(nfe, 95)),
        "total_policy_calls": int(calls.sum()), "total_nfe": int(nfe.sum()),
        "total_recorded_latency_s": float(lat_ep.sum()),
        "nfe_per_control_step": float(nfe.sum() / steps.sum()),
        "policy_calls_per_control_step": float(calls.sum() / steps.sum()),
        "control_steps_mean_all": float(steps.mean()),
        "control_steps_mean_success_only": float(np.mean(success_steps)) if success_steps else None,
        "latency_per_call_mean_s": float(lat_calls.mean()),
        "latency_per_call_median_s": float(np.median(lat_calls)),
        "latency_per_call_p95_s": float(np.percentile(lat_calls, 95)),
        "episode_latency_sum_mean_s": float(lat_ep.mean()),
        "episode_latency_sum_median_s": float(np.median(lat_ep)),
        "episode_latency_sum_p95_s": float(np.percentile(lat_ep, 95)),
        "latency_per_control_step_s": float(lat_ep.sum() / steps.sum()),
    }


def timing_flags(meta, records):
    """Seed-level timing flags. timing_provenance values are unsupported declarations, not evidence."""
    prov = meta.get("timing_provenance") if isinstance(meta.get("timing_provenance"), dict) else {}
    gpu = prov.get("physical_gpu_uuid") or prov.get("gpu_uuid")
    return {"timing_comparable": all(r.get("timing") == "comparable" for r in records),
            "device": meta["run_config"].get("device"),
            "timing_provenance_present": bool(prov),
            "physical_gpu": gpu if isinstance(gpu, str) and gpu else None,
            "no_shared_load_declared": prov.get("no_shared_load") is True or prov.get("shared_load") is False}


def _is_runner_output(path):
    """Replanning runner layout: <exp>/main/outputs/<task>_<method>_seed<s>_k<K>_h<H>.jsonl."""
    return path.parent.name == "outputs" and path.parent.parent.name == "main"


def _is_main_result(path):
    """Exactly the baseline <task>/main/<file> layout or the runner main/outputs/<file> layout."""
    return path.parent.name == "main" or _is_runner_output(path)


def _has_runner_name(path):
    """Runner-named outputs (<task>_<method>_...): main/outputs or timing_replay/outputs."""
    return path.parent.name == "outputs" and path.parent.parent.name in ("main", TIMING_REPLAY_DIR)


def _in_timing_replay(root, rel_dirs):
    return root.name.lower() == TIMING_REPLAY_DIR or TIMING_REPLAY_DIR in {p.lower() for p in rel_dirs}


def _is_timing_replay_output(root, rel_dirs):
    """Exactly <root>/timing_replay/outputs/<file>, or <root>/outputs/<file> when root is timing_replay."""
    return (tuple(rel_dirs) == (TIMING_REPLAY_DIR, "outputs")
            or (root.name == TIMING_REPLAY_DIR and tuple(rel_dirs) == ("outputs",)))


def load_condition(path, expected_episodes=50):
    """Load and audit one JSONL + .meta.json. Returns a dict with valid/errors/stats."""
    path = Path(path)
    m = FILE_RE.match(path.name)
    if not m:
        raise ValueError(f"{path.name} is not <name>_seed<s>_k<K>_h<H>.jsonl")
    dir_task = path.parent.parent.name if path.parent.parent.name in TASKS else None
    prefix = m["name"].split("_")[0]
    cond = {"path": str(path), "task": dir_task, "method": prefix if prefix in METHODS else None,
            "train_seed": int(m["seed"]), "steps": int(m["k"]), "action_horizon": int(m["h"]),
            "errors": [], "valid": False, "meta": None, "records": [], "stats": None, "timing": None}
    meta = _read_json(Path(str(path) + ".meta.json"), cond["errors"])
    records = _read_jsonl(path, cond["errors"])
    try:
        if isinstance(meta, dict):
            cond["errors"] += _meta_errors(meta, cond)
            if (_has_runner_name(path) and cond["task"] and cond["method"]
                    and m["name"] != f"{cond['task']}_{cond['method']}"):
                cond["errors"].append(f"file name {m['name']!r} != metadata "
                                      f"'{cond['task']}_{cond['method']}'")
        elif meta is not None:
            cond["errors"].append("meta is not a JSON object")
        cond["errors"] += _record_errors(records, meta, cond, expected_episodes)
        if not cond["errors"]:
            stats, timing = condition_stats(records), timing_flags(meta, records)
            cond.update(valid=True, meta=meta, records=records, stats=stats, timing=timing)
    except (TypeError, KeyError, AttributeError, ValueError, IndexError) as exc:
        # malformed metadata must make the condition invalid, never crash the audit
        cond.update(valid=False, meta=None, records=[], stats=None, timing=None)
        cond["errors"].append(f"audit could not parse condition: {type(exc).__name__}: {exc}")
    cond["errors"] = _cap(cond["errors"])
    return cond


def _collect(root, h, expected_episodes, timing_replay=False, excluded=None):
    """{(task, method, seed, K): condition} for main results with this H; plus unattributed files.

    timing_replay=False (primary analysis, and every new H=2 root): files under a timing_replay
    directory (or a root named timing_replay) are never read; their paths are appended to
    ``excluded``. timing_replay=True (baseline of a timing analysis only): the exact timing-replay
    output layout is read in addition to the main layouts. Each condition records its ``source``
    ("main" or "timing_replay") and ``source_root``.
    """
    root = Path(root)
    if not root.is_dir():
        return {}, [], [f"{root} is not a directory; every H={h} condition is missing"]
    found, unattributed = {}, []
    for path in sorted(root.rglob("*.jsonl")):
        m = FILE_RE.match(path.name)
        rel_dirs = path.relative_to(root).parts[:-1]
        dirs = {p.lower() for p in rel_dirs}
        if not m or dirs & SKIP_DIRS:
            continue
        source = "main"
        if _in_timing_replay(root, rel_dirs):
            if not (timing_replay and _is_timing_replay_output(root, rel_dirs)):
                if excluded is not None:
                    excluded.append(str(path))
                continue
            source = "timing_replay"
        elif not _is_main_result(path):
            continue
        if int(m["h"]) != h or int(m["k"]) not in STEPS or int(m["seed"]) not in TRAIN_SEEDS:
            continue
        cond = load_condition(path, expected_episodes)
        cond.update(source=source, source_root=str(root))
        if cond["task"] is None or cond["method"] is None:
            unattributed.append({"path": str(path), "errors": cond["errors"] or ["task/method unknown"]})
            continue
        found.setdefault((cond["task"], cond["method"], cond["train_seed"], cond["steps"]), []).append(cond)
    out = {}
    for key, conds in found.items():
        cond = conds[0]
        if len(conds) > 1:
            cond.update(valid=False, stats=None)
            cond["errors"].append("duplicate condition files: " + ", ".join(c["path"] for c in conds))
        out[key] = cond
    return out, unattributed, []


def normalize_tasks(tasks=None):
    """None -> all TASK_NAMES; else a nonempty list/tuple of unique known names (canonical order)."""
    if tasks is None:
        return TASK_NAMES
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, (list, tuple)):
        raise ValueError(f"tasks must be a list of task names from {TASK_NAMES}, got {tasks!r}")
    if not tasks:
        raise ValueError("tasks must be nonempty")
    unknown = [t for t in tasks if t not in TASK_NAMES]
    if unknown:
        raise ValueError(f"unknown tasks {unknown}; choose from {list(TASK_NAMES)}")
    if len(set(tasks)) != len(tasks):
        raise ValueError(f"duplicate tasks in {list(tasks)}")
    return tuple(t for t in TASK_NAMES if t in tasks)


def normalize_new_roots(new_results):
    """One root (str/PathLike) or a nonempty list/tuple of distinct, non-nested roots -> list of Paths."""
    if isinstance(new_results, (str, os.PathLike)):
        return [Path(new_results)]
    if not isinstance(new_results, (list, tuple)) or not new_results:
        raise ValueError("new_results must be a path or a nonempty list of paths")
    if any(not isinstance(r, (str, os.PathLike)) for r in new_results):
        raise ValueError("every new_results root must be a path")
    roots = [Path(r) for r in new_results]
    resolved = [r.resolve() for r in roots]
    for (i, a), (j, b) in itertools.combinations(enumerate(resolved), 2):
        if a == b or a in b.parents or b in a.parents:
            raise ValueError(f"--new-results roots must be distinct and not nested: {roots[i]} vs {roots[j]}")
    return roots


def _collect_new(roots, expected_episodes, excluded):
    """Merge H=2 conditions across roots. A key found in several roots invalidates the first-seen
    condition (never overwritten, never content-compared). Returns (sides, unattributed, notes, dups)."""
    merged, unattributed, notes, dups = {}, [], [], []
    for root in roots:
        found, bad, note = _collect(root, NEW_H, expected_episodes, timing_replay=False, excluded=excluded)
        unattributed += bad
        notes += note
        for key, cond in found.items():
            prev = merged.get(key)
            if prev is None:
                merged[key] = cond
                continue
            prev.update(valid=False, stats=None)
            prev["errors"].append(f"duplicate condition across --new-results roots: {prev['path']} and {cond['path']}")
            task, method, seed, k = key
            dups.append({"task": task, "method": method, "train_seed": seed, "steps": k,
                         "action_horizon": NEW_H, "paths": [prev["path"], cond["path"]]})
    return merged, unattributed, notes, dups


# ---------------------------------------------------------------- pairs

def _policy_hashes(runtime):
    impl = runtime.get("implementation_sha256") or {}
    hashes = {name: impl.get(name) for name in POLICY_PATH_FILES}
    hashes.update({k: v for k, v in impl.items() if "policy_models" in k})
    model = runtime.get("model_implementation_sha256")
    if isinstance(model, dict):
        hashes.update({f"policy_models/{k}": v for k, v in model.items()})
    return hashes


def pair_mismatches(new, base, compare_steps=True):
    """Metadata invariants between two valid conditions. Returns (blocking, warnings)."""
    a, b = new["meta"], base["meta"]
    out, warn = [], []
    keys = RUN_CONFIG_PAIR_KEYS + (("steps",) if compare_steps else ())
    out += [f"run_config.{k}" for k in keys
            if a["run_config"].get(k, _MISSING) != b["run_config"].get(k, _MISSING)]
    am_a, am_b = a["adapter_metadata"], b["adapter_metadata"]
    skip = H_KEYS | PATH_KEYS | (set() if compare_steps else K_KEYS)
    out += [f"adapter_metadata.{k}" for k in sorted((set(am_a) | set(am_b)) - skip)
            if am_a.get(k, _MISSING) != am_b.get(k, _MISSING)]
    if am_a["prediction_slice"][0] != am_b["prediction_slice"][0]:
        out.append("adapter_metadata.prediction_slice start")
    if a["env_metadata"] != b["env_metadata"]:
        out.append("env_metadata")
    ra, rb = a["runtime"], b["runtime"]
    out += [f"runtime.{k}" for k in RUNTIME_VERSION_KEYS if ra.get(k, _MISSING) != rb.get(k, _MISSING)]
    ha, hb = _policy_hashes(ra), _policy_hashes(rb)
    for name in sorted(set(ha) | set(hb)):
        if name in ha and name in hb:
            if ha[name] != hb[name]:
                out.append(f"implementation hash {name}")
        else:
            warn.append(f"model code hash {name} recorded on one side only; not verified")
    if ra.get("platform") != rb.get("platform"):
        warn.append("runtime.platform differs")
    if new["records"][0]["split"] != base["records"][0]["split"]:
        out.append("split")
    scenes = lambda c: {(r["initial_state_id"], r["episode_seed"]) for r in c["records"]}  # noqa: E731
    if scenes(new) != scenes(base):
        out.append("scene ids / episode seeds differ")
    return out, warn


def _task_invariants(cond):
    rc = cond["meta"]["run_config"]
    return {"run_config.bank_sha256": rc.get("bank_sha256"), "run_config.horizon": rc.get("horizon"),
            "run_config.base_seed": rc.get("base_seed"), "split": cond["records"][0]["split"],
            "scene ids / episode seeds": sorted((r["initial_state_id"], r["episode_seed"])
                                               for r in cond["records"])}


def design_mismatches(sides, tasks=TASK_NAMES):
    """Full-factorial invariants over every valid condition on both sides. Returns (problems, warnings).

    Per task: bank hash, horizon, base seed, split and scene ids + episode seeds are shared by every
    method, training seed, K and H. Per task/method/training seed: checkpoint, plugin, adapter/inference
    metadata (normalization, noise shape, dtype, ...), env and runtime match across every K and H; only
    the K grid and the H slice may differ. Pair checks alone miss a change applied to both H sides.
    """
    problems, warnings, task_ref, group_ref = [], [], {}, {}
    for task, method, seed, k in itertools.product(tasks, METHODS, TRAIN_SEEDS, STEPS):
        for h in (NEW_H, BASE_H):
            cond = sides[h].get((task, method, seed, k))
            if not (cond and cond["valid"]):
                continue
            tag = f"{method}/seed{seed}/H{h}K{k}"
            inv = _task_invariants(cond)
            ref_tag, ref_inv = task_ref.setdefault(task, (tag, inv))
            bad = [name for name in inv if inv[name] != ref_inv[name]]
            if bad:
                problems.append({"pair": f"design {task}: {tag} vs {ref_tag}", "mismatches": bad})
            ref_tag, ref_k, ref = group_ref.setdefault((task, method, seed), (tag, k, cond))
            if ref is not cond:
                blocking, warn = pair_mismatches(cond, ref, compare_steps=(k == ref_k))
                label = f"design {task}: {tag} vs {ref_tag}"
                warnings += [f"{label}: {w}" for w in warn]
                if blocking:
                    problems.append({"pair": label, "mismatches": blocking})
    return problems, list(dict.fromkeys(warnings))


def latency_comparability(new, base):
    """Pair-level timing prerequisites. Never sufficient alone: official latency also needs validated
    timing evidence. The same device string (e.g. cuda:0) is not physical GPU identity."""
    reasons = []
    for label, t in (("new", new["timing"]), ("baseline", base["timing"])):
        if not t["timing_comparable"]:
            reasons.append(f"{label}: records not marked timing comparable")
    if new["timing"]["device"] != base["timing"]["device"]:
        reasons.append("different device settings")
    return not reasons, reasons


# ---------------------------------------------------------------- timing evidence

def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_artifact(ref, base_dir, label, reasons):
    """{path, sha256} -> resolved path if the file exists and its SHA-256 matches; else None + reason."""
    if not (isinstance(ref, dict) and isinstance(ref.get("path"), str) and ref["path"]
            and isinstance(ref.get("sha256"), str) and ref["sha256"]):
        reasons.append(f"{label}: must be {{path, sha256}} with nonempty strings")
        return None
    path = base_dir / ref["path"]
    try:
        actual = _sha256_file(path)
    except FileNotFoundError:
        reasons.append(f"{label}: {ref['path']} does not exist")
        return None
    except OSError as exc:
        reasons.append(f"{label}: cannot read {ref['path']}: {exc}")
        return None
    if actual != ref["sha256"].lower():
        reasons.append(f"{label}: sha256 mismatch for {ref['path']}")
        return None
    return path


def validate_calibration_receipt(doc):
    """Operational calibration gate (not statistical equivalence). Returns (reasons, checks)."""
    if not isinstance(doc, dict):
        return ["calibration receipt is not a JSON object"], []
    reasons, checks, seen = [], [], []
    if doc.get("stage") != "calibration":
        reasons.append(f"calibration receipt stage {doc.get('stage')!r} != 'calibration'")
    if doc.get("pass") is not True:
        reasons.append("calibration receipt pass is not true")
    for key in ("experiment_id", "plan_sha256", "created_at"):
        if not isinstance(doc.get(key), str) or not doc[key]:
            reasons.append(f"calibration receipt {key} missing")
    tol = doc.get("latency_tolerance")
    if not _is_finite_number(tol) or not math.isclose(tol, CALIBRATION_TOLERANCE, abs_tol=1e-12):
        reasons.append(f"calibration latency_tolerance {tol!r} != {CALIBRATION_TOLERANCE}")
    raw = doc.get("checks")
    if not isinstance(raw, list):
        return reasons + ["calibration receipt checks must be a list"], checks
    for i, c in enumerate(raw):
        label = f"calibration check {i}"
        if not isinstance(c, dict):
            reasons.append(f"{label} is not an object")
            continue
        task, method, steps = c.get("task"), c.get("method"), c.get("steps")
        if task != CALIBRATION_TASK or method not in METHODS or not _is_int(steps) or steps not in STEPS:
            reasons.append(f"{label}: task/method/steps {task!r}/{method!r}/{steps!r} not a can "
                           f"diffusion|flow K{STEPS} condition")
            continue
        label = f"calibration {task}/{method}/K{steps}"
        for key in ("n_scenes", "episodes"):
            if not _is_int(c.get(key)) or c[key] != CALIBRATION_EPISODES:
                reasons.append(f"{label}: {key} {c.get(key)!r} != {CALIBRATION_EPISODES}")
        new, old, ratio = c.get("latency_median_s"), c.get("baseline_latency_median_s"), c.get("ratio")
        seen.append((task, method, steps))
        if not all(_is_finite_number(x) and x > 0 for x in (new, old)):
            reasons.append(f"{label}: latency medians must be finite and positive")
            continue
        computed = new / old
        if abs(computed - 1) > CALIBRATION_TOLERANCE + 1e-12:
            reasons.append(f"{label}: median ratio {computed:.4f} outside +/-{CALIBRATION_TOLERANCE:.0%}")
        if not _is_finite_number(ratio) or not math.isclose(ratio, computed, rel_tol=1e-9, abs_tol=1e-12):
            reasons.append(f"{label}: recorded ratio {ratio!r} != computed {computed!r}")
        checks.append({"task": task, "method": method, "steps": steps, "latency_median_s": new,
                       "baseline_latency_median_s": old, "computed_ratio": computed})
    expected = {(CALIBRATION_TASK, m, k) for m in METHODS for k in STEPS}
    if len(raw) != len(expected) or len(set(seen)) != len(seen) or set(seen) != expected:
        reasons.append(f"calibration checks must be exactly the {len(expected)} unique "
                       f"{CALIBRATION_TASK} method x K{STEPS} conditions")
    return reasons, checks


def _nonempty_str(x):
    return isinstance(x, str) and bool(x)


def validate_timing_replay_receipt(doc, sides, tasks=TASK_NAMES, analysis_purpose="timing"):
    """Full same-GPU timing-reference replay receipt (prepare-agent contract). Returns (reasons, checks).

    {"experiment_id", "worker": "gpu0_transport", "stage": "timing_replay", "pass": true, "plan_sha256",
     "created_at", "checks": [{"name", "task": "transport", "method", "train_seed", "steps",
                               "episodes": 50, "bank_sha256", "checkpoint_sha256", "jsonl_sha256",
                               "meta_sha256"}, ...]}

    Valid only for analysis_purpose "timing" with tasks exactly ("transport",). Exactly 18 unique
    transport method x train seed x K checks; each must match a valid, loaded H=8 timing_replay
    condition (checkpoint/bank hash, episode count) and the SHA-256 of its actual JSONL and
    .meta.json. The pass flag is required but never trusted on its own. No historical-latency
    tolerance is applied and no calibration episodes are required.
    """
    if not isinstance(doc, dict):
        return ["timing_replay receipt is not a JSON object"], []
    reasons, checks, seen = [], [], []
    if doc.get("stage") != TIMING_REPLAY_STAGE:
        reasons.append(f"timing_replay receipt stage {doc.get('stage')!r} != {TIMING_REPLAY_STAGE!r}")
    if doc.get("worker") != TIMING_REPLAY_WORKER:
        reasons.append(f"timing_replay receipt worker {doc.get('worker')!r} != {TIMING_REPLAY_WORKER!r}")
    if doc.get("pass") is not True:
        reasons.append("timing_replay receipt pass is not true")
    for key in ("experiment_id", "plan_sha256", "created_at"):
        if not _nonempty_str(doc.get(key)):
            reasons.append(f"timing_replay receipt {key} missing")
    if analysis_purpose != "timing":
        reasons.append("timing_replay receipt is valid only with --analysis-purpose timing")
    if tuple(tasks) != (TIMING_REPLAY_TASK,):
        reasons.append(f"timing_replay receipt requires --tasks exactly {TIMING_REPLAY_TASK}, got {list(tasks)}")
    raw = doc.get("checks")
    if not isinstance(raw, list):
        return reasons + ["timing_replay receipt checks must be a list"], checks
    base = sides.get(BASE_H, {})
    for i, c in enumerate(raw):
        label = f"timing_replay check {i}"
        if not isinstance(c, dict):
            reasons.append(f"{label} is not an object")
            continue
        task, method, seed, steps = c.get("task"), c.get("method"), c.get("train_seed"), c.get("steps")
        if (task != TIMING_REPLAY_TASK or method not in METHODS or not _is_int(seed) or seed not in TRAIN_SEEDS
                or not _is_int(steps) or steps not in STEPS):
            reasons.append(f"{label}: task/method/train_seed/steps {task!r}/{method!r}/{seed!r}/{steps!r} not a "
                           f"{TIMING_REPLAY_TASK} diffusion|flow seed{TRAIN_SEEDS} K{STEPS} condition")
            continue
        key = (task, method, seed, steps)
        seen.append(key)
        label = f"timing_replay {task}/{method}/seed{seed}/K{steps}"
        before = len(reasons)
        if not _nonempty_str(c.get("name")):
            reasons.append(f"{label}: name missing")
        absent = [d for d in TIMING_REPLAY_DIGESTS if not _nonempty_str(c.get(d))]
        if absent:
            reasons.append(f"{label}: {absent} missing")
            continue
        episodes = c.get("episodes")
        if not _is_int(episodes) or episodes != TIMING_REPLAY_EPISODES:
            reasons.append(f"{label}: episodes {episodes!r} != {TIMING_REPLAY_EPISODES}")
        cond = base.get(key)
        if cond is None or not cond["valid"]:
            reasons.append(f"{label}: no valid loaded H={BASE_H} condition to verify against")
            continue
        if cond.get("source") != "timing_replay":
            reasons.append(f"{label}: loaded H={BASE_H} condition {cond['path']} is not a timing_replay output")
            continue
        rc = cond["meta"]["run_config"]
        for d in ("checkpoint_sha256", "bank_sha256"):
            if c[d] != rc.get(d):
                reasons.append(f"{label}: {d} differs from loaded run_config")
        if len(cond["records"]) != episodes:
            reasons.append(f"{label}: episodes {episodes!r} != loaded record count {len(cond['records'])}")
        for d, file in (("jsonl_sha256", cond["path"]), ("meta_sha256", cond["path"] + ".meta.json")):
            try:
                actual = _sha256_file(file)
            except OSError as exc:
                reasons.append(f"{label}: cannot hash {file}: {exc}")
                continue
            if actual != c[d].lower():
                reasons.append(f"{label}: {d} mismatch for {file}")
        if len(reasons) == before:
            checks.append({"task": task, "method": method, "train_seed": seed, "steps": steps,
                           "episodes": episodes, "path": cond["path"], "verified": True})
    expected = set(itertools.product((TIMING_REPLAY_TASK,), METHODS, TRAIN_SEEDS, STEPS))
    if len(raw) != len(expected) or len(set(seen)) != len(seen) or set(seen) != expected:
        reasons.append(f"timing_replay checks must be exactly the {len(expected)} unique {TIMING_REPLAY_TASK} "
                       f"method x train seed x K{STEPS} conditions")
    return reasons, checks


def _cpu_affinity(side):
    """Declared cpu_affinity: nonempty string or nonempty list of nonnegative ints; else None (+ malformed)."""
    v = side.get("cpu_affinity")
    if v is None:
        return None, False
    if _nonempty_str(v) or (isinstance(v, list) and v and all(_is_int(x) and x >= 0 for x in v)):
        return v, False
    return None, True


def validate_same_environment_receipt(doc, sides, evidence_sides, tasks=TASK_NAMES):
    """Verify every fresh H8/H2 result against its receipt and shared runtime profile.

    Each check identifies one task/method/train_seed/steps/action_horizon condition, its
    50 episodes, checkpoint/bank hashes, and the actual JSONL/meta hashes. This is an
    artifact audit; GPU exclusivity remains a declaration, not continuous load telemetry.
    """
    if not isinstance(doc, dict):
        return ["same_environment receipt is not a JSON object"], []
    reasons, checks, seen = [], [], []
    if doc.get("stage") != SAME_ENVIRONMENT_STAGE:
        reasons.append("same_environment receipt stage mismatch")
    if doc.get("experiment_id") != "1106_replanning-h200":
        reasons.append("same_environment receipt experiment_id mismatch")
    if doc.get("pass") is not True or doc.get("error") is not None:
        reasons.append("same_environment receipt must pass without an error")
    if not _nonempty_str(doc.get("created_at")):
        reasons.append("same_environment receipt created_at missing")
    digest = doc.get("plan_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        reasons.append("same_environment receipt plan_sha256 malformed")
    profile = doc.get("profile")
    if not isinstance(profile, dict):
        reasons.append("same_environment receipt profile missing")
        profile = {}
    profile_rt = profile.get("runtime")
    if not isinstance(profile_rt, dict) or any(not _nonempty_str(profile_rt.get(k))
                                              for k in RUNTIME_VERSION_KEYS):
        reasons.append("same_environment profile runtime versions missing")
        profile_rt = {}
    affinity, malformed = _cpu_affinity(profile)
    if affinity is None or malformed:
        reasons.append("same_environment profile cpu_affinity missing or malformed")
    if not _nonempty_str(profile.get("gpu_uuid")):
        reasons.append("same_environment profile gpu_uuid missing")
    for label in ("baseline", "new"):
        side = evidence_sides.get(label, {})
        if side.get("gpu_uuid") != profile.get("gpu_uuid"):
            reasons.append(f"{label}: GPU UUID differs from same_environment profile")
        if side.get("cpu_affinity") != affinity:
            reasons.append(f"{label}: cpu_affinity differs from same_environment profile")
        side_rt = side.get("runtime") or {}
        if not isinstance(side_rt, dict) or any(side_rt.get(k) != profile_rt.get(k)
                                              for k in RUNTIME_VERSION_KEYS):
            reasons.append(f"{label}: runtime differs from same_environment profile")
    raw = doc.get("checks")
    if not isinstance(raw, list):
        return reasons + ["same_environment receipt checks must be a list"], checks
    expected = set(itertools.product(tasks, METHODS, TRAIN_SEEDS, STEPS, (NEW_H, BASE_H)))
    for i, check in enumerate(raw):
        label = f"same_environment check {i}"
        if not isinstance(check, dict):
            reasons.append(f"{label} is not an object")
            continue
        fields = ("task", "method", "train_seed", "steps", "action_horizon")
        key = tuple(check.get(k) for k in fields)
        if (not all(isinstance(x, str) for x in key[:2])
                or not all(_is_int(x) for x in key[2:]) or key not in expected):
            reasons.append(f"{label}: condition outside selected matrix")
            continue
        seen.append(key)
        cond = sides.get(key[-1], {}).get(key[:-1])
        before = len(reasons)
        if cond is None or not cond["valid"] or cond.get("source") != "main":
            reasons.append(f"{label}: no valid main output for {key}")
            continue
        if not _is_int(check.get("episodes")) or check["episodes"] != 50 or len(cond["records"]) != 50:
            reasons.append(f"{label}: exactly 50 episodes required")
        for field in ("checkpoint_sha256", "bank_sha256"):
            if not _nonempty_str(check.get(field)) or check[field] != cond["meta"]["run_config"].get(field):
                reasons.append(f"{label}: {field} differs from loaded run_config")
        for field, path in (("jsonl_sha256", cond["path"]), ("meta_sha256", cond["path"] + ".meta.json")):
            digest = check.get(field)
            try:
                actual = _sha256_file(path)
            except OSError as exc:
                reasons.append(f"{label}: cannot hash {path}: {exc}")
                continue
            if not isinstance(digest, str) or actual != digest.lower():
                reasons.append(f"{label}: {field} mismatch for {path}")
        runtime = cond["meta"]["runtime"]
        if any(runtime.get(k) != profile_rt.get(k) for k in RUNTIME_VERSION_KEYS):
            reasons.append(f"{label}: runtime differs from same_environment profile")
        if len(reasons) == before:
            checks.append({**dict(zip(fields, key)), "episodes": 50, "path": cond["path"], "verified": True})
    if len(raw) != len(expected) or len(set(seen)) != len(seen) or set(seen) != expected:
        reasons.append(f"same_environment checks must be exactly the {len(expected)} unique H8/H2 conditions")
    return reasons, checks


def _evidence_side_errors(label, side, conds, base_dir):
    reasons = []
    gpu, rt, dtype, threads = side.get("gpu_uuid"), side.get("runtime"), side.get("dtype"), side.get("cpu_threads")
    if not isinstance(gpu, str) or not gpu:
        reasons.append(f"{label}: gpu_uuid missing")
    if not isinstance(rt, dict):
        reasons.append(f"{label}: runtime must be an object of version strings")
    if not isinstance(dtype, str) or not dtype:
        reasons.append(f"{label}: dtype missing")
    if not _is_int(threads) or threads < 1:
        reasons.append(f"{label}: cpu_threads {threads!r} must be a positive integer")
    if side.get("exclusive") is not True:
        reasons.append(f"{label}: exclusive is {side.get('exclusive')!r}, not true "
                       "(missing or unknown counts as false)")
    refs = side.get("evidence")
    if not isinstance(refs, list) or not refs:
        reasons.append(f"{label}: evidence must be a nonempty list of {{path, sha256}}")
    else:
        for i, ref in enumerate(refs):
            _check_artifact(ref, base_dir, f"{label}.evidence[{i}]", reasons)
    valid = [c for c in conds.values() if c["valid"]]
    if not valid:
        reasons.append(f"{label}: no valid conditions to check runtime/dtype against")
        return reasons
    if isinstance(rt, dict):
        bad = sorted({k for c in valid for k in RUNTIME_VERSION_KEYS
                      if c["meta"]["runtime"].get(k) != rt.get(k)})
        if bad:
            reasons.append(f"{label}: evidence runtime differs from sidecar runtime on {bad}")
    if any(c["meta"]["adapter_metadata"].get("dtype") != dtype for c in valid):
        reasons.append(f"{label}: evidence dtype {dtype!r} differs from sidecar adapter_metadata.dtype")
    if any(c["timing"]["physical_gpu"] not in (None, gpu) for c in valid):
        reasons.append(f"{label}: sidecar timing_provenance GPU UUID conflicts with evidence gpu_uuid")
    return reasons


def validate_timing_evidence(path, sides, tasks=TASK_NAMES, analysis_purpose="primary", baseline_role="historical"):
    """Validate an explicit timing-evidence JSON (schema_version 1) against the loaded sidecars.

    {"schema_version": 1,
     "baseline": {"gpu_uuid", "runtime": {...}, "dtype", "cpu_threads", "exclusive",
                  "evidence": [{"path", "sha256"}, ...], "cpu_affinity": optional},
     "new": {same},
     "calibration": {"receipt": {"path", "sha256"}}}

    The receipt is either the Can6 calibration receipt (stage "calibration"; unchanged +/-10%
    operational gate) or a full same-GPU timing replay receipt (stage "timing_replay"; see
    ``validate_timing_replay_receipt``). H=8 timing_replay outputs can only be validated by a
    timing_replay receipt, and a timing_replay receipt only validates timing_replay outputs.
    ``cpu_affinity`` is optional declared provenance: recorded and warned about, never a failure.
    With baseline_role "current_environment", only a "same_environment" receipt is accepted;
    its shared runtime profile and CPU affinity must match both evidence sides.

    Paths resolve relative to the evidence JSON. Hashes establish artifact identity only, not the truth
    of the declarations. Only a valid explicit file can permit an official cross-H latency comparison.
    """
    info = {"supplied": path is not None, "path": None if path is None else str(path), "valid": False,
            "reasons": [], "calibration": None, "limitation": EVIDENCE_LIMITATION, "warnings": [],
            "cpu_affinity": None}
    reasons = info["reasons"]
    if path is None:
        reasons.append("no --timing-evidence supplied; timing_provenance declarations alone are not evidence")
        return info
    path = Path(path)
    doc = _read_json(path, reasons)
    if doc is None:
        return info
    if not isinstance(doc, dict) or not _is_int(doc.get("schema_version")) or doc["schema_version"] != 1:
        reasons.append("timing evidence must be a JSON object with schema_version 1")
        return info
    base_dir = path.resolve().parent
    found = {}
    for label, h in TIMING_EVIDENCE_SIDES:
        side = doc.get(label)
        if not isinstance(side, dict):
            reasons.append(f"{label}: missing evidence object")
            continue
        found[label] = side
        reasons += _evidence_side_errors(label, side, sides.get(h, {}), base_dir)
    if len(found) == 2:
        if found["baseline"].get("gpu_uuid") != found["new"].get("gpu_uuid"):
            reasons.append("baseline and new gpu_uuid differ")
        if found["baseline"].get("cpu_threads") != found["new"].get("cpu_threads"):
            reasons.append("baseline and new cpu_threads differ")
    affinity, warnings = {}, info["warnings"]
    for label in found:
        value, malformed = _cpu_affinity(found[label])
        affinity[label] = "unknown" if value is None else value
        if malformed:
            warnings.append(f"{label}: cpu_affinity {found[label].get('cpu_affinity')!r} malformed; treated as unknown")
    if affinity:
        info["cpu_affinity"] = {**affinity, "role": "declared provenance only; not verified and not a gate"}
        unknown = [label for label, v in affinity.items() if v == "unknown"]
        if unknown:
            warnings.append(f"cpu_affinity unknown for {unknown}")
        if len(affinity) == 2 and not unknown and affinity["baseline"] != affinity["new"]:
            warnings.append(f"cpu_affinity differs (baseline {affinity['baseline']!r}, new {affinity['new']!r}); "
                            "warning only because cpu_threads must match")
        warnings.append(CPU_LOAD_WARNING)
    cal = doc.get("calibration")
    receipt_path = _check_artifact(cal.get("receipt") if isinstance(cal, dict) else None, base_dir,
                                   "calibration.receipt", reasons)
    if receipt_path is not None:
        receipt = _read_json(receipt_path, reasons)
        if receipt is not None:
            base_valid = [c for c in sides.get(BASE_H, {}).values() if c["valid"]]
            if isinstance(receipt, dict) and receipt.get("stage") == SAME_ENVIRONMENT_STAGE:
                cal_reasons, checks = validate_same_environment_receipt(receipt, sides, found, tasks)
                if baseline_role != "current_environment" or analysis_purpose != "primary":
                    cal_reasons.append("same_environment receipt requires --baseline-role current_environment "
                                       "and --analysis-purpose primary")
                info["calibration"] = {"gate": SAME_ENVIRONMENT_GATE,
                                       "kind": "full fresh H8/H2 result audit on one runtime profile",
                                       "equivalence_established": False,
                                       "historical_latency_match_required": False}
            elif isinstance(receipt, dict) and receipt.get("stage") == TIMING_REPLAY_STAGE:
                cal_reasons, checks = validate_timing_replay_receipt(receipt, sides, tasks, analysis_purpose)
                info["calibration"] = {"gate": TIMING_REPLAY_GATE, "kind": TIMING_REPLAY_KIND,
                                       "equivalence_established": False,
                                       "historical_latency_match_required": False}
            else:
                cal_reasons, checks = validate_calibration_receipt(receipt)
                if any(c.get("source") == "timing_replay" for c in base_valid):
                    cal_reasons.append("baseline H8 includes timing_replay outputs; only a timing_replay "
                                       "receipt can validate them")
                info["calibration"] = {"gate": CAN6_GATE, "kind": CALIBRATION_KIND}
            if baseline_role == "current_environment" and (not isinstance(receipt, dict)
                                                          or receipt.get("stage") != SAME_ENVIRONMENT_STAGE):
                cal_reasons.append("current_environment requires a same_environment receipt")
            info["calibration"].update(passed=not cal_reasons, reasons=cal_reasons, checks=checks)
            reasons += cal_reasons
    info["valid"] = not reasons
    return info


def _paired_row(comparison, fields, new, base, official_latency, n_boot, bootstrap_seed):
    boot = paired_success_difference(new["records"], base["records"], n_boot=n_boot, seed=bootstrap_seed)
    sa, sb = new["stats"], base["stats"]
    degenerate = boot["degenerate_bootstrap"]
    row = {"comparison": comparison, "level": "train_seed", **fields, "difference": "new - baseline",
           "new_path": new["path"], "baseline_path": base["path"], "n_pairs": boot["n_pairs"],
           "success_rate_new": sa["success_rate"], "success_rate_baseline": sb["success_rate"],
           "success_rate_diff": boot["diff"],
           # a zero-variance bootstrap [d, d] is not evidence of equivalence; report no interval
           "bootstrap_ci_low": None if degenerate else boot["ci_low"],
           "bootstrap_ci_high": None if degenerate else boot["ci_high"],
           "bootstrap_alpha": boot["alpha"], "n_boot": boot["n_boot"], "degenerate_bootstrap": degenerate,
           "bootstrap_scope": boot["scope"], "equivalence_established": False}
    for metric in COST_METRICS:
        row[f"{metric}_new"], row[f"{metric}_baseline"] = sa[metric], sb[metric]
        row[f"{metric}_diff"] = sa[metric] - sb[metric]
    row["success_only_control_steps_new"] = sa["control_steps_mean_success_only"]
    row["success_only_control_steps_baseline"] = sb["control_steps_mean_success_only"]
    row["official_latency_comparison"] = official_latency
    for metric in LATENCY_METRICS:
        row[f"descriptive_{metric}_new"] = sa[metric]
        row[f"descriptive_{metric}_baseline"] = sb[metric]
        row[f"{metric}_diff"] = sa[metric] - sb[metric] if official_latency else None
    return row


def _aggregate_paired(rows, fields):
    out = {"comparison": rows[0]["comparison"], "level": "across_train_seeds", **fields,
           "difference": "new - baseline", "n_train_seeds": len(rows),
           "train_seed_aggregation": "mean and sample SD (ddof=1) of per-seed differences",
           "equivalence_established": False}
    official = all(r["official_latency_comparison"] for r in rows)
    out["official_latency_comparison"] = official
    for metric in ("success_rate",) + COST_METRICS + LATENCY_METRICS:
        values = [r[f"{metric}_diff"] for r in rows]
        if metric in LATENCY_METRICS and not official:
            values = [None] * len(rows)
        out[f"{metric}_diff_mean"], out[f"{metric}_diff_sd_ddof1"] = _mean_sd(values)
    out["success_rate_diff_per_seed"] = [r["success_rate_diff"] for r in rows]
    return out


# ---------------------------------------------------------------- analysis

def analyze(new_results, baseline_results, expected_episodes=50, n_boot=10000, bootstrap_seed=0,
            timing_evidence=None, tasks=None, analysis_purpose="primary", baseline_role="historical"):
    """Audit + analysis report (dict). Paired numbers only when the audit is complete; latency
    differences only when, in addition, ``timing_evidence`` (a JSON path) validates and exactly one
    new-results root is supplied.

    new_results: one root or a list of roots (merged; cross-root duplicates are invalid).
    baseline_results: one root. tasks: None (all 5) or a unique subset of TASK_NAMES.
    analysis_purpose: "primary" (timing_replay never read) or "timing" (H=8 timing_replay accepted;
    success rates labelled timing_reference_descriptive_only).
    baseline_role: "historical" (default) or "current_environment" (fresh H8 primary baseline).
    """
    if not _is_int(expected_episodes) or expected_episodes < 1:
        raise ValueError("expected_episodes must be a positive integer")
    if analysis_purpose not in ANALYSIS_PURPOSES:
        raise ValueError(f"analysis_purpose must be one of {ANALYSIS_PURPOSES}, got {analysis_purpose!r}")
    if baseline_role not in BASELINE_ROLES:
        raise ValueError(f"baseline_role must be one of {BASELINE_ROLES}, got {baseline_role!r}")
    if baseline_role == "current_environment" and analysis_purpose != "primary":
        raise ValueError("current_environment baseline requires primary analysis")
    tasks = normalize_tasks(tasks)
    new_roots = normalize_new_roots(new_results)
    multi_root = len(new_roots) > 1
    excluded = {"H2": [], "H8": []}
    sides = {}
    sides[NEW_H], unattributed, notes, cross_root_dups = _collect_new(new_roots, expected_episodes, excluded["H2"])
    sides[BASE_H], bad, note = _collect(baseline_results, BASE_H, expected_episodes,
                                        timing_replay=analysis_purpose == "timing", excluded=excluded["H8"])
    unattributed += bad
    notes += note
    for h in (NEW_H, BASE_H):  # unselected tasks are outside the analysis entirely
        sides[h] = {key: c for key, c in sides[h].items() if key[0] in tasks}
    cross_root_dups = [d for d in cross_root_dups if d["task"] in tasks]
    keys = list(itertools.product(tasks, METHODS, TRAIN_SEEDS, STEPS))

    per_seed, audit = [], {}
    for h in (NEW_H, BASE_H):
        missing, invalid = [], []
        for key in keys:
            task, method, seed, k = key
            cond = sides[h].get(key)
            status = "missing" if cond is None else "valid" if cond["valid"] else "invalid"
            row = {"role": "new" if h == NEW_H else "baseline", "task": task, "method": method,
                   "train_seed": seed, "steps": k, "action_horizon": h, "status": status,
                   "path": cond["path"] if cond else None, "errors": cond["errors"] if cond else [],
                   "source": cond.get("source") if cond else None,
                   "source_root": cond.get("source_root") if cond else None}
            if status == "valid":
                row.update(cond["timing"], **cond["stats"])
            (missing if status == "missing" else invalid if status == "invalid" else []).append(
                {"task": task, "method": method, "train_seed": seed, "steps": k, "action_horizon": h,
                 **({"path": cond["path"], "errors": cond["errors"]} if cond else {})})
            per_seed.append(row)
        valid = len(keys) - len(missing) - len(invalid)
        audit[f"H{h}"] = {"expected_conditions": len(keys), "valid_conditions": valid,
                          "missing_conditions": len(missing), "invalid_conditions": len(invalid),
                          "expected_episodes": len(keys) * expected_episodes,
                          "valid_episodes": valid * expected_episodes,
                          "missing": missing, "invalid": invalid}

    pair_problems, warnings, pairs = [], [], []
    for (task, method, seed, k_new, k_base, label) in (
            [(t, m, s, k, k, "H2-H8") for t, m, s, k in keys] +
            [(t, m, s, SECONDARY[0], SECONDARY[1], "K4H2-K16H8")
             for t, m, s in itertools.product(tasks, METHODS, TRAIN_SEEDS)]):
        new, base = sides[NEW_H].get((task, method, seed, k_new)), sides[BASE_H].get((task, method, seed, k_base))
        if not (new and base and new["valid"] and base["valid"]):
            continue
        blocking, warn = pair_mismatches(new, base, compare_steps=(label == "H2-H8"))
        tag = f"{label} {task}/{method}/seed{seed}/K{k_new}vsK{k_base}"
        warnings += [f"{tag}: {w}" for w in warn]
        if blocking:
            pair_problems.append({"pair": tag, "mismatches": blocking})
        pairs.append((label, task, method, seed, k_new, k_base, new, base))
    design_problems, design_warn = design_mismatches(sides, tasks)
    warnings += design_warn

    any_missing = any(audit[f"H{h}"]["missing_conditions"] for h in (NEW_H, BASE_H))
    any_invalid = unattributed or pair_problems or design_problems or \
        any(audit[f"H{h}"]["invalid_conditions"] for h in (NEW_H, BASE_H))
    status = "invalid" if any_invalid else "incomplete" if any_missing else "complete"

    sr_role = SUCCESS_RATE_ROLES[analysis_purpose]
    aggregate = []
    for task, method, k, h in itertools.product(tasks, METHODS, STEPS, (NEW_H, BASE_H)):
        conds = [sides[h].get((task, method, s, k)) for s in TRAIN_SEEDS]
        ok = all(c and c["valid"] for c in conds)
        row = {"task": task, "method": method, "steps": k, "action_horizon": h,
               "role": "new" if h == NEW_H else "baseline", "success_rate_role": sr_role,
               "n_train_seeds_valid": sum(bool(c and c["valid"]) for c in conds),
               "status": "complete" if ok else "incomplete",
               "train_seed_aggregation": "mean and sample SD (ddof=1) across 3 training seeds"}
        for metric in ("success_rate",) + COST_METRICS + ("control_steps_mean_success_only",) + LATENCY_METRICS:
            values = [c["stats"][metric] for c in conds] if ok else []
            name = f"descriptive_{metric}" if metric in LATENCY_METRICS else metric
            row[f"{name}_mean"], row[f"{name}_sd_ddof1"] = _mean_sd(values)
        row["success_rate_per_seed"] = [c["stats"]["success_rate"] for c in conds] if ok else None
        aggregate.append(row)

    evidence = validate_timing_evidence(timing_evidence, sides, tasks=tasks, analysis_purpose=analysis_purpose,
                                        baseline_role=baseline_role)
    paired, latency_reasons = [], {f"timing evidence: {r}" for r in evidence["reasons"]}
    if multi_root:  # conservative guard: one evidence file cannot cover several GPU workers
        latency_reasons.add(MULTI_ROOT_LATENCY_REASON)
    official_latency = status == "complete" and evidence["valid"] and not multi_root
    if status == "complete":
        grouped = {}
        for label, task, method, seed, k_new, k_base, new, base in pairs:
            ok_latency, reasons = latency_comparability(new, base)
            ok_latency = ok_latency and evidence["valid"] and not multi_root
            official_latency = official_latency and ok_latency
            latency_reasons.update(reasons)
            fields = {"task": task, "method": method, "steps_new": k_new, "steps_baseline": k_base,
                      "action_horizon_new": NEW_H, "action_horizon_baseline": BASE_H,
                      "success_rate_role": sr_role}
            if label == "K4H2-K16H8":
                fields.update(nominal_nfe_per_control_step_new=k_new / NEW_H,
                              nominal_nfe_per_control_step_baseline=k_base / BASE_H,
                              cost_note="approximately the same nominal NFE per control step (K/H = 2); "
                                        "not equal measured cost")
            row = _paired_row(label, {**fields, "train_seed": seed}, new, base, ok_latency, n_boot, bootstrap_seed)
            paired.append(row)
            grouped.setdefault((label, task, method, k_new), (fields, []))[1].append(row)
        paired += [_aggregate_paired(rows, fields) for fields, rows in grouped.values()]
    else:
        latency_reasons.add(f"audit status is {status}")
    if not latency_reasons and not official_latency:
        latency_reasons.add("not all pairs have comparable timing provenance")

    warnings.append("H changes episode duration on success; compare all-episode costs, and treat "
                    "success-only control steps as descriptive (conditioned on success).")
    warnings += [f"timing evidence: {w}" for w in evidence["warnings"]]
    if not official_latency:
        warnings.append("Latency values are raw descriptive measurements, not an official cross-H "
                        "latency comparison.")
    if analysis_purpose == "timing":
        warnings.append(SUCCESS_RATE_NOTES["timing"])
    official_sr = status == "complete" and analysis_purpose == "primary"
    gate = evidence["calibration"]["gate"] if official_latency and evidence["calibration"] else None
    base_valid = [c for c in sides[BASE_H].values() if c["valid"]]
    current_environment = baseline_role == "current_environment"
    limitations = list(LIMITATIONS)
    if current_environment:
        limitations = [s for s in limitations if not s.startswith(("Baseline H=8 results are reused",
                                                                  "A timing_replay receipt",
                                                                  "Wall-clock latency on a shared GPU",
                                                                  EVIDENCE_LIMITATION))]
        limitations.append("Cross-H latency requires an explicit timing-evidence file with matching artifact "
                           "hashes, shared GPU UUID/runtime/CPU affinity, and exclusive=true declarations. "
                           "The same_environment receipt checks every H8 and H2 output against that profile.")
        limitations.append(EVIDENCE_LIMITATION)
        limitations.append("H=8 and H=2 are newly evaluated under the declared shared runtime profile. "
                           "The audit checks metadata and artifact identity; unrecorded environment and "
                           "concurrent CPU/GPU load differences remain possible.")
    return {
        "analysis": ("replanning H2 vs H8 (fresh H8/H2 evaluation in the current environment)"
                     if current_environment else "replanning H2 vs H8 (offline, observational reuse of H8 baseline)"
                     if analysis_purpose == "primary" else
                     "replanning H2 vs H8 timing reference (offline; success rates descriptive only)"),
        "analysis_purpose": analysis_purpose,
        "baseline_role": baseline_role,
        "success_rate_role": sr_role,
        "success_rate_note": ("Success rates compare fresh H2 and H8 results; H8 is the primary baseline "
                              "for the current environment." if current_environment else SUCCESS_RATE_NOTES[analysis_purpose]),
        "status": status, "official_comparison": official_sr, "official_success_rate_comparison": official_sr,
        "official_latency_comparison": official_latency,
        "latency_gate": gate,
        "latency_scope": ("mixed new-results roots: separate per-GPU timing reports required" if multi_root
                          else "single new-results root (one GPU worker)"),
        "latency_comparison_reasons": sorted(latency_reasons),
        "paired_status": "computed" if status == "complete" else
                         f"not computed: audit status is {status}; no paired deltas reported",
        "timing_evidence": evidence,
        "baseline_h8": {"role": ("fresh H8 primary success-rate reference in the current environment"
                                  if current_environment else BASELINE_H8_ROLES[analysis_purpose]),
                        "timing_replay_outputs": "accepted" if analysis_purpose == "timing" else "excluded",
                        "valid_conditions_by_source": {
                            src: sum(c.get("source") == src for c in base_valid) for src in ("main", "timing_replay")}},
        "inputs": {"new_results": (str(new_results) if isinstance(new_results, (str, os.PathLike))
                                   else [str(r) for r in new_roots]),
                   "new_results_roots": [str(r) for r in new_roots],
                   "baseline_results": str(baseline_results),
                   "tasks": list(tasks), "analysis_purpose": analysis_purpose, "baseline_role": baseline_role,
                   "expected_episodes": expected_episodes, "n_boot": n_boot, "bootstrap_seed": bootstrap_seed,
                   "timing_evidence": None if timing_evidence is None else str(timing_evidence)},
        "design": {"tasks": list(tasks), "methods": list(METHODS), "train_seeds": list(TRAIN_SEEDS),
                   "steps": list(STEPS), "action_horizons": {"new": NEW_H, "baseline": BASE_H},
                   "conditions_per_h": len(keys), "episodes_per_h": len(keys) * expected_episodes,
                   "conditions_total": 2 * len(keys), "episodes_total": 2 * len(keys) * expected_episodes,
                   "primary": "same method/task/K, H2 - H8, paired by scene id + episode seed within each "
                              "training seed",
                   "secondary": "K4H2 - K16H8, approximately the same nominal NFE per control step "
                                "(K/H = 2), not equal measured cost"},
        "audit": {**audit, "unattributed_files": unattributed, "pair_mismatches": pair_problems,
                  "design_mismatches": design_problems, "notes": notes,
                  "cross_root_duplicates": cross_root_dups, "excluded_timing_replay_files": excluded},
        "per_seed": per_seed, "aggregate": aggregate, "paired": paired,
        "warnings": warnings, "limitations": limitations,
    }


# ---------------------------------------------------------------- output

OUTPUT_FILES = ("summary.json", "per-seed.csv", "aggregate.csv", "paired.csv")


def _write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})


def write_outputs(report, output_dir):
    """summary.json + per-seed/aggregate/paired CSV. Existing files are never overwritten."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    existing = [name for name in OUTPUT_FILES if (out / name).exists()]
    if existing:
        raise FileExistsError(f"{out} already contains {existing}; choose a new --output-dir")
    with open(out / "summary.json", "x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    _write_csv(out / "per-seed.csv", report["per_seed"])
    _write_csv(out / "aggregate.csv", report["aggregate"])
    _write_csv(out / "paired.csv", report["paired"])
    return [str(out / name) for name in OUTPUT_FILES]


def main(argv=None):
    p = argparse.ArgumentParser(description="Offline H2 vs H8 replanning analysis (no evaluation, CPU only)")
    p.add_argument("--new-results", required=True, action="append", metavar="ROOT",
                   help="root containing new H=2 main/outputs (or <task>/main) results; repeat to merge roots "
                        "(duplicate conditions across roots are invalid; several roots never give an official "
                        "latency comparison)")
    p.add_argument("--baseline-results", required=True,
                   help="root containing baseline H=8 <task>/main results (timing purpose: also "
                        "timing_replay/outputs, or a root named timing_replay with outputs/)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--expected-episodes", type=int, default=50)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=0)
    p.add_argument("--timing-evidence", default=None, metavar="PATH",
                   help="timing evidence JSON (schema_version 1); required for an official latency comparison")
    p.add_argument("--tasks", nargs="+", default=list(TASK_NAMES), metavar="TASK",
                   help=f"unique subset of {' '.join(TASK_NAMES)} (default: all)")
    p.add_argument("--analysis-purpose", choices=ANALYSIS_PURPOSES, default="primary",
                   help="primary: historical H8, timing_replay never read; timing: success rates are "
                        "descriptive timing references only, H8 timing_replay outputs accepted")
    p.add_argument("--baseline-role", choices=BASELINE_ROLES, default="historical",
                   help="current_environment: fresh H8 primary baseline with a same_environment receipt")
    a = p.parse_args(argv)
    try:
        tasks = normalize_tasks(a.tasks)
        new_results = a.new_results[0] if len(a.new_results) == 1 else a.new_results
        normalize_new_roots(new_results)
        if a.baseline_role == "current_environment" and a.analysis_purpose != "primary":
            raise ValueError("current_environment baseline requires primary analysis")
    except ValueError as exc:
        p.error(str(exc))
    report = analyze(new_results, a.baseline_results, a.expected_episodes, a.n_boot, a.bootstrap_seed,
                     timing_evidence=a.timing_evidence, tasks=list(tasks), analysis_purpose=a.analysis_purpose,
                     baseline_role=a.baseline_role)
    paths = write_outputs(report, a.output_dir)
    audit = report["audit"]
    print(f"purpose: {report['analysis_purpose']} (success rate role: {report['success_rate_role']}); "
          f"tasks: {' '.join(report['design']['tasks'])}")
    print(f"status: {report['status']} (official comparison: {report['official_comparison']}, "
          f"official latency comparison: {report['official_latency_comparison']})")
    for h in ("H2", "H8"):
        print(f"{h}: {audit[h]['valid_conditions']}/{audit[h]['expected_conditions']} valid, "
              f"{audit[h]['missing_conditions']} missing, {audit[h]['invalid_conditions']} invalid")
    if audit["design_mismatches"]:
        print(f"design mismatches: {len(audit['design_mismatches'])}")
    ev = report["timing_evidence"]
    print(f"timing evidence: {'valid' if ev['valid'] else 'not valid'}"
          + ("" if ev["valid"] else f" ({len(ev['reasons'])} reasons in summary.json)"))
    print("wrote " + ", ".join(paths))
    return 0 if report["status"] == "complete" else 2
