"""Timing evidence: the explicit evidence file and the receipt it pins.

The receipt is one of: the Can6 calibration receipt (AGA single_gpu/gpu1_other), the full
transport H=8 timing_replay receipt (AGA gpu0_transport) or the same_environment receipt of a
fresh H8/H2 run (H200, or one Hawk worker for exactly its task subset). Hashes establish
artifact identity only, never the truth of declarations.
"""
import hashlib
import itertools
import math
from pathlib import Path
import re

from ..design import (EPISODES, H_BASE as BASE_H, H_NEW as NEW_H, KS as STEPS, METHODS, TASKS as TASK_NAMES,
                      TRAIN_SEEDS)
from ..h200.stages import EXPERIMENT_ID as SAME_ENVIRONMENT_EXPERIMENT_ID
from ..hawk.stages import EXPERIMENT_ID as HAWK_EXPERIMENT_ID, WORKERS as HAWK_WORKERS
from .schema import RUNTIME_VERSION_KEYS, is_finite_number, is_int, nonempty_str, read_json

# Supported same_environment identities: experiment id -> None (single root, no worker identity)
# or {worker: task subset}; a worker receipt is valid only for exactly its own task subset.
SAME_ENVIRONMENT_IDENTITIES = {SAME_ENVIRONMENT_EXPERIMENT_ID: None, HAWK_EXPERIMENT_ID: HAWK_WORKERS}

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

SAME_ENVIRONMENT_STAGE = "same_environment"
SAME_ENVIRONMENT_GATE = "full_same_environment_h8_h2"
TIMING_REPLAY_STAGE = "timing_replay"
TIMING_REPLAY_TASK = "transport"
TIMING_REPLAY_WORKER = "gpu0_transport"
TIMING_REPLAY_EPISODES = EPISODES
TIMING_REPLAY_DIGESTS = ("bank_sha256", "checkpoint_sha256", "jsonl_sha256", "meta_sha256")
TIMING_REPLAY_GATE = "full_same_gpu_timing_reference_replay"
TIMING_REPLAY_KIND = ("full same-GPU timing-reference replay: all 18 transport H=8 conditions (2 methods x 3 "
                      "training seeds x K 1/4/16, 50 episodes each) were re-run on the same GPU as the new H=2 "
                      "results; every receipt check is re-verified against the loaded records/metadata and the "
                      "actual JSONL/meta SHA-256. No latency match to the historical H=8 run is required or "
                      "implied. This is NOT a statistical equivalence test and NOT proof of continuous "
                      "exclusive GPU load")
CPU_LOAD_WARNING = ("cpu_affinity is declared provenance only and is not verified; neither the calibration "
                    "gate nor the timing replay guarantees the same CPU load during both runs")


def sha256_file(path):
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
        actual = sha256_file(path)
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
    if not is_finite_number(tol) or not math.isclose(tol, CALIBRATION_TOLERANCE, abs_tol=1e-12):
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
        if task != CALIBRATION_TASK or method not in METHODS or not is_int(steps) or steps not in STEPS:
            reasons.append(f"{label}: task/method/steps {task!r}/{method!r}/{steps!r} not a can "
                           f"diffusion|flow K{STEPS} condition")
            continue
        label = f"calibration {task}/{method}/K{steps}"
        for key in ("n_scenes", "episodes"):
            if not is_int(c.get(key)) or c[key] != CALIBRATION_EPISODES:
                reasons.append(f"{label}: {key} {c.get(key)!r} != {CALIBRATION_EPISODES}")
        new, old, ratio = c.get("latency_median_s"), c.get("baseline_latency_median_s"), c.get("ratio")
        seen.append((task, method, steps))
        if not all(is_finite_number(x) and x > 0 for x in (new, old)):
            reasons.append(f"{label}: latency medians must be finite and positive")
            continue
        computed = new / old
        if abs(computed - 1) > CALIBRATION_TOLERANCE + 1e-12:
            reasons.append(f"{label}: median ratio {computed:.4f} outside +/-{CALIBRATION_TOLERANCE:.0%}")
        if not is_finite_number(ratio) or not math.isclose(ratio, computed, rel_tol=1e-9, abs_tol=1e-12):
            reasons.append(f"{label}: recorded ratio {ratio!r} != computed {computed!r}")
        checks.append({"task": task, "method": method, "steps": steps, "latency_median_s": new,
                       "baseline_latency_median_s": old, "computed_ratio": computed})
    expected = {(CALIBRATION_TASK, m, k) for m in METHODS for k in STEPS}
    if len(raw) != len(expected) or len(set(seen)) != len(seen) or set(seen) != expected:
        reasons.append(f"calibration checks must be exactly the {len(expected)} unique "
                       f"{CALIBRATION_TASK} method x K{STEPS} conditions")
    return reasons, checks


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
        if not nonempty_str(doc.get(key)):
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
        if (task != TIMING_REPLAY_TASK or method not in METHODS or not is_int(seed) or seed not in TRAIN_SEEDS
                or not is_int(steps) or steps not in STEPS):
            reasons.append(f"{label}: task/method/train_seed/steps {task!r}/{method!r}/{seed!r}/{steps!r} not a "
                           f"{TIMING_REPLAY_TASK} diffusion|flow seed{TRAIN_SEEDS} K{STEPS} condition")
            continue
        key = (task, method, seed, steps)
        seen.append(key)
        label = f"timing_replay {task}/{method}/seed{seed}/K{steps}"
        before = len(reasons)
        if not nonempty_str(c.get("name")):
            reasons.append(f"{label}: name missing")
        absent = [d for d in TIMING_REPLAY_DIGESTS if not nonempty_str(c.get(d))]
        if absent:
            reasons.append(f"{label}: {absent} missing")
            continue
        episodes = c.get("episodes")
        if not is_int(episodes) or episodes != TIMING_REPLAY_EPISODES:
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
                actual = sha256_file(file)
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


def cpu_affinity(side):
    """Declared cpu_affinity: nonempty string or nonempty list of nonnegative ints; else None (+ malformed)."""
    v = side.get("cpu_affinity")
    if v is None:
        return None, False
    if nonempty_str(v) or (isinstance(v, list) and v and all(is_int(x) and x >= 0 for x in v)):
        return v, False
    return None, True


def same_environment_identity_errors(doc, tasks):
    """Experiment id must be supported; a worker identity must name a known worker and cover
    exactly that worker's task subset, which must also be the analysed task selection."""
    experiment = doc.get("experiment_id")
    if not isinstance(experiment, str) or experiment not in SAME_ENVIRONMENT_IDENTITIES:
        return ["same_environment receipt experiment_id mismatch"]
    workers = SAME_ENVIRONMENT_IDENTITIES[experiment]
    if workers is None:
        if "worker" in doc or "tasks" in doc:
            return ["same_environment receipt carries a worker identity its experiment does not define"]
        return []
    worker = doc.get("worker")
    if not isinstance(worker, str) or worker not in workers:
        return [f"same_environment receipt worker {worker!r} unknown for {experiment}"]
    expected, errors = list(workers[worker]), []
    if doc.get("tasks") != expected:
        errors.append(f"same_environment receipt tasks differ from the {worker} task subset {expected}")
    if list(tasks) != expected:
        errors.append(f"same_environment receipt of {worker} covers exactly {expected}; analysis tasks are "
                      f"{list(tasks)}")
    return errors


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
    reasons += same_environment_identity_errors(doc, tasks)
    if doc.get("pass") is not True or doc.get("error") is not None:
        reasons.append("same_environment receipt must pass without an error")
    if not nonempty_str(doc.get("created_at")):
        reasons.append("same_environment receipt created_at missing")
    digest = doc.get("plan_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        reasons.append("same_environment receipt plan_sha256 malformed")
    profile = doc.get("profile")
    if not isinstance(profile, dict):
        reasons.append("same_environment receipt profile missing")
        profile = {}
    profile_rt = profile.get("runtime")
    if not isinstance(profile_rt, dict) or any(not nonempty_str(profile_rt.get(k))
                                              for k in RUNTIME_VERSION_KEYS):
        reasons.append("same_environment profile runtime versions missing")
        profile_rt = {}
    affinity, malformed = cpu_affinity(profile)
    if affinity is None or malformed:
        reasons.append("same_environment profile cpu_affinity missing or malformed")
    if not nonempty_str(profile.get("gpu_uuid")):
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
                or not all(is_int(x) for x in key[2:]) or key not in expected):
            reasons.append(f"{label}: condition outside selected matrix")
            continue
        seen.append(key)
        cond = sides.get(key[-1], {}).get(key[:-1])
        before = len(reasons)
        if cond is None or not cond["valid"] or cond.get("source") != "main":
            reasons.append(f"{label}: no valid main output for {key}")
            continue
        if not is_int(check.get("episodes")) or check["episodes"] != EPISODES or len(cond["records"]) != EPISODES:
            reasons.append(f"{label}: exactly {EPISODES} episodes required")
        for field in ("checkpoint_sha256", "bank_sha256"):
            if not nonempty_str(check.get(field)) or check[field] != cond["meta"]["run_config"].get(field):
                reasons.append(f"{label}: {field} differs from loaded run_config")
        for field, path in (("jsonl_sha256", cond["path"]), ("meta_sha256", cond["path"] + ".meta.json")):
            digest = check.get(field)
            try:
                actual = sha256_file(path)
            except OSError as exc:
                reasons.append(f"{label}: cannot hash {path}: {exc}")
                continue
            if not isinstance(digest, str) or actual != digest.lower():
                reasons.append(f"{label}: {field} mismatch for {path}")
        runtime = cond["meta"]["runtime"]
        if any(runtime.get(k) != profile_rt.get(k) for k in RUNTIME_VERSION_KEYS):
            reasons.append(f"{label}: runtime differs from same_environment profile")
        if len(reasons) == before:
            checks.append({**dict(zip(fields, key)), "episodes": EPISODES, "path": cond["path"], "verified": True})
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
    if not is_int(threads) or threads < 1:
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
    doc = read_json(path, reasons)
    if doc is None:
        return info
    if not isinstance(doc, dict) or not is_int(doc.get("schema_version")) or doc["schema_version"] != 1:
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
        value, malformed = cpu_affinity(found[label])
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
        receipt = read_json(receipt_path, reasons)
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
