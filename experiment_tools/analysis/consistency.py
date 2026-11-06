"""Metadata invariants between paired conditions and across the full factorial design."""
import itertools

from ..design import H_BASE as BASE_H, H_NEW as NEW_H, KS as STEPS, METHODS, TASKS as TASK_NAMES, TRAIN_SEEDS
from .schema import MISSING, POLICY_PATH_FILES, RUNTIME_VERSION_KEYS

RUN_CONFIG_PAIR_KEYS = ("method", "sampler", "train_seed", "checkpoint_sha256", "plugin",
                        "bank_sha256", "horizon", "base_seed", "device")
H_KEYS = {"action_horizon", "prediction_slice"}       # legitimately differ across H
K_KEYS = {"steps", "sampler_grid", "timestep_edges", "u_edges", "time_inputs"}  # differ across K
PATH_KEYS = {"checkpoint"}                            # compared by sha256 instead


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
            if a["run_config"].get(k, MISSING) != b["run_config"].get(k, MISSING)]
    am_a, am_b = a["adapter_metadata"], b["adapter_metadata"]
    skip = H_KEYS | PATH_KEYS | (set() if compare_steps else K_KEYS)
    out += [f"adapter_metadata.{k}" for k in sorted((set(am_a) | set(am_b)) - skip)
            if am_a.get(k, MISSING) != am_b.get(k, MISSING)]
    if am_a["prediction_slice"][0] != am_b["prediction_slice"][0]:
        out.append("adapter_metadata.prediction_slice start")
    if a["env_metadata"] != b["env_metadata"]:
        out.append("env_metadata")
    ra, rb = a["runtime"], b["runtime"]
    out += [f"runtime.{k}" for k in RUNTIME_VERSION_KEYS if ra.get(k, MISSING) != rb.get(k, MISSING)]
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
