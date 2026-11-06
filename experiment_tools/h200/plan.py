"""Plan of 1106_replanning-h200, built from the verified baseline and the shared design.

The baseline (``experiment_tools.baseline.check_baseline``) supplies checkpoints, banks, protected
inputs and source hashes; the H200 stages supply the matrix. Validation banks are new derived
files (first 3 validation scenes); reference and main use the unchanged 50-scene test banks.
"""
from pathlib import Path

from ..baseline import derived_bank, load_bank
from ..common import BlockedError, now, read_json, sha256_file
from ..design import FIXED_ENV, H_BASE, SAMPLERS, TASKS, VALIDATION_EPISODES, WARMUP_CALLS, condition_name
from .stages import EXPERIMENT_ID, STAGES, matrix, output_prefix

# Model/simulator packages that must equal the original evaluator runtime. Platform, Python and
# torch/CUDA may change; they are frozen by the H200 profile for both H values.
ORIGINAL_PACKAGES = ("numpy", "robomimic", "robosuite", "mujoco", "diffusers", "h5py")


class PathMap:
    """Explicit directory-prefix relocation; original sidecars remain unchanged."""
    def __init__(self, specs=()):
        self.pairs = []
        for spec in specs:
            a, sep, b = spec.partition("=")
            if not sep or not Path(a).is_absolute() or not Path(b).is_absolute():
                raise BlockedError("--map requires absolute OLD=NEW prefixes")
            self.pairs.append((Path(a), Path(b)))
        if len({a for a, _ in self.pairs}) != len(self.pairs):
            raise BlockedError("duplicate source prefix in --map")
        self.pairs.sort(key=lambda pair: len(pair[0].parts), reverse=True)

    def __call__(self, value):
        path = Path(value)
        for src, dst in self.pairs:
            if path.is_relative_to(src):
                return str(dst / path.relative_to(src))
        return str(path)


def build_plan(baseline, profile, mapper):
    """Returns (plan dict, {relative bank path: bytes}) without touching the filesystem."""
    chosen, tasks = baseline["chosen"], baseline["tasks"]
    files, validation_banks, cache = {}, {}, {}
    for task in TASKS:
        info = tasks[task]
        data, sha, ids = derived_bank(info["validation_bank"], info["validation_bank_sha256"], "validation",
                                      VALIDATION_EPISODES, EXPERIMENT_ID)
        rel = f"validation/banks/{task}.json"
        files[rel] = data
        validation_banks[task] = (rel, sha, ids)

    conditions = []
    for stage in STAGES:
        for task, method, seed, k, h, n in matrix(stage):
            if stage == "validation":
                bank, bank_sha, ids = validation_banks[task]
            else:  # the unchanged 50-scene baseline test bank
                bank, bank_sha = tasks[task]["bank"], tasks[task]["bank_sha256"]
                _, got, ids = load_bank(bank, cache)
                if got != bank_sha:
                    raise BlockedError(f"{bank}: sha256 changed")
            meta_path, jsonl, meta = chosen[(task, method, seed, k, H_BASE)]
            rc = meta["run_config"]
            name = condition_name(task, method, seed, k, h)
            conditions.append({
                "stage": stage, "name": name, "task": task, "method": method,
                "sampler": rc["sampler"], "plugin": rc.get("plugin"), "train_seed": seed, "steps": k,
                "action_horizon": h, "episodes": n, "checkpoint": mapper(rc["checkpoint"]),
                "checkpoint_sha256": rc["checkpoint_sha256"], "bank": bank, "bank_sha256": bank_sha,
                "bank_ids": ids, "horizon": rc["horizon"], "base_seed": rc["base_seed"],
                "device": rc["device"], "warmup_calls": WARMUP_CALLS,
                "out": f"{output_prefix(stage)}/outputs/{name}.jsonl",
                "artifact_dir": f"validation/artifacts/{name}" if stage == "validation" else None,
                "baseline": {"meta": str(meta_path), "meta_sha256": sha256_file(meta_path),
                             "jsonl": str(jsonl), "jsonl_sha256": sha256_file(jsonl)}})
    for _, _, meta in chosen.values():
        for key in ORIGINAL_PACKAGES:
            if profile["runtime"].get(key) != meta["runtime"].get(key):
                raise BlockedError(f"target {key} differs from the original evaluator runtime")
    plan = {"source_root": baseline["source_root"], "protected": baseline["protected"],
            "inputs": baseline["inputs"], "code_sha256": baseline["code_sha256"],
            "tasks": {t: {k: v for k, v in info.items() if k != "env_metadata"} for t, info in tasks.items()},
            "fixed": {"env": FIXED_ENV, "warmup_calls": WARMUP_CALLS, "video": False},
            "experiment_id": EXPERIMENT_ID, "created_at": now(), "profile": profile, "conditions": conditions,
            "path_maps": [[str(a), str(b)] for a, b in mapper.pairs],
            "design": {s: {"conditions": len(matrix(s)), "episodes": sum(c[-1] for c in matrix(s))}
                       for s in STAGES}}
    check_matrix(plan)
    return plan, files


def check_matrix(plan):
    if plan.get("experiment_id") != EXPERIMENT_ID or plan.get("fixed") != {
            "env": FIXED_ENV, "warmup_calls": WARMUP_CALLS, "video": False}:
        raise BlockedError("experiment identity or fixed settings changed")
    for stage in STAGES:
        conds = [c for c in plan["conditions"] if c["stage"] == stage]
        if [(c["task"], c["method"], c["train_seed"], c["steps"], c["action_horizon"], c["episodes"])
                for c in conds] != matrix(stage):
            raise BlockedError(f"{stage} matrix changed")
        for c in conds:
            name = condition_name(c["task"], c["method"], c["train_seed"], c["steps"], c["action_horizon"])
            if (c["name"] != name or c["out"] != f"{output_prefix(stage)}/outputs/{name}.jsonl"
                    or c["artifact_dir"] != (f"validation/artifacts/{name}" if stage == "validation" else None)
                    or c["sampler"] != SAMPLERS[c["method"]] or c["warmup_calls"] != WARMUP_CALLS
                    or len(c["bank_ids"]) != c["episodes"] or len(set(c["bank_ids"])) != c["episodes"]):
                raise BlockedError(f"invalid condition layout: {name}")
    if len(plan["conditions"]) != sum(len(matrix(s)) for s in STAGES):
        raise BlockedError("unexpected stages")


def load_plan(path):
    path = Path(path).resolve()
    plan = read_json(path)
    check_matrix(plan)
    if path.parent.name != EXPERIMENT_ID:
        raise BlockedError(f"experiment directory must be named {EXPERIMENT_ID}")
    return plan, path.parent, sha256_file(path)
