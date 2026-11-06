"""Plan of a paired H8/H2 design, built from the verified baseline and the shared design.

The baseline (``experiment_tools.baseline.check_baseline``) supplies checkpoints, banks, protected
inputs and source hashes for all 5 tasks; the design selects its task subset explicitly.
Validation banks are new derived files (first 3 validation scenes); reference and main use the
unchanged 50-scene test banks.
"""
from pathlib import Path

from ..baseline import derived_bank, load_bank
from ..common import BlockedError, now, read_json, sha256_file
from ..design import FIXED_ENV, H_BASE, SAMPLERS, VALIDATION_EPISODES, WARMUP_CALLS, condition_name
from .spec import STAGES, output_prefix

# Model/simulator packages that must equal the original evaluator runtime. Platform, Python and
# torch/CUDA may change; they are frozen by the profile for both H values.
ORIGINAL_PACKAGES = ("numpy", "robomimic", "robosuite", "mujoco", "diffusers", "h5py")
WORKER_KEYS = ("worker", "worker_tasks", "gpu_family")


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


def check_runtime(profile, chosen, design):
    """Profile packages equal the original evaluator runtime (and the design pins, if any)."""
    for (task, *_), (_, _, meta) in chosen.items():
        if task not in design.tasks:
            continue
        for key in ORIGINAL_PACKAGES:
            if profile["runtime"].get(key) != meta["runtime"].get(key):
                raise BlockedError(f"target {key} differs from the original evaluator runtime")
    for key, version in design.pinned_packages:
        if profile["runtime"].get(key) != version:
            raise BlockedError(f"target {key} {profile['runtime'].get(key)!r} != pinned {version}")
    if design.python_versions:
        python = str(profile["runtime"].get("python") or "")
        if not any(python == v or python.startswith(v + ".") for v in design.python_versions):
            raise BlockedError(f"Python {python!r} is not one of {list(design.python_versions)}")


def build_plan(baseline, profile, mapper, design):
    """Returns (plan dict, {relative bank path: bytes}) without touching the filesystem."""
    chosen, tasks = baseline["chosen"], baseline["tasks"]
    missing = [t for t in design.tasks if t not in tasks]
    if missing:
        raise BlockedError(f"verified baseline lacks tasks {missing}")
    files, validation_banks, cache = {}, {}, {}
    for task in design.tasks:
        info = tasks[task]
        data, sha, ids = derived_bank(info["validation_bank"], info["validation_bank_sha256"], "validation",
                                      VALIDATION_EPISODES, design.experiment_id)
        rel = f"validation/banks/{task}.json"
        files[rel] = data
        validation_banks[task] = (rel, sha, ids)

    conditions = []
    for stage in STAGES:
        for task, method, seed, k, h, n in design.matrix(stage):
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
    check_runtime(profile, chosen, design)
    plan = {"source_root": baseline["source_root"], "protected": baseline["protected"],
            "inputs": baseline["inputs"], "code_sha256": baseline["code_sha256"],
            "tasks": {t: {k: v for k, v in info.items() if k != "env_metadata"} for t, info in tasks.items()
                      if t in design.tasks},
            "fixed": {"env": FIXED_ENV, "warmup_calls": WARMUP_CALLS, "video": False},
            "experiment_id": design.experiment_id, "created_at": now(), "profile": profile,
            "conditions": conditions, "path_maps": [[str(a), str(b)] for a, b in mapper.pairs],
            "design": design.counts()}
    if design.worker is not None:
        plan.update(worker=design.worker, worker_tasks=list(design.tasks), gpu_family=design.gpu_family)
    check_matrix(plan, design)
    return plan, files


def check_matrix(plan, design):
    if plan.get("experiment_id") != design.experiment_id or plan.get("fixed") != {
            "env": FIXED_ENV, "warmup_calls": WARMUP_CALLS, "video": False}:
        raise BlockedError("experiment identity or fixed settings changed")
    expected = ({k: None for k in WORKER_KEYS} if design.worker is None else
                {"worker": design.worker, "worker_tasks": list(design.tasks), "gpu_family": design.gpu_family})
    if {k: plan.get(k) for k in WORKER_KEYS} != expected:
        raise BlockedError("worker identity or task subset of the plan differs from the design")
    if not isinstance(plan.get("tasks"), dict) or sorted(plan["tasks"]) != sorted(design.tasks):
        raise BlockedError("plan tasks differ from the design task subset")
    if plan.get("design") != design.counts():
        raise BlockedError("plan design counts differ from the matrix")
    for stage in STAGES:
        conds = [c for c in plan["conditions"] if c["stage"] == stage]
        if [(c["task"], c["method"], c["train_seed"], c["steps"], c["action_horizon"], c["episodes"])
                for c in conds] != design.matrix(stage):
            raise BlockedError(f"{stage} matrix changed")
        for c in conds:
            name = condition_name(c["task"], c["method"], c["train_seed"], c["steps"], c["action_horizon"])
            if (c["name"] != name or c["out"] != f"{output_prefix(stage)}/outputs/{name}.jsonl"
                    or c["artifact_dir"] != (f"validation/artifacts/{name}" if stage == "validation" else None)
                    or c["sampler"] != SAMPLERS[c["method"]] or c["warmup_calls"] != WARMUP_CALLS
                    or len(c["bank_ids"]) != c["episodes"] or len(set(c["bank_ids"])) != c["episodes"]):
                raise BlockedError(f"invalid condition layout: {name}")
    if len(plan["conditions"]) != sum(len(design.matrix(s)) for s in STAGES):
        raise BlockedError("unexpected stages")


def load_plan(path, design):
    path = Path(path).resolve()
    plan = read_json(path)
    check_matrix(plan, design)
    parts = design.root_parts
    if path.parent.parts[-len(parts):] != parts:
        raise BlockedError(f"experiment directory must be named {'/'.join(parts)}")
    return plan, path.parent, sha256_file(path)
