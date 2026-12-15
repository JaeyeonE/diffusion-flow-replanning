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
                  reference only) -> main transport H=2 18/900, on GPU0; needs
                  --transport-gpu-uuid GPU-... (full physical UUID of GPU0, not the baseline GPU)
  gpu1_other      validation 4 tasks 24/72 -> calibration can 6/18 -> main 4 tasks H=2 72/3600,
                  on the baseline GPU (--transport-gpu-uuid is rejected here and for single_gpu)

No GPU, torch or simulator is used. Only the standard library is imported.

    python scripts/prepare_replanning.py --baseline-dir BASE [--baseline-dir BASE2] \\
        --checkpoint-inventory .../checkpoint_inventory.json \\
        --source-manifest .../source_manifest.json \\
        --validation-bank-dir DIR  (reads DIR/<task>/validation.json) \\
        --baseline-host HOST --baseline-gpu-name "GPU NAME" [--source-root REPO] \\
        [--worker single_gpu|gpu0_transport|gpu1_other] [--transport-gpu-uuid GPU-...] \\
        [--write-plan EXPERIMENTS/1105_replanning-budget]
"""
import argparse
from pathlib import Path
import sys

from ..baseline import REPO_ROOT, check_baseline, derived_bank, load_bank
from ..common import BlockedError, now, overlaps, sha256_file, write_plan
from ..design import (EPISODES, FIXED_ENV, H_BASE, H_NEW, KS, SAMPLERS, TASKS, TRAIN_SEEDS, WARMUP_CALLS,
                      condition_name)
from .stages import (EXPERIMENT_ID, STAGE_SPECS, WORKER_COUNTS, WORKERS, check_worker_split, stage_matrix,
                     worker_hardware, worker_stages)


def build_plan(baseline, baseline_hardware, worker="single_gpu", *, transport_gpu_uuid=None):
    """Returns (plan dict, {relative bank path: bytes}) without touching the filesystem.
    Only new derived banks are produced; source banks are never modified.
    transport_gpu_uuid is required for gpu0_transport and rejected for the other workers."""
    if worker not in WORKERS:
        raise BlockedError(f"unknown worker {worker!r}")
    execution_hardware = worker_hardware(baseline_hardware, worker, transport_gpu_uuid)
    check_worker_split()
    stages, counts = worker_stages(worker), WORKER_COUNTS[worker]
    chosen, tasks = baseline["chosen"], baseline["tasks"]
    files, conditions, derived, cache = {}, [], {}, {}
    for stage, src in (("validation", "validation_bank"), ("calibration", "bank")):
        _, _, _, n = STAGE_SPECS[stage]
        for task in WORKERS[worker].get(stage, ()):
            data, sha, ids = derived_bank(tasks[task][src], tasks[task][src + "_sha256"], stage, n, EXPERIMENT_ID)
            rel = f"{stage}/banks/{task}.json"
            files[rel] = data
            derived[(stage, task)] = (rel, sha, ids)

    for stage in stages:
        for task, method, seed, k, h, n in stage_matrix(stage, worker):
            if stage in ("main", "timing_replay"):  # the unchanged 50-scene baseline test bank
                bank, bank_sha = tasks[task]["bank"], tasks[task]["bank_sha256"]
                _, got, ids = load_bank(bank, cache)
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
        "created_at": now(),
        "design": {"tasks": list(TASKS), "methods": SAMPLERS, "train_seeds": list(TRAIN_SEEDS),
                   "ks": list(KS), "action_horizon_new": H_NEW, "action_horizon_reused": H_BASE,
                   "episodes_per_condition": EPISODES, "retraining": False,
                   "stage_counts": {s: {"conditions": c, "episodes": e} for s, (c, e) in counts.items()},
                   "reused_baseline_conditions": 90, "reused_baseline_episodes": 4500},
        "fixed": {"env": FIXED_ENV, "warmup_calls": WARMUP_CALLS, "video": False},
        "stages": {s: descriptions[s] for s in stages},
        "baseline_hardware": baseline_hardware,
        "execution_hardware": execution_hardware,
        "source_root": baseline["source_root"],
        "protected": baseline["protected"],
        "inputs": baseline["inputs"],
        "source_check": {"baseline_git_commits": baseline["baseline_git_commits"]},
        "code_sha256": baseline["code_sha256"],
        "tasks": {t: {k: v for k, v in info.items() if k != "env_metadata"} for t, info in tasks.items()},
        "conditions": conditions,
    }
    if worker == "gpu0_transport":  # the explicit choice; load_plan checks it against execution_hardware
        plan["transport_gpu_uuid"] = transport_gpu_uuid
    return plan, files


def check_experiment_dir(exp_dir, protected):
    exp_dir = Path(exp_dir).resolve()
    if exp_dir.name != EXPERIMENT_ID:
        raise BlockedError(f"experiment directory must be named {EXPERIMENT_ID}, got {exp_dir.name}")
    for p in protected:
        if overlaps(exp_dir, p):
            raise BlockedError(f"experiment directory {exp_dir} overlaps protected path {p}")
    return exp_dir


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
    p.add_argument("--transport-gpu-uuid", metavar="GPU-UUID",
                   help="full physical NVIDIA UUID of GPU0 on the baseline host; required for "
                        "--worker gpu0_transport and rejected for the other workers")
    a = p.parse_args(argv)
    try:
        baseline = check_baseline(a.baseline_dir, a.checkpoint_inventory, a.source_manifest,
                                  a.validation_bank_dir, a.source_root)
        plan, files = build_plan(baseline, {"host": a.baseline_host, "gpu_name": a.baseline_gpu_name,
                                            "gpu_uuid": baseline["gpu_uuid"]}, a.worker,
                                 transport_gpu_uuid=a.transport_gpu_uuid)
        print_plan(plan, baseline)
        if a.write_plan:
            exp_dir = check_experiment_dir(a.write_plan, plan["protected"])
            write_plan(exp_dir, plan, files)
            print(f"wrote {exp_dir / 'plan.json'}")
    except BlockedError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1
    return 0
