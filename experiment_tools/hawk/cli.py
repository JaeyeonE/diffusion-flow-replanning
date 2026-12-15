"""Two independent single-GPU workers of 1106_replanning-hawk in one Slurm job.

    prepare  CPU-only preflight before sbatch (writes nothing)
    worker   one srun task of configs/replanning-slurm.sbatch (SLURM_PROCID selects the worker)
    status   CPU-only progress of existing worker plans, every completed condition re-verified
    analyze  per-worker reports, then the overall success-rate aggregate after coverage checks
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from ..common import BlockedError
from ..paired.launch import check_inputs, stage_status
from ..paired.plan import load_plan
from ..paired.spec import STAGES
from .config import check_paths, designs_for, load_config, preflight
from .profile import check_profile_gpu
from .report import analyze
from .stages import WORKER_ORDER
from .worker import run_worker


def status(cfg):
    campaign = Path(cfg["experiment_dir"]).resolve()
    designs = designs_for(cfg)
    out = {}
    for worker in WORKER_ORDER:
        path = campaign / worker / "plan.json"
        if not path.exists():
            out[worker] = "no plan yet"
            continue
        plan, root, sha = load_plan(path, designs[worker])
        check_profile_gpu(plan["profile"], cfg["gpu"])
        check_inputs(plan, root)
        out[worker] = {s: "%d/%d" % stage_status(plan, root, sha, s, designs[worker]) for s in STAGES}
        out[worker]["lock"] = (campaign / f"{worker}.lock").exists()
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "worker", "status"):
        sub.add_parser(name).add_argument("--config", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True, help="new analysis directory, e.g. <experiment_dir>/analysis")
    p.add_argument("--worker", choices=WORKER_ORDER, help="only this worker's report (no overall aggregate)")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.command == "prepare":
            print(json.dumps(preflight(cfg), indent=2))
        elif args.command == "worker":
            run_worker(args.config)
        elif args.command == "status":
            check_paths(cfg)
            print(json.dumps(status(cfg), indent=2))
        else:
            reports, overall = analyze(args.config, args.out, worker=args.worker)
            out = Path(args.out).resolve()
            for worker, report in reports.items():
                print(json.dumps({"worker": worker, "report": str(out / worker / "report"),
                                  **{k: report[k] for k in ("status", "official_success_rate_comparison",
                                                            "official_latency_comparison")}}))
            if overall is not None:
                print(json.dumps({"overall": str(out / "overall"), "status": overall["status"],
                                  "official_success_rate_comparison": overall["official_success_rate_comparison"],
                                  "official_latency_comparison": False}))
                return 0 if overall["official_success_rate_comparison"] else 2
            return 0 if all(r["status"] == "complete" for r in reports.values()) else 2
        return 0
    except (BlockedError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
