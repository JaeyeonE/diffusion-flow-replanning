"""Prepare and run paired H8/H2 evaluations on one allocated H200.

The original evaluator is used from a hash-checked source snapshot. This launcher
records the new machine independently of the historical AGA measurements.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from ..baseline import check_baseline
from ..common import BlockedError, dump_json, overlaps, read_json, write_plan
from .launch import check_inputs, execute, state
from .plan import PathMap, build_plan, load_plan
from .profile import capture_profile
from .report import analyze_plan
from .stages import EXPERIMENT_ID, STAGES


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--python", required=True)
    p.add_argument("--source-root", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("prepare")
    for key in ("baseline-dir", "checkpoint-inventory", "source-manifest", "validation-bank-dir",
                "source-root", "profile", "experiment-dir"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--map", action="append", default=[])
    p.add_argument("--write-plan", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("--plan", required=True)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--gpu-allocation")
    p = sub.add_parser("analyze")
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            dump_json(args.out, capture_profile(args.python, args.source_root))
        elif args.command == "prepare":
            mapper = PathMap(args.map)
            baseline = check_baseline([args.baseline_dir], args.checkpoint_inventory, args.source_manifest,
                                      args.validation_bank_dir, args.source_root, mapper)
            plan, files = build_plan(baseline, read_json(args.profile), mapper)
            root = Path(args.experiment_dir).resolve()
            if root.name != EXPERIMENT_ID or any(overlaps(root, p) for p in plan["protected"]):
                raise BlockedError(f"use a separate directory named {EXPERIMENT_ID}")
            print(json.dumps(plan["design"], indent=2))
            if args.write_plan:
                write_plan(root, plan, files)
        elif args.command == "analyze":
            report = analyze_plan(args.plan, args.out)
            print(json.dumps({k: report[k] for k in ("status", "official_success_rate_comparison",
                                                     "official_latency_comparison")}))
            return 0 if report["official_latency_comparison"] else 2
        else:
            plan, root, sha = load_plan(args.plan)
            check_inputs(plan, root)
            conds = [c for c in plan["conditions"] if c["stage"] == args.stage]
            complete = sum(state(c, root, plan["profile"], sha) is not None for c in conds)
            print(f"{args.stage}: {complete}/{len(conds)} complete")
            if args.execute:
                if not args.gpu_allocation:
                    raise BlockedError("--gpu-allocation required")
                execute(args.plan, args.stage, args.gpu_allocation)
        return 0
    except (BlockedError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
