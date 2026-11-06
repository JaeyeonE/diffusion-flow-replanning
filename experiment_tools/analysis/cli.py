"""Command line of the offline H2 vs H8 replanning analysis (scripts/analyze_replanning.py)."""
import argparse

from ..design import TASKS as TASK_NAMES
from .collect import normalize_new_roots, normalize_tasks
from .report import ANALYSIS_PURPOSES, BASELINE_ROLES, analyze, write_outputs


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
