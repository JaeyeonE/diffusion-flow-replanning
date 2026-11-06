"""Re-audit a finished H200 run and write same-environment timing evidence, then the offline report.

    <out>/same_environment_receipt.json   reference + main checks against the shared profile
    <out>/timing-evidence.json            schema_version 1, both sides on the profile GPU/runtime
    <out>/report/                         experiment_tools.analysis outputs (current_environment)
"""
from pathlib import Path

from ..common import BlockedError, dump_json, now, overlaps, read_json, sha256_file
from ..evaluation import LOCK_NAME, log_paths
from .launch import audit, check_inputs, check_receipt
from .plan import load_plan
from .stages import EXPERIMENT_ID, STAGES


def analyze_plan(path, output, n_boot=10000):
    """Re-audit launch records and write evidence before offline statistical analysis."""
    from ..analysis.report import analyze, write_outputs   # NumPy only for the analysis step
    plan, root, sha = load_plan(path)
    check_inputs(plan, root)
    if (root / LOCK_NAME).exists():
        raise BlockedError("evaluation is still locked")
    checks = []
    evidence_files = {"baseline": [], "new": []}
    for stage in STAGES:
        stage_checks = audit(plan, root, sha, stage)
        check_receipt(read_json(root / f"{stage}_receipt.json"), stage, sha, plan["profile"], stage_checks)
        if stage != "validation":
            checks += stage_checks
    output = Path(output).resolve()
    if any(overlaps(output, p) for p in plan["protected"]) or output == root:
        raise BlockedError("analysis directory overlaps protected inputs or experiment root")
    if output.exists():
        raise BlockedError("use a new analysis directory")
    for c in plan["conditions"]:
        if c["stage"] in ("reference", "main"):
            exit_path = log_paths(c, root)[1]
            label = "baseline" if c["stage"] == "reference" else "new"
            evidence_files[label].append({"path": str(exit_path), "sha256": sha256_file(exit_path)})
    receipt = output / "same_environment_receipt.json"
    dump_json(receipt, {"experiment_id": EXPERIMENT_ID, "stage": "same_environment", "pass": True, "error": None,
                        "created_at": now(), "plan_sha256": sha, "profile": plan["profile"], "checks": checks})
    evidence = {"schema_version": 1, "calibration": {"receipt": {
        "path": str(receipt), "sha256": sha256_file(receipt)}}}
    for label in ("baseline", "new"):
        evidence[label] = {k: plan["profile"][k] for k in ("gpu_uuid", "runtime", "cpu_affinity")}
        evidence[label].update(dtype="float32", cpu_threads=4, exclusive=True, evidence=evidence_files[label])
    evidence_path = output / "timing-evidence.json"
    dump_json(evidence_path, evidence)
    report = analyze(root, root / "reference", timing_evidence=evidence_path,
                     baseline_role="current_environment", n_boot=n_boot)
    write_outputs(report, output / "report")
    return report
