"""Per-worker paired reports and the overall success-rate aggregate of 1106_replanning-hawk.

    <out>/<worker>/same_environment_receipt.json  reference + main checks of that worker's tasks
    <out>/<worker>/timing-evidence.json           both H on that worker's GPU / runtime / CPU set
    <out>/<worker>/report/                        H8/H2 success and timing for that task subset
    <out>/overall/                                success-rate aggregate of the verified worker reports

The overall report is written only after the worker plans pass the coverage check (exactly the
5 tasks, no overlap, fixed K/seeds/episodes, shared inputs, distinct GPUs of the configured family
and memory range). Its latency is never official: the two workers measured on different physical
GPUs, so latency deltas stay per worker.
"""
from pathlib import Path

from ..common import BlockedError, overlaps, read_json, sha256_file
from ..evaluation import log_paths
from ..paired import report as engine
from ..paired.plan import load_plan
from ..paired.spec import STAGES, PairedDesign
from .config import designs_for, input_roots, load_config
from .profile import check_profile_gpu
from .slurm import check_scheduler_evidence
from .stages import DEFAULT_GPU, EXCLUSIVE_BASIS, EXPERIMENT_ID, WORKER_ORDER, check_coverage, worker_designs

SHARED_PLAN_KEYS = ("source_root", "protected", "inputs", "code_sha256", "fixed", "path_maps")
MIXED_GPU_REASON = ("workers ran on different physical GPUs; latency comparisons are official only inside "
                    "each worker report, never in the overall aggregate")


def worker_limitations(worker, plan):
    p = plan["profile"]
    return [f"This report covers only {plan['worker_tasks']} evaluated by {worker} on one {plan['gpu_family']} "
            f"({p['gpu_uuid']}, host {p['host']}, CPUs {p['cpu_affinity']}); other tasks are in the other "
            "worker report.",
            "GPU exclusivity is the Slurm gres binding of one GPU to the job step; the node, CPU memory bandwidth "
            "and file system may be shared with other jobs, which can affect wall-clock timing."]


def check_allocations(plan, root):
    """Every launch allocation of a completed condition agrees with its own scheduler evidence."""
    for c in plan["conditions"]:
        receipt = log_paths(c, root)[1]
        if receipt.is_file():
            allocation = read_json(receipt).get("allocation")
            try:
                check_scheduler_evidence(allocation)
            except (AttributeError, TypeError):
                raise BlockedError(f"{c['name']}: launch allocation missing") from None


def check_campaign(campaign, gpu=DEFAULT_GPU):
    """Load every worker plan and check coverage and shared identity. Returns ({worker: (plan, root, sha)}, totals)."""
    campaign = Path(campaign).resolve()
    designs = worker_designs(gpu["family"])
    plans = {w: load_plan(campaign / w / "plan.json", designs[w]) for w in WORKER_ORDER}
    for plan, _, _ in plans.values():
        check_profile_gpu(plan["profile"], gpu)
    totals = check_coverage({w: tuple(plans[w][0]["worker_tasks"]) for w in WORKER_ORDER})
    full = PairedDesign(EXPERIMENT_ID, gpu["family"])
    for stage in STAGES:
        rows = sorted((c["task"], c["method"], c["train_seed"], c["steps"], c["action_horizon"], c["episodes"])
                      for plan, _, _ in plans.values() for c in plan["conditions"] if c["stage"] == stage)
        if rows != sorted(full.matrix(stage)):
            raise BlockedError(f"{stage}: worker plans do not cover the full matrix exactly once")
    first = plans[WORKER_ORDER[0]][0]
    for w in WORKER_ORDER[1:]:
        differ = [k for k in SHARED_PLAN_KEYS if plans[w][0].get(k) != first.get(k)]
        if differ:
            raise BlockedError(f"{w} plan used different inputs from {WORKER_ORDER[0]}: {differ}")
    profiles = {w: plans[w][0]["profile"] for w in WORKER_ORDER}
    if len({p["gpu_uuid"] for p in profiles.values()}) != len(profiles):
        raise BlockedError("workers must run on different GPUs")
    for i, a in enumerate(WORKER_ORDER):
        for b in WORKER_ORDER[i + 1:]:
            pa, pb = profiles[a], profiles[b]
            if pa["host"] == pb["host"] and set(pa["cpu_affinity"]) & set(pb["cpu_affinity"]):
                raise BlockedError(f"{a} and {b} share CPUs on {pa['host']}")
    return plans, totals


def analyze_worker(campaign, worker, output, n_boot=10000, gpu=DEFAULT_GPU):
    """Full re-audit and the paired H8/H2 report of one worker (its task subset only)."""
    design = worker_designs(gpu["family"])[worker]
    path = Path(campaign).resolve() / worker / "plan.json"
    plan, root, _ = load_plan(path, design)
    check_profile_gpu(plan["profile"], gpu)
    check_allocations(plan, root)
    return engine.analyze_plan(path, output, design, n_boot=n_boot,
                               evidence_extra={"worker": worker, "exclusive_basis": EXCLUSIVE_BASIS},
                               limitations=worker_limitations(worker, plan))


def _latency_free(row):
    from ..analysis.stats import LATENCY_METRICS
    row = dict(row, official_latency_comparison=False)
    for metric in LATENCY_METRICS:
        for suffix in ("_diff", "_diff_mean", "_diff_sd_ddof1"):
            if metric + suffix in row:
                row[metric + suffix] = None
    return row


def combine(reports, plans, totals, output):
    """Overall success-rate aggregate of verified worker reports (rows tagged by worker and GPU)."""
    output = Path(output)
    workers, per_seed, aggregate, paired, warnings = {}, [], [], [], []
    for w in WORKER_ORDER:
        report, (plan, _, sha) = reports[w], plans[w]
        if report["inputs"]["tasks"] != plan["worker_tasks"]:
            raise BlockedError(f"{w} report tasks {report['inputs']['tasks']} != plan {plan['worker_tasks']}")
        p = plan["profile"]
        tag = {"worker": w, "gpu_uuid": p["gpu_uuid"]}
        per_seed += [{**tag, **row} for row in report["per_seed"]]
        aggregate += [{**tag, **row} for row in report["aggregate"]]
        paired += [{**tag, **_latency_free(row)} for row in report["paired"]]
        warnings += [f"{w}: {x}" for x in report["warnings"]]
        summary = output / w / "report" / "summary.json"
        workers[w] = {"tasks": plan["worker_tasks"], "plan_sha256": sha, "gpu_uuid": p["gpu_uuid"],
                      "gpu_name": p["gpu_name"], "host": p["host"], "cpu_affinity": p["cpu_affinity"],
                      "runtime": p["runtime"], "status": report["status"],
                      "official_success_rate_comparison": report["official_success_rate_comparison"],
                      "worker_official_latency_comparison": report["official_latency_comparison"],
                      "report": {"path": str(summary), "sha256": sha256_file(summary)},
                      "timing_evidence": str(output / w / "timing-evidence.json")}
    statuses = [reports[w]["status"] for w in WORKER_ORDER]
    status = ("complete" if all(s == "complete" for s in statuses) else
              "invalid" if "invalid" in statuses else "incomplete")
    official = status == "complete" and all(reports[w]["official_success_rate_comparison"] for w in WORKER_ORDER)
    return {
        "analysis": "replanning H2 vs H8, Hawk campaign: success-rate aggregate of verified per-worker reports",
        "experiment_id": EXPERIMENT_ID, "status": status,
        "official_comparison": official, "official_success_rate_comparison": official,
        "official_latency_comparison": False, "latency_gate": None,
        "latency_scope": "per worker only (one physical GPU each); no combined latency comparison",
        "latency_comparison_reasons": [MIXED_GPU_REASON],
        "coverage": {"workers": {w: plans[w][0]["worker_tasks"] for w in WORKER_ORDER},
                     "exact_partition_of_tasks": True, "totals": totals},
        "workers": workers, "per_seed": per_seed, "aggregate": aggregate, "paired": paired,
        "warnings": warnings + ["Latency columns are descriptive and tagged by worker/GPU; latency differences "
                                "are removed here and stay in each worker report."],
        "limitations": ["Rows are concatenated from the two worker reports; each task was evaluated on one "
                        "worker GPU for both H values, and tasks never mix GPUs.",
                        MIXED_GPU_REASON + "."],
    }


def analyze(config_path, output, worker=None, n_boot=10000):
    """Worker report(s) into <output>/<worker>; with worker=None also <output>/overall after coverage."""
    from ..analysis.report import write_outputs
    cfg = load_config(config_path)
    campaign = Path(cfg["experiment_dir"]).resolve()
    output = Path(output).resolve()
    for root in (*(campaign / w for w in WORKER_ORDER), *input_roots(cfg)):
        if overlaps(output, root):
            raise BlockedError(f"analysis directory overlaps {root}")
    gpu = cfg["gpu"]
    if worker is not None:
        if worker not in designs_for(cfg):
            raise BlockedError(f"unknown worker {worker!r}")
        return {worker: analyze_worker(campaign, worker, output / worker, n_boot, gpu)}, None
    plans, totals = check_campaign(campaign, gpu)
    if output.exists():
        raise BlockedError("use a new analysis directory")
    reports = {w: analyze_worker(campaign, w, output / w, n_boot, gpu) for w in WORKER_ORDER}
    overall = combine(reports, plans, totals, output)
    write_outputs(overall, output / "overall")
    return reports, overall
