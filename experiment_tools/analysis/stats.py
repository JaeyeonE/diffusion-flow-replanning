"""Descriptive statistics of validated conditions and paired H2 - H8 rows."""
import numpy as np

from policy_study.metrics import paired_success_difference

COST_METRICS = ("policy_calls_mean", "policy_calls_median", "policy_calls_p95",
                "nfe_total_mean", "nfe_total_median", "nfe_total_p95",
                "nfe_per_control_step", "control_steps_mean_all", "total_policy_calls", "total_nfe")
LATENCY_METRICS = ("latency_per_call_mean_s", "latency_per_call_median_s", "latency_per_call_p95_s",
                   "episode_latency_sum_mean_s", "episode_latency_sum_median_s",
                   "episode_latency_sum_p95_s", "latency_per_control_step_s", "total_recorded_latency_s")


def mean_sd(values):
    """Mean and sample SD (ddof=1); None unless every value is present and n >= 2."""
    if len(values) < 2 or any(v is None for v in values):
        return None, None
    a = np.asarray(values, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1))


def condition_stats(records):
    """Descriptive per-seed statistics of one validated condition."""
    calls = np.array([r["n_calls"] for r in records], dtype=np.float64)
    nfe = np.array([r["nfe_total"] for r in records], dtype=np.float64)
    steps = np.array([r["control_steps"] for r in records], dtype=np.float64)
    lat_calls = np.array([x for r in records for x in r["latency_s_per_call"]], dtype=np.float64)
    lat_ep = np.array([sum(r["latency_s_per_call"]) for r in records], dtype=np.float64)
    success_steps = [r["control_steps"] for r in records if r["success"]]
    n, wins = len(records), sum(r["success"] for r in records)
    return {
        "episodes": n, "successes": wins, "success_rate": wins / n,
        "policy_calls_mean": float(calls.mean()), "policy_calls_median": float(np.median(calls)),
        "policy_calls_p95": float(np.percentile(calls, 95)),
        "nfe_total_mean": float(nfe.mean()), "nfe_total_median": float(np.median(nfe)),
        "nfe_total_p95": float(np.percentile(nfe, 95)),
        "total_policy_calls": int(calls.sum()), "total_nfe": int(nfe.sum()),
        "total_recorded_latency_s": float(lat_ep.sum()),
        "nfe_per_control_step": float(nfe.sum() / steps.sum()),
        "policy_calls_per_control_step": float(calls.sum() / steps.sum()),
        "control_steps_mean_all": float(steps.mean()),
        "control_steps_mean_success_only": float(np.mean(success_steps)) if success_steps else None,
        "latency_per_call_mean_s": float(lat_calls.mean()),
        "latency_per_call_median_s": float(np.median(lat_calls)),
        "latency_per_call_p95_s": float(np.percentile(lat_calls, 95)),
        "episode_latency_sum_mean_s": float(lat_ep.mean()),
        "episode_latency_sum_median_s": float(np.median(lat_ep)),
        "episode_latency_sum_p95_s": float(np.percentile(lat_ep, 95)),
        "latency_per_control_step_s": float(lat_ep.sum() / steps.sum()),
    }


def paired_row(comparison, fields, new, base, official_latency, n_boot, bootstrap_seed):
    boot = paired_success_difference(new["records"], base["records"], n_boot=n_boot, seed=bootstrap_seed)
    sa, sb = new["stats"], base["stats"]
    degenerate = boot["degenerate_bootstrap"]
    row = {"comparison": comparison, "level": "train_seed", **fields, "difference": "new - baseline",
           "new_path": new["path"], "baseline_path": base["path"], "n_pairs": boot["n_pairs"],
           "success_rate_new": sa["success_rate"], "success_rate_baseline": sb["success_rate"],
           "success_rate_diff": boot["diff"],
           # a zero-variance bootstrap [d, d] is not evidence of equivalence; report no interval
           "bootstrap_ci_low": None if degenerate else boot["ci_low"],
           "bootstrap_ci_high": None if degenerate else boot["ci_high"],
           "bootstrap_alpha": boot["alpha"], "n_boot": boot["n_boot"], "degenerate_bootstrap": degenerate,
           "bootstrap_scope": boot["scope"], "equivalence_established": False}
    for metric in COST_METRICS:
        row[f"{metric}_new"], row[f"{metric}_baseline"] = sa[metric], sb[metric]
        row[f"{metric}_diff"] = sa[metric] - sb[metric]
    row["success_only_control_steps_new"] = sa["control_steps_mean_success_only"]
    row["success_only_control_steps_baseline"] = sb["control_steps_mean_success_only"]
    row["official_latency_comparison"] = official_latency
    for metric in LATENCY_METRICS:
        row[f"descriptive_{metric}_new"] = sa[metric]
        row[f"descriptive_{metric}_baseline"] = sb[metric]
        row[f"{metric}_diff"] = sa[metric] - sb[metric] if official_latency else None
    return row


def aggregate_paired(rows, fields):
    out = {"comparison": rows[0]["comparison"], "level": "across_train_seeds", **fields,
           "difference": "new - baseline", "n_train_seeds": len(rows),
           "train_seed_aggregation": "mean and sample SD (ddof=1) of per-seed differences",
           "equivalence_established": False}
    official = all(r["official_latency_comparison"] for r in rows)
    out["official_latency_comparison"] = official
    for metric in ("success_rate",) + COST_METRICS + LATENCY_METRICS:
        values = [r[f"{metric}_diff"] for r in rows]
        if metric in LATENCY_METRICS and not official:
            values = [None] * len(rows)
        out[f"{metric}_diff_mean"], out[f"{metric}_diff_sd_ddof1"] = mean_sd(values)
    out["success_rate_diff_per_seed"] = [r["success_rate_diff"] for r in rows]
    return out
