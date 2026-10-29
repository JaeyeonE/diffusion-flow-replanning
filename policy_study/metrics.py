"""Per-training-seed summaries and paired bootstrap comparison."""
import json
from collections import defaultdict

import numpy as np

from .rollout import summarize


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


CONDITION_KEYS = ("method", "sampler", "steps", "action_horizon", "train_seed",
                  "checkpoint_sha256", "bank_sha256", "horizon", "split")


def group_summary(records, keys=CONDITION_KEYS):
    """One row per configuration and training seed. Latency only from timing-comparable runs."""
    groups = defaultdict(list)
    for r in records:
        groups[tuple(r.get(k) for k in keys)].append(r)
    rows = []
    for gkey, recs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        if len({_pair_key(r) for r in recs}) != len(recs):
            raise ValueError("duplicate episodes in one summary condition; select one evaluation per scene")
        row = dict(zip(keys, gkey), **summarize(recs))
        lat = [x for r in recs if r["status"] == "ok" and r.get("timing") == "comparable"
               for x in r["latency_s_per_call"]]
        nfe = [x for r in recs if r["status"] == "ok" for x in r["nfe_per_call"]]
        row["latency_s_median"] = float(np.median(lat)) if lat else None
        row["latency_s_p95"] = float(np.percentile(lat, 95)) if lat else None
        row["nfe_per_call_mean"] = float(np.mean(nfe)) if nfe else None
        rows.append(row)
    return rows


def _pair_key(r):
    return (r["initial_state_id"], r["train_seed"], r["episode_seed"])


def paired_success_difference(records_a, records_b, n_boot=10000, seed=0, alpha=0.05):
    """Bootstrap CI of success(A) - success(B) over identical (state id, train seed, episode seed).

    Conditional on one trained checkpoint per side. This interval describes
    scene sampling, not variation across training runs or proof of equivalence.
    """
    if not isinstance(n_boot, (int, np.integer)) or isinstance(n_boot, bool) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    conditions = []
    for name, recs in (("A", records_a), ("B", records_b)):
        if not recs:
            raise ValueError(f"{name} has no episodes to compare")
        bad = [r["initial_state_id"] for r in recs
               if r["status"] != "ok" or r.get("artifact_errors")
               or r.get("comparison_complete") is False]
        if bad:
            raise ValueError(f"{name} has {len(bad)} non-ok episodes (e.g. {bad[0]}); no inference")
        if len({_pair_key(r) for r in recs}) != len(recs):
            raise ValueError(f"{name} has duplicate (id, train_seed, episode_seed) keys")
        condition = {}
        for field in CONDITION_KEYS:
            values = {r.get(field) for r in recs}
            if None in values or len(values) != 1:
                raise ValueError(f"{name} must contain one complete condition; {field} is missing or mixed")
            condition[field] = values.pop()
        conditions.append(condition)
    for field in ("bank_sha256", "horizon", "split"):
        if conditions[0][field] != conditions[1][field]:
            raise ValueError(f"paired comparison requires matching {field}")
    a = {_pair_key(r): float(r["success"]) for r in records_a}
    b = {_pair_key(r): float(r["success"]) for r in records_b}
    if set(a) != set(b):
        raise ValueError(f"unpaired episodes: {len(set(a) ^ set(b))} keys differ")
    keys = sorted(a)
    diff = np.array([a[k] - b[k] for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"n_pairs": len(keys), "diff": float(diff.mean()), "ci_low": float(lo),
            "ci_high": float(hi), "alpha": alpha, "n_boot": n_boot,
            "train_seeds": sorted({k[1] for k in keys}),
            "scope": "scene uncertainty conditional on one training seed",
            "degenerate_bootstrap": bool(np.all(diff == diff[0])),
            "equivalence_established": False}
