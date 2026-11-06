"""Audit + analysis report and its output files.

New results contribute H=2, baseline results contribute H=8 (K in {1, 4, 16}). Every condition is
audited (counts, seeds, scenes, list schemas, NFE == K, summary completeness, metadata). The full
factorial design is audited too: within a task every condition shares bank/horizon/split/scenes, and
within a task/method/training seed every K and H shares checkpoint and inference metadata. Paired
numbers are produced only when the whole design is complete and consistent. Cross-H latency is
official only with an explicitly supplied, validated timing-evidence file.

Options (defaults reproduce the original single-root, 5-task analysis):

* ``tasks``: a nonempty, unique subset of TASK_NAMES. The expected matrix, audit, design checks,
  aggregation and pairing use only the selected tasks; other tasks' files are ignored.
* ``new_results``: one root (str/Path) or a list of roots. H=2 conditions are merged across roots;
  a condition present in more than one root is invalid (even with identical content), never
  overwritten. Roots must not be identical or nested. With more than one root the report never
  makes an official latency comparison (mixed GPU workers need separate per-GPU timing reports).
* ``analysis_purpose``: ``primary`` (default) or ``timing``. Primary never reads timing_replay
  outputs and labels H=8 as the historical primary success-rate reference. Timing labels success
  rates ``timing_reference_descriptive_only`` and additionally accepts H=8 timing-replay outputs.
  New H=2 results are always main only.
* ``baseline_role=current_environment`` declares a fresh H8 primary baseline. Timing requires
  a ``same_environment`` receipt that verifies all H8 and H2 outputs against one runtime profile.
"""
import csv
import itertools
import json
import os
from pathlib import Path

from ..design import EPISODES, H_BASE as BASE_H, H_NEW as NEW_H, KS as STEPS, METHODS, TRAIN_SEEDS
from .collect import collect, collect_new, normalize_new_roots, normalize_tasks
from .consistency import design_mismatches, latency_comparability, pair_mismatches
from .evidence import EVIDENCE_LIMITATION, validate_timing_evidence
from .schema import is_int
from .stats import COST_METRICS, LATENCY_METRICS, aggregate_paired, mean_sd, paired_row

SECONDARY = (4, 16)  # K4 H2 vs K16 H8: nominal K/H = 2 on both sides
ANALYSIS_PURPOSES = ("primary", "timing")
BASELINE_ROLES = ("historical", "current_environment")
SUCCESS_RATE_ROLES = {"primary": "primary", "timing": "timing_reference_descriptive_only"}
SUCCESS_RATE_NOTES = {
    "primary": "Success rates are the primary H2 vs H8 comparison; H=8 is the historical baseline "
               "(timing_replay outputs are never read in a primary report).",
    "timing": "Success rates in this timing report are descriptive timing-reference values only; they do "
              "not replace or update the primary report's success-rate comparison.",
}
BASELINE_H8_ROLES = {
    "primary": "historical H8 primary success-rate reference",
    "timing": "H8 timing reference (historical results or same-GPU timing replay)",
}
MULTI_ROOT_LATENCY_REASON = ("multiple --new-results roots (mixed GPU workers): separate per-GPU timing reports "
                             "required; latency values are raw descriptive only")

LIMITATIONS = [
    "Episode RNG streams are aligned by policy-call index, not by physics step: the n-th initial-noise "
    "draw happens after ~2n control steps at H=2 but ~8n at H=8, so the same episode seed does not give "
    "the same noise at the same simulator state across H.",
    "The observation history is updated at every control step under both H (rollout pushes every "
    "observation); H changes when the policy consumes the latest consecutive observations and replans "
    "(every 2 vs 8 control steps), not the spacing of history collection. Differences describe the whole "
    "closed-loop policy, not sampler quality in isolation.",
    "Wall-clock latency on a shared GPU is confounded by concurrent load. Cross-H latency is official only "
    "with an explicitly supplied --timing-evidence file whose artifacts exist with matching SHA-256, whose "
    "runtime/dtype match the sidecars, which declares the same GPU UUID and CPU threads and exclusive=true "
    "on both sides, and whose calibration receipt passes the operational calibration gate. Raw "
    "timing_provenance declarations and identical device strings (e.g. cuda:0) are never sufficient; "
    "otherwise timing is descriptive only.",
    EVIDENCE_LIMITATION + " The calibration gate is an operational check, not statistical equivalence.",
    "Policy-call and NFE medians/p95 and per-seed totals (calls, NFE, recorded latency) are descriptive "
    "cost metrics; totals depend on episode lengths, which H and success change.",
    "Baseline H=8 results are reused observationally. This is valid only if implementation, runtime "
    "versions, checkpoint, bank and protocol match; the audit checks recorded metadata and cannot detect "
    "unrecorded differences (drivers, hardware, uncommitted code outside the hashed policy-path files).",
    "Bootstrap intervals resample scenes within one training seed (scene uncertainty conditional on that "
    "checkpoint). Across-training-seed variation is only the sample SD (ddof=1) over 3 seeds, too few for "
    "formal inference. No superiority or equivalence conclusion is drawn.",
    "H changes episode duration on success. Success-only control steps condition on success and are not "
    "a paired cost comparison; all-episode costs include failures that run to the horizon.",
    "K4H2 vs K16H8 have approximately the same nominal NFE per control step (K/H = 2); measured cost is "
    "not equal (per-call overhead, number of calls and episode length differ).",
    "A report merging several --new-results roots (H=2 produced by different GPU workers) is never an "
    "official latency comparison from one evidence file; each GPU worker needs its own timing report.",
    "A timing_replay receipt is a full same-GPU timing-reference replay of the transport H=8 conditions, "
    "not an equivalence test against the historical H=8 run; success rates of a timing report are "
    "descriptive and do not replace the primary report.",
]


def analyze(new_results, baseline_results, expected_episodes=EPISODES, n_boot=10000, bootstrap_seed=0,
            timing_evidence=None, tasks=None, analysis_purpose="primary", baseline_role="historical"):
    """Audit + analysis report (dict). Paired numbers only when the audit is complete; latency
    differences only when, in addition, ``timing_evidence`` (a JSON path) validates and exactly one
    new-results root is supplied.

    new_results: one root or a list of roots (merged; cross-root duplicates are invalid).
    baseline_results: one root. tasks: None (all 5) or a unique subset of TASK_NAMES.
    analysis_purpose: "primary" (timing_replay never read) or "timing" (H=8 timing_replay accepted;
    success rates labelled timing_reference_descriptive_only).
    baseline_role: "historical" (default) or "current_environment" (fresh H8 primary baseline).
    """
    if not is_int(expected_episodes) or expected_episodes < 1:
        raise ValueError("expected_episodes must be a positive integer")
    if analysis_purpose not in ANALYSIS_PURPOSES:
        raise ValueError(f"analysis_purpose must be one of {ANALYSIS_PURPOSES}, got {analysis_purpose!r}")
    if baseline_role not in BASELINE_ROLES:
        raise ValueError(f"baseline_role must be one of {BASELINE_ROLES}, got {baseline_role!r}")
    if baseline_role == "current_environment" and analysis_purpose != "primary":
        raise ValueError("current_environment baseline requires primary analysis")
    tasks = normalize_tasks(tasks)
    new_roots = normalize_new_roots(new_results)
    multi_root = len(new_roots) > 1
    excluded = {"H2": [], "H8": []}
    sides = {}
    sides[NEW_H], unattributed, notes, cross_root_dups = collect_new(new_roots, expected_episodes, excluded["H2"])
    sides[BASE_H], bad, note = collect(baseline_results, BASE_H, expected_episodes,
                                       timing_replay=analysis_purpose == "timing", excluded=excluded["H8"])
    unattributed += bad
    notes += note
    for h in (NEW_H, BASE_H):  # unselected tasks are outside the analysis entirely
        sides[h] = {key: c for key, c in sides[h].items() if key[0] in tasks}
    cross_root_dups = [d for d in cross_root_dups if d["task"] in tasks]
    keys = list(itertools.product(tasks, METHODS, TRAIN_SEEDS, STEPS))

    per_seed, audit = [], {}
    for h in (NEW_H, BASE_H):
        missing, invalid = [], []
        for key in keys:
            task, method, seed, k = key
            cond = sides[h].get(key)
            status = "missing" if cond is None else "valid" if cond["valid"] else "invalid"
            row = {"role": "new" if h == NEW_H else "baseline", "task": task, "method": method,
                   "train_seed": seed, "steps": k, "action_horizon": h, "status": status,
                   "path": cond["path"] if cond else None, "errors": cond["errors"] if cond else [],
                   "source": cond.get("source") if cond else None,
                   "source_root": cond.get("source_root") if cond else None}
            if status == "valid":
                row.update(cond["timing"], **cond["stats"])
            (missing if status == "missing" else invalid if status == "invalid" else []).append(
                {"task": task, "method": method, "train_seed": seed, "steps": k, "action_horizon": h,
                 **({"path": cond["path"], "errors": cond["errors"]} if cond else {})})
            per_seed.append(row)
        valid = len(keys) - len(missing) - len(invalid)
        audit[f"H{h}"] = {"expected_conditions": len(keys), "valid_conditions": valid,
                          "missing_conditions": len(missing), "invalid_conditions": len(invalid),
                          "expected_episodes": len(keys) * expected_episodes,
                          "valid_episodes": valid * expected_episodes,
                          "missing": missing, "invalid": invalid}

    pair_problems, warnings, pairs = [], [], []
    for (task, method, seed, k_new, k_base, label) in (
            [(t, m, s, k, k, "H2-H8") for t, m, s, k in keys] +
            [(t, m, s, SECONDARY[0], SECONDARY[1], "K4H2-K16H8")
             for t, m, s in itertools.product(tasks, METHODS, TRAIN_SEEDS)]):
        new, base = sides[NEW_H].get((task, method, seed, k_new)), sides[BASE_H].get((task, method, seed, k_base))
        if not (new and base and new["valid"] and base["valid"]):
            continue
        blocking, warn = pair_mismatches(new, base, compare_steps=(label == "H2-H8"))
        tag = f"{label} {task}/{method}/seed{seed}/K{k_new}vsK{k_base}"
        warnings += [f"{tag}: {w}" for w in warn]
        if blocking:
            pair_problems.append({"pair": tag, "mismatches": blocking})
        pairs.append((label, task, method, seed, k_new, k_base, new, base))
    design_problems, design_warn = design_mismatches(sides, tasks)
    warnings += design_warn

    any_missing = any(audit[f"H{h}"]["missing_conditions"] for h in (NEW_H, BASE_H))
    any_invalid = unattributed or pair_problems or design_problems or \
        any(audit[f"H{h}"]["invalid_conditions"] for h in (NEW_H, BASE_H))
    status = "invalid" if any_invalid else "incomplete" if any_missing else "complete"

    sr_role = SUCCESS_RATE_ROLES[analysis_purpose]
    aggregate = []
    for task, method, k, h in itertools.product(tasks, METHODS, STEPS, (NEW_H, BASE_H)):
        conds = [sides[h].get((task, method, s, k)) for s in TRAIN_SEEDS]
        ok = all(c and c["valid"] for c in conds)
        row = {"task": task, "method": method, "steps": k, "action_horizon": h,
               "role": "new" if h == NEW_H else "baseline", "success_rate_role": sr_role,
               "n_train_seeds_valid": sum(bool(c and c["valid"]) for c in conds),
               "status": "complete" if ok else "incomplete",
               "train_seed_aggregation": "mean and sample SD (ddof=1) across 3 training seeds"}
        for metric in ("success_rate",) + COST_METRICS + ("control_steps_mean_success_only",) + LATENCY_METRICS:
            values = [c["stats"][metric] for c in conds] if ok else []
            name = f"descriptive_{metric}" if metric in LATENCY_METRICS else metric
            row[f"{name}_mean"], row[f"{name}_sd_ddof1"] = mean_sd(values)
        row["success_rate_per_seed"] = [c["stats"]["success_rate"] for c in conds] if ok else None
        aggregate.append(row)

    evidence = validate_timing_evidence(timing_evidence, sides, tasks=tasks, analysis_purpose=analysis_purpose,
                                        baseline_role=baseline_role)
    paired, latency_reasons = [], {f"timing evidence: {r}" for r in evidence["reasons"]}
    if multi_root:  # conservative guard: one evidence file cannot cover several GPU workers
        latency_reasons.add(MULTI_ROOT_LATENCY_REASON)
    official_latency = status == "complete" and evidence["valid"] and not multi_root
    if status == "complete":
        grouped = {}
        for label, task, method, seed, k_new, k_base, new, base in pairs:
            ok_latency, reasons = latency_comparability(new, base)
            ok_latency = ok_latency and evidence["valid"] and not multi_root
            official_latency = official_latency and ok_latency
            latency_reasons.update(reasons)
            fields = {"task": task, "method": method, "steps_new": k_new, "steps_baseline": k_base,
                      "action_horizon_new": NEW_H, "action_horizon_baseline": BASE_H,
                      "success_rate_role": sr_role}
            if label == "K4H2-K16H8":
                fields.update(nominal_nfe_per_control_step_new=k_new / NEW_H,
                              nominal_nfe_per_control_step_baseline=k_base / BASE_H,
                              cost_note="approximately the same nominal NFE per control step (K/H = 2); "
                                        "not equal measured cost")
            row = paired_row(label, {**fields, "train_seed": seed}, new, base, ok_latency, n_boot, bootstrap_seed)
            paired.append(row)
            grouped.setdefault((label, task, method, k_new), (fields, []))[1].append(row)
        paired += [aggregate_paired(rows, fields) for fields, rows in grouped.values()]
    else:
        latency_reasons.add(f"audit status is {status}")
    if not latency_reasons and not official_latency:
        latency_reasons.add("not all pairs have comparable timing provenance")

    warnings.append("H changes episode duration on success; compare all-episode costs, and treat "
                    "success-only control steps as descriptive (conditioned on success).")
    warnings += [f"timing evidence: {w}" for w in evidence["warnings"]]
    if not official_latency:
        warnings.append("Latency values are raw descriptive measurements, not an official cross-H "
                        "latency comparison.")
    if analysis_purpose == "timing":
        warnings.append(SUCCESS_RATE_NOTES["timing"])
    official_sr = status == "complete" and analysis_purpose == "primary"
    gate = evidence["calibration"]["gate"] if official_latency and evidence["calibration"] else None
    base_valid = [c for c in sides[BASE_H].values() if c["valid"]]
    current_environment = baseline_role == "current_environment"
    limitations = list(LIMITATIONS)
    if current_environment:
        limitations = [s for s in limitations if not s.startswith(("Baseline H=8 results are reused",
                                                                  "A timing_replay receipt",
                                                                  "Wall-clock latency on a shared GPU",
                                                                  EVIDENCE_LIMITATION))]
        limitations.append("Cross-H latency requires an explicit timing-evidence file with matching artifact "
                           "hashes, shared GPU UUID/runtime/CPU affinity, and exclusive=true declarations. "
                           "The same_environment receipt checks every H8 and H2 output against that profile.")
        limitations.append(EVIDENCE_LIMITATION)
        limitations.append("H=8 and H=2 are newly evaluated under the declared shared runtime profile. "
                           "The audit checks metadata and artifact identity; unrecorded environment and "
                           "concurrent CPU/GPU load differences remain possible.")
    return {
        "analysis": ("replanning H2 vs H8 (fresh H8/H2 evaluation in the current environment)"
                     if current_environment else "replanning H2 vs H8 (offline, observational reuse of H8 baseline)"
                     if analysis_purpose == "primary" else
                     "replanning H2 vs H8 timing reference (offline; success rates descriptive only)"),
        "analysis_purpose": analysis_purpose,
        "baseline_role": baseline_role,
        "success_rate_role": sr_role,
        "success_rate_note": ("Success rates compare fresh H2 and H8 results; H8 is the primary baseline "
                              "for the current environment." if current_environment else SUCCESS_RATE_NOTES[analysis_purpose]),
        "status": status, "official_comparison": official_sr, "official_success_rate_comparison": official_sr,
        "official_latency_comparison": official_latency,
        "latency_gate": gate,
        "latency_scope": ("mixed new-results roots: separate per-GPU timing reports required" if multi_root
                          else "single new-results root (one GPU worker)"),
        "latency_comparison_reasons": sorted(latency_reasons),
        "paired_status": "computed" if status == "complete" else
                         f"not computed: audit status is {status}; no paired deltas reported",
        "timing_evidence": evidence,
        "baseline_h8": {"role": ("fresh H8 primary success-rate reference in the current environment"
                                  if current_environment else BASELINE_H8_ROLES[analysis_purpose]),
                        "timing_replay_outputs": "accepted" if analysis_purpose == "timing" else "excluded",
                        "valid_conditions_by_source": {
                            src: sum(c.get("source") == src for c in base_valid) for src in ("main", "timing_replay")}},
        "inputs": {"new_results": (str(new_results) if isinstance(new_results, (str, os.PathLike))
                                   else [str(r) for r in new_roots]),
                   "new_results_roots": [str(r) for r in new_roots],
                   "baseline_results": str(baseline_results),
                   "tasks": list(tasks), "analysis_purpose": analysis_purpose, "baseline_role": baseline_role,
                   "expected_episodes": expected_episodes, "n_boot": n_boot, "bootstrap_seed": bootstrap_seed,
                   "timing_evidence": None if timing_evidence is None else str(timing_evidence)},
        "design": {"tasks": list(tasks), "methods": list(METHODS), "train_seeds": list(TRAIN_SEEDS),
                   "steps": list(STEPS), "action_horizons": {"new": NEW_H, "baseline": BASE_H},
                   "conditions_per_h": len(keys), "episodes_per_h": len(keys) * expected_episodes,
                   "conditions_total": 2 * len(keys), "episodes_total": 2 * len(keys) * expected_episodes,
                   "primary": "same method/task/K, H2 - H8, paired by scene id + episode seed within each "
                              "training seed",
                   "secondary": "K4H2 - K16H8, approximately the same nominal NFE per control step "
                                "(K/H = 2), not equal measured cost"},
        "audit": {**audit, "unattributed_files": unattributed, "pair_mismatches": pair_problems,
                  "design_mismatches": design_problems, "notes": notes,
                  "cross_root_duplicates": cross_root_dups, "excluded_timing_replay_files": excluded},
        "per_seed": per_seed, "aggregate": aggregate, "paired": paired,
        "warnings": warnings, "limitations": limitations,
    }


OUTPUT_FILES = ("summary.json", "per-seed.csv", "aggregate.csv", "paired.csv")


def _write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})


def write_outputs(report, output_dir):
    """summary.json + per-seed/aggregate/paired CSV. Existing files are never overwritten."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    existing = [name for name in OUTPUT_FILES if (out / name).exists()]
    if existing:
        raise FileExistsError(f"{out} already contains {existing}; choose a new --output-dir")
    with open(out / "summary.json", "x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    _write_csv(out / "per-seed.csv", report["per_seed"])
    _write_csv(out / "aggregate.csv", report["aggregate"])
    _write_csv(out / "paired.csv", report["paired"])
    return [str(out / name) for name in OUTPUT_FILES]
