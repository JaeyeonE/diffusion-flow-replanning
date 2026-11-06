"""Offline H=2 vs H=8 replanning analysis over existing evaluation outputs (CPU, standard library + NumPy).

Imports run in one direction (no cycles):

    stats         per-condition descriptive statistics, per-seed paired rows, seed aggregation
    schema        audit of one condition's metadata and records against the evaluator schema
    collect       result layouts, condition loading, task/root selection           (schema, stats)
    consistency   pair and full-factorial metadata invariants                      (schema)
    evidence      timing-evidence files and calibration / replay / same-environment receipts (schema)
    report        analyze() and output files                                      (all of the above)
    cli           command line (scripts/analyze_replanning.py)                     (collect, report)

``policy_study.replanning_metrics`` remains as a compatibility import path.
"""
