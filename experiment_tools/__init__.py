"""Orchestration and offline analysis of the replanning experiments.

The evaluator itself (``policy_study``, ``policy_models``) is never modified here; these modules
plan, launch and audit ``python -m policy_study.cli evaluate`` runs and analyze their outputs.

    design       shared matrix: tasks, methods, training seeds, K, H, episodes, fixed settings
    common       BlockedError, hashing, JSON files, path containment
    evaluation   evaluator output check, command line, log/exit paths, run lock
    baseline     selection and verification of the reused H=8 baseline
    aga          1105_replanning-budget (historical AGA runs): stages, plan, launcher
    paired       shared engine of fresh paired H8/H2 runs: design, plan, launch, report
    h200         1106_replanning-h200 (fresh H8/H2 on one H200): stages, profile, plan, launcher
    hawk         1106_replanning-hawk (two A100 workers in one Slurm job): config, Slurm, profile,
                 worker, per-worker and overall reports
    analysis     offline H2 vs H8 audit, timing evidence, statistics and report
"""
