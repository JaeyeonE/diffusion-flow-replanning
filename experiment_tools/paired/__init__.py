"""Shared engine of fresh paired H8/H2 evaluations (validation, reference H=8, main H=2).

One ``PairedDesign`` fixes the experiment id, task subset, optional worker name, GPU family,
pinned packages and allocation fields. The H200 run (``experiment_tools.h200``) and the Hawk
Slurm workers (``experiment_tools.hawk``) bind their own designs to this engine.

    spec     PairedDesign, stages, matrix, output layout, runtime keys
    plan     PathMap, plan built from the verified baseline, matrix/identity check, plan loading
    launch   input/receipt/allocation gates, condition audit and stage execution
    report   re-audit, same-environment receipt, timing evidence and the offline report
"""
