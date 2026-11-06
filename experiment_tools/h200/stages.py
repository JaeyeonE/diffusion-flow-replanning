"""Stages of 1106_replanning-h200 (fixed).

validation  5 tasks x 2 methods x seed 0 x K 1/4/16 x H 2/8, first 3 validation scenes: 60 / 180
reference   H=8, 5 tasks x 2 methods x 3 seeds x K 1/4/16, 50 test scenes: 90 / 4500
main        H=2, otherwise identical to reference: 90 / 4500
"""
from ..paired.spec import STAGES, PairedDesign, output_prefix  # noqa: F401  (public API)

EXPERIMENT_ID = "1106_replanning-h200"
DESIGN = PairedDesign(EXPERIMENT_ID, "H200")   # all 5 tasks, one root, confirmed allocation file


def matrix(stage):
    """[(task, method, train_seed, K, H, episodes)] of a stage, in launch order."""
    return DESIGN.matrix(stage)
