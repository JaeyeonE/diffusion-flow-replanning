"""Stages of 1106_replanning-h200 (fixed).

validation  5 tasks x 2 methods x seed 0 x K 1/4/16 x H 2/8, first 3 validation scenes: 60 / 180
reference   H=8, 5 tasks x 2 methods x 3 seeds x K 1/4/16, 50 test scenes: 90 / 4500
main        H=2, otherwise identical to reference: 90 / 4500
"""
import itertools

from ..design import EPISODES, H_BASE, H_NEW, KS, METHODS, TASKS, TRAIN_SEEDS, VALIDATION_EPISODES

EXPERIMENT_ID = "1106_replanning-h200"
STAGES = ("validation", "reference", "main")


def matrix(stage):
    """[(task, method, train_seed, K, H, episodes)] of a stage, in launch order."""
    hs, seeds, n = ((H_NEW, H_BASE), (0,), VALIDATION_EPISODES) if stage == "validation" else (
        ((H_BASE,) if stage == "reference" else (H_NEW,)), TRAIN_SEEDS, EPISODES)
    return [(t, m, s, k, h, n) for t, m, s, k, h in
            itertools.product(TASKS, METHODS, seeds, KS, hs)]


def output_prefix(stage):
    """Reference outputs keep the <root>/main layout read by the analysis as the H=8 baseline root."""
    return "reference/main" if stage == "reference" else stage
