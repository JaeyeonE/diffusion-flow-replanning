"""Plan of 1106_replanning-h200, built from the verified baseline and the shared design.

The baseline (``experiment_tools.baseline.check_baseline``) supplies checkpoints, banks, protected
inputs and source hashes; the H200 design supplies the matrix. Construction and checks live in
``experiment_tools.paired.plan``.
"""
from ..paired import plan as engine
from ..paired.plan import ORIGINAL_PACKAGES, PathMap  # noqa: F401  (public API)
from .stages import DESIGN


def build_plan(baseline, profile, mapper):
    """Returns (plan dict, {relative bank path: bytes}) without touching the filesystem."""
    return engine.build_plan(baseline, profile, mapper, DESIGN)


def check_matrix(plan):
    engine.check_matrix(plan, DESIGN)


def load_plan(path):
    return engine.load_plan(path, DESIGN)
