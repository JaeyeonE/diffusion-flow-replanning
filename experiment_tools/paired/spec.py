"""Design of a fresh paired H8/H2 evaluation: identity, task subset and condition matrix.

validation  tasks x 2 methods x seed 0 x K 1/4/16 x H 2/8, first 3 validation scenes
reference   H=8, tasks x 2 methods x 3 seeds x K 1/4/16, 50 test scenes
main        H=2, otherwise identical to reference

With all 5 tasks: 60 / 180, 90 / 4500 and 90 / 4500 conditions / episodes.
"""
from dataclasses import dataclass
import itertools
from typing import Optional

from ..common import BlockedError
from ..design import EPISODES, H_BASE, H_NEW, KS, METHODS, TASKS, TRAIN_SEEDS, VALIDATION_EPISODES
from ..evaluation import RUNTIME_KEYS

STAGES = ("validation", "reference", "main")
VERSIONS = RUNTIME_KEYS + ("h5py",)   # runtime keys frozen by a profile


def output_prefix(stage):
    """Reference outputs keep the <root>/main layout read by the analysis as the H=8 baseline root."""
    return "reference/main" if stage == "reference" else stage


@dataclass(frozen=True)
class PairedDesign:
    """Explicit identity of one paired run.

    experiment_id      plan/receipt/allocation identity
    gpu_family         expected GPU family of the profile (reporting and messages)
    tasks              nonempty subset of design.TASKS in canonical order
    worker             None for a single-root run; else the worker name (root <experiment_id>/<worker>)
    pinned_packages    ((package, version), ...) the profile runtime must equal
    python_versions    allowed "major.minor" prefixes of the profile Python; empty allows any
    allocation_exact   ((key, value), ...) every allocation record must carry (same type and value)
    allocation_nonempty keys every allocation record must carry as nonempty values
    """
    experiment_id: str
    gpu_family: str
    tasks: tuple = TASKS
    worker: Optional[str] = None
    pinned_packages: tuple = ()
    python_versions: tuple = ()
    allocation_exact: tuple = (("exclusive", True),)
    allocation_nonempty: tuple = ("confirmed_by",)

    def __post_init__(self):
        tasks = self.tasks
        if (not isinstance(tasks, tuple) or not tasks or len(set(tasks)) != len(tasks)
                or tasks != tuple(t for t in TASKS if t in tasks)):
            raise BlockedError(f"design tasks must be a nonempty unique subset of {TASKS} in that order, "
                               f"got {tasks!r}")
        if not self.experiment_id or not self.gpu_family:
            raise BlockedError("design needs an experiment id and a GPU family")
        if self.worker is not None and (not isinstance(self.worker, str) or not self.worker.isidentifier()):
            raise BlockedError(f"invalid worker name {self.worker!r}")

    @property
    def root_parts(self):
        """Trailing directory names of the plan root."""
        return (self.experiment_id,) if self.worker is None else (self.experiment_id, self.worker)

    def matrix(self, stage):
        """[(task, method, train_seed, K, H, episodes)] of a stage, in launch order."""
        if stage not in STAGES:
            raise BlockedError(f"unknown stage {stage!r}")
        hs, seeds, n = ((H_NEW, H_BASE), (0,), VALIDATION_EPISODES) if stage == "validation" else (
            ((H_BASE,) if stage == "reference" else (H_NEW,)), TRAIN_SEEDS, EPISODES)
        return [(t, m, s, k, h, n) for t, m, s, k, h in
                itertools.product(self.tasks, METHODS, seeds, KS, hs)]

    def counts(self):
        """{stage: {"conditions", "episodes"}} as recorded in plan["design"]."""
        return {s: {"conditions": len(self.matrix(s)), "episodes": sum(c[-1] for c in self.matrix(s))}
                for s in STAGES}

    def identity(self):
        """Fields that bind receipts to this design."""
        ident = {"experiment_id": self.experiment_id}
        if self.worker is not None:
            ident.update(worker=self.worker, tasks=list(self.tasks))
        return ident
