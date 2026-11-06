"""Stage and worker definitions of 1105_replanning-budget (AGA, historical; unchanged).

single_gpu   validation 30/90 -> calibration (Can, H=8, 3 test scenes) 6/18 -> main 90/4500
gpu0_transport  validation 6/18 -> timing_replay (Transport H=8) 18/900 -> main 18/900, on GPU0
gpu1_other      validation 24/72 -> calibration 6/18 -> main 72/3600, on the baseline GPU
"""
import itertools

from ..common import BlockedError
from ..design import EPISODES, H_BASE, H_NEW, KS, METHODS, TASKS, TRAIN_SEEDS, VALIDATION_EPISODES

EXPERIMENT_ID = "1105_replanning-budget"
STAGES = ("validation", "calibration", "main")   # single_gpu stages
ALL_STAGES = ("validation", "calibration", "timing_replay", "main")
# stage: (tasks, train seeds, H, episodes = first N scenes of the stage bank)
STAGE_SPECS = {"validation": (TASKS, (0,), H_NEW, VALIDATION_EPISODES),
               "calibration": (("can",), (0,), H_BASE, 3),
               "timing_replay": (("transport",), TRAIN_SEEDS, H_BASE, EPISODES),
               "main": (TASKS, TRAIN_SEEDS, H_NEW, EPISODES)}
STAGE_COUNTS = {"validation": (30, 90), "calibration": (6, 18), "main": (90, 4500)}
# Fixed two-GPU split. Each worker plan lives in its own experiment root; stages run in this order.
OTHER_TASKS = tuple(t for t in TASKS if t != "transport")
WORKERS = {"single_gpu": {"validation": TASKS, "calibration": ("can",), "main": TASKS},
           "gpu0_transport": {"validation": ("transport",), "timing_replay": ("transport",),
                              "main": ("transport",)},
           "gpu1_other": {"validation": OTHER_TASKS, "calibration": ("can",), "main": OTHER_TASKS}}
WORKER_COUNTS = {"single_gpu": STAGE_COUNTS,
                 "gpu0_transport": {"validation": (6, 18), "timing_replay": (18, 900), "main": (18, 900)},
                 "gpu1_other": {"validation": (24, 72), "calibration": (6, 18), "main": (72, 3600)}}
GPU0_UUID = "GPU-bad6ad7d-070f-3415-b752-9d0096a7b44a"   # read-only check on the baseline host
# run_config fields that must equal the baseline (H and, for derived banks, the bank differ).
SAME_AS_BASELINE = ("method", "sampler", "steps", "train_seed", "checkpoint", "checkpoint_sha256",
                    "plugin", "horizon", "device", "base_seed")
TEST_BANK_STAGES = ("main", "timing_replay")   # run on the unchanged baseline test bank


def stage_matrix(stage, worker="single_gpu"):
    tasks, seeds, h, n = STAGE_SPECS[stage]
    wanted = WORKERS[worker].get(stage, ())
    return [(t, m, s, k, h, n) for t, m, s, k in itertools.product(tasks, METHODS, seeds, KS) if t in wanted]


def worker_stages(worker):
    return tuple(s for s in ALL_STAGES if s in WORKERS[worker])


def worker_hardware(baseline_hardware, worker):
    """Same host/GPU model as the baseline; gpu0_transport runs on GPU0, the others on the baseline GPU."""
    return dict(baseline_hardware,
                gpu_uuid=GPU0_UUID if worker == "gpu0_transport" else baseline_hardware["gpu_uuid"])


def check_worker_split():
    """The two worker main stages are disjoint and together are exactly the single_gpu main stage."""
    a, b = (set(stage_matrix("main", w)) for w in ("gpu0_transport", "gpu1_other"))
    if a & b or a | b != set(stage_matrix("main")) or len(a | b) != 90:
        raise BlockedError("worker main H=2 matrices must be disjoint and cover the 90 conditions")
