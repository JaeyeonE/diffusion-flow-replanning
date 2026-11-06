"""Shared design of the H=2 vs H=8 replanning experiments.

The AGA plan (``experiment_tools.aga``), the H200 plan (``experiment_tools.h200``) and the offline
analysis (``experiment_tools.analysis``) all use this one matrix: 5 tasks x 2 methods x 3 training
seeds x K 1/4/16, H=2 against H=8, 50 test-bank scenes per condition. Stage definitions stay in
each experiment's own ``stages`` module.
"""
ENV_TO_TASK = {"PickPlaceCan": "can", "NutAssemblySquare": "square", "Lift": "lift",
               "ToolHang": "tool_hang", "TwoArmTransport": "transport"}
TASKS = ("can", "square", "lift", "tool_hang", "transport")
SAMPLERS = {"diffusion": "ddim", "flow": "euler"}   # unchanged sampler per method
METHODS = tuple(SAMPLERS)
TRAIN_SEEDS = (0, 1, 2)
KS = (1, 4, 16)
H_NEW, H_BASE = 2, 8
EPISODES = 50              # test-bank scenes per condition
VALIDATION_EPISODES = 3    # first validation-bank scenes of a validation stage
WARMUP_CALLS = 10
# Fixed for every stage; children inherit these on top of the caller's environment.
FIXED_ENV = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1",
             "NVIDIA_TF32_OVERRIDE": "0"}


def condition_name(task, method, seed, k, h):
    return f"{task}_{method}_seed{seed}_k{k}_h{h}"
