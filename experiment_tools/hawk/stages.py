"""Identity, worker task partition and Slurm request of 1106_replanning-hawk (fixed).

worker0 (SLURM_PROCID 0)  can, square, lift, tool_hang   validation 48/144, reference 72/3600, main 72/3600
worker1 (SLURM_PROCID 1)  transport                       validation 12/36,  reference 18/900,  main 18/900
total                                                      validation 60/180, reference 90/4500, main 90/4500

Each worker runs every method, seed, K and both H of its tasks on its own A100 and CPU set.
"""
from ..common import BlockedError
from ..design import TASKS
from ..paired.spec import STAGES, PairedDesign

EXPERIMENT_ID = "1106_replanning-hawk"
GPU_FAMILY = "A100"
WORKER_ORDER = ("worker0", "worker1")            # index = SLURM_PROCID
WORKERS = {"worker0": ("can", "square", "lift", "tool_hang"), "worker1": ("transport",)}
CPUS_PER_WORKER = 4
GPU_MEMORY_MIB = (38000, 42000)                  # A100 40GB reports about 40960 MiB
PINNED_PACKAGES = (("numpy", "1.26.4"), ("robomimic", "0.5.0"), ("robosuite", "1.5.1"),
                   ("mujoco", "3.2.7"), ("diffusers", "0.11.1"), ("h5py", "3.16.0"))
PYTHON_VERSIONS = ("3.10", "3.11")
# Request of the one batch job (configs/jyheo-replanning-hawk.sbatch must match; tested).
SLURM = {"job_name": "jyheo_dvkim_replanning", "partition": "a100_40g", "account": "m-gpu", "qos": "m-qos",
         "nodes": 1, "ntasks": 2, "gpus_per_task": 1, "gres": "gpu:2", "cpus_per_task": CPUS_PER_WORKER, "mem": "64G",
         "time": "36:00:00"}
MAX_WALL_S = 36 * 3600
EXCLUSIVE_BASIS = ("Slurm gres/gpu binds one A100 to this job step (--gpu-bind=single:1); the node, CPU "
                   "memory bandwidth and file system may be shared with other jobs")


def worker_design(worker):
    if worker not in WORKERS:
        raise BlockedError(f"unknown worker {worker!r}; expected one of {list(WORKER_ORDER)}")
    return PairedDesign(
        EXPERIMENT_ID, GPU_FAMILY, tasks=WORKERS[worker], worker=worker, pinned_packages=PINNED_PACKAGES,
        python_versions=PYTHON_VERSIONS,
        allocation_exact=(("exclusive", True), ("worker", worker), ("scheduler", "slurm"),
                          ("job_name", SLURM["job_name"]), ("partition", SLURM["partition"]),
                          ("account", SLURM["account"]), ("qos", SLURM["qos"]),
                          ("expires_source", "scontrol EndTime")),
        allocation_nonempty=("slurm_job_id", "slurm_step_id", "slurm_cuda_visible_devices",
                             "scheduler_evidence"))


def check_coverage(workers):
    """Worker task subsets must partition the 5 tasks exactly and sum to the full matrix.

    Returns {stage: {"conditions", "episodes"}} of the whole campaign.
    """
    if not isinstance(workers, dict) or not workers:
        raise BlockedError("no workers")
    owner = {}
    for worker, tasks in workers.items():
        if not isinstance(tasks, (list, tuple)) or not tasks:
            raise BlockedError(f"{worker}: empty task subset")
        if len(set(tasks)) != len(tasks):
            raise BlockedError(f"{worker}: duplicate tasks {list(tasks)}")
        for task in tasks:
            if task not in TASKS:
                raise BlockedError(f"{worker}: unknown task {task!r}")
            if task in owner:
                raise BlockedError(f"task {task} assigned to both {owner[task]} and {worker}")
            owner[task] = worker
    missing = [t for t in TASKS if t not in owner]
    if missing:
        raise BlockedError(f"tasks without a worker: {missing}")
    full = PairedDesign(EXPERIMENT_ID, GPU_FAMILY)
    designs = [PairedDesign(EXPERIMENT_ID, GPU_FAMILY, tasks=tuple(t for t in TASKS if t in tasks), worker=w)
               for w, tasks in workers.items()]
    for stage in STAGES:
        if sorted(row for d in designs for row in d.matrix(stage)) != sorted(full.matrix(stage)):
            raise BlockedError(f"{stage}: worker matrices do not add up to the full matrix")
    return full.counts()


TOTALS = check_coverage(WORKERS)   # the fixed partition is checked on import
DESIGNS = {w: worker_design(w) for w in WORKER_ORDER}
if tuple(WORKERS) != WORKER_ORDER:
    raise BlockedError("WORKERS and WORKER_ORDER disagree")
