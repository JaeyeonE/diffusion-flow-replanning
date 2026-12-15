"""One srun task of the Hawk job: the worker selected by SLURM_PROCID.

Order: config -> Slurm task identity -> worker lock (duplicates fail here) -> baseline check ->
GPU UUID via PyTorch device 0 + nvidia-smi -> freeze CUDA_VISIBLE_DEVICES -> profile ->
scontrol record -> plan (created once from this execution, otherwise loaded and verified) ->
allocation record of this step -> validation, reference, main through the paired engine.
A failure stops the worker (srun --kill-on-bad-exit=1 then stops the other task); nothing retries.
"""
from functools import partial
import json
import os
from pathlib import Path
import subprocess

from ..baseline import check_baseline
from ..common import BlockedError, dump_json, now, write_plan
from ..paired import launch as engine
from ..paired.plan import PathMap, build_plan, load_plan
from ..paired.spec import STAGES
from . import profile as hawk_profile, slurm
from .config import check_paths, designs_for, load_config


def acquire_worker_lock(campaign, worker, env):
    """<campaign>/<worker>.lock for the whole worker process; an existing lock blocks."""
    path = Path(campaign) / f"{worker}.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise BlockedError(f"{path} exists: another {worker} may be running. If it is stale, confirm no "
                           "process uses this campaign, then remove it by hand") from None
    with os.fdopen(fd, "w") as f:
        json.dump({"pid": os.getpid(), "worker": worker, "slurm_job_id": env["job_id"],
                   "slurm_step_id": env["step_id"], "node": env["node"], "started_at": now()}, f)
    return path


def prepare_plan(root, baseline, profile, mapper, design):
    """Write the plan once; afterwards load it and require it to equal the plan rebuilt now."""
    fresh, files = build_plan(baseline, profile, mapper, design)
    path = Path(root) / "plan.json"
    if not path.exists():
        write_plan(Path(root), fresh, files)
        return path
    plan, root, _ = load_plan(path, design)
    if plan["profile"] != profile:
        raise BlockedError("actual GPU/runtime/CPU affinity differs from the existing plan profile; a resumed "
                           "worker must run on the same GPU UUID, host, interpreter and CPU set")
    rebuilt = json.loads(json.dumps(dict(fresh, created_at=plan["created_at"])))
    if rebuilt != plan:
        raise BlockedError("existing plan differs from the plan rebuilt from the verified inputs")
    for rel, data in files.items():
        if not (root / rel).is_file() or (root / rel).read_bytes() != data:
            raise BlockedError(f"derived bank {rel} differs from the plan inputs")
    return path


def run_worker(config_path, environ=None, runner=subprocess.run, resolve=None, capture=None, scontrol=None):
    """Run every stage of this task's worker. Returns the plan path."""
    environ = os.environ if environ is None else environ
    cfg = load_config(config_path)
    gpu = cfg["gpu"]
    resolve = partial(hawk_profile.resolve_device, gpu=gpu) if resolve is None else resolve
    capture = partial(hawk_profile.capture_profile, gpu=gpu) if capture is None else capture
    scontrol = slurm.query_job if scontrol is None else scontrol
    check_paths(cfg)
    env = slurm.read_slurm_env(environ)
    worker = env["worker"]
    design = designs_for(cfg)[worker]
    campaign = Path(cfg["experiment_dir"]).resolve()
    campaign.mkdir(exist_ok=True)
    lock = acquire_worker_lock(campaign, worker, env)
    try:
        mapper = PathMap(cfg["maps"])
        baseline = check_baseline([cfg["baseline_dir"]], cfg["checkpoint_inventory"], cfg["source_manifest"],
                                  cfg["validation_bank_dir"], cfg["source_root"], mapper)
        check_paths(cfg, baseline["protected"])
        python, source = cfg["python"], cfg["source_root"]
        uuid = resolve(python, source, environ)
        hawk_profile.freeze_device(environ, uuid)
        profile = capture(python, source, worker, environ)
        if profile["gpu_uuid"] != uuid or profile["worker"] != worker:
            raise BlockedError("profile GPU/worker differs from the resolved device")
        hawk_profile.check_profile_gpu(profile, gpu)
        job = slurm.scheduler_state(scontrol(env["job_id"]), env)
        root = campaign / worker
        plan_path = prepare_plan(root, baseline, profile, mapper, design)
        record = root / "allocations" / f"slurm-{env['job_id']}.{env['step_id']}.json"
        dump_json(record, slurm.allocation_doc(design, env, profile, job))
        print(f"{worker}: tasks {list(design.tasks)} on {uuid} ({profile['host']}), "
              f"expires {job['expires_at']}", flush=True)
        for stage in STAGES:
            engine.execute(plan_path, stage,
                           lambda prof: slurm.live_allocation(record, prof, design, env, scontrol), design,
                           runner=runner, probe=lambda py, src: capture(py, src, worker, environ),
                           environ=environ)
        return plan_path
    finally:
        lock.unlink()
