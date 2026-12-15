"""Input config of 1106_replanning-hawk and the CPU-only preflight before submission.

The config is one JSON object with exactly these keys (all paths absolute):

    experiment_id         "1106_replanning-hawk"
    experiment_dir        campaign root named 1106_replanning-hawk; worker roots are <dir>/worker0, <dir>/worker1
    python                project interpreter that runs the evaluator (and this orchestration)
    source_root           frozen evaluator source snapshot (policy_study/, policy_models/); cwd of every rollout
    orchestration_root    checkout containing scripts/hawk_replanning.py; must be the running code
    baseline_dir          relocated immutable AGA results tree (H=8 baseline metadata)
    checkpoint_inventory  checkpoint_inventory.json of the baseline
    source_manifest       source_manifest.json of the baseline
    validation_bank_dir   <task>/validation.json banks
    maps                  ["OLD=NEW", ...] absolute prefix maps for recorded checkpoint/bank paths

and optionally

    gpu                   {"family": "A100", "memory_mib": [38000, 42000]}: device-name substring and
                          total-memory range each worker GPU must match. Omitted means these
                          A100 40GB defaults, so configs of the archived run read and resume unchanged.
"""
import json
import os
from pathlib import Path
import subprocess

from ..baseline import check_baseline
from ..common import BlockedError, overlaps, read_json
from ..design import FIXED_ENV
from ..evaluation import runtime_probe
from ..paired.plan import PathMap, check_runtime, load_plan
from ..paired.launch import check_inputs, stage_status
from ..paired.spec import STAGES, VERSIONS
from .profile import check_profile_gpu
from .stages import DEFAULT_GPU, EXPERIMENT_ID, WORKER_ORDER, WORKERS, check_coverage, worker_designs

REPO_ROOT = Path(__file__).resolve().parents[2]
PATH_KEYS = ("experiment_dir", "python", "source_root", "orchestration_root", "baseline_dir",
             "checkpoint_inventory", "source_manifest", "validation_bank_dir")
CONFIG_KEYS = ("experiment_id",) + PATH_KEYS + ("maps",)
OPTIONAL_KEYS = ("gpu",)
CPU_PROBE = runtime_probe(VERSIONS[2:])   # versions, policy_study origin, CPU affinity; no torch import


def gpu_spec(value):
    """{"family": str, "memory_mib": (low, high)} from the optional config value (None = defaults)."""
    if value is None:
        return dict(DEFAULT_GPU)
    if not isinstance(value, dict) or sorted(value) != ["family", "memory_mib"]:
        raise BlockedError('gpu must be {"family": "...", "memory_mib": [low, high]}')
    family, memory = value["family"], value["memory_mib"]
    if not isinstance(family, str) or not family.strip() or family != family.strip():
        raise BlockedError(f"gpu.family must be a nonempty device-name substring, got {family!r}")
    if (not isinstance(memory, list) or len(memory) != 2
            or not all(isinstance(m, int) and not isinstance(m, bool) for m in memory)
            or not 0 < memory[0] <= memory[1]):
        raise BlockedError(f"gpu.memory_mib must be [low, high] positive integers MiB, got {memory!r}")
    return {"family": family, "memory_mib": tuple(memory)}


def designs_for(cfg):
    return worker_designs(cfg["gpu"]["family"])


def load_config(path):
    """Parse and validate the config syntax; no filesystem access beyond reading the file."""
    cfg = read_json(path)
    if not isinstance(cfg, dict):
        raise BlockedError(f"{path}: config must be a JSON object")
    unknown = sorted(set(cfg) - set(CONFIG_KEYS) - set(OPTIONAL_KEYS))
    missing = [k for k in CONFIG_KEYS if k not in cfg]
    if unknown or missing:
        raise BlockedError(f"{path}: unknown keys {unknown}, missing keys {missing}")
    if cfg["experiment_id"] != EXPERIMENT_ID:
        raise BlockedError(f"experiment_id must be {EXPERIMENT_ID}")
    for key in PATH_KEYS:
        value = cfg[key]
        if (not isinstance(value, str) or not value or not os.path.isabs(value) or ".." in Path(value).parts
                or any(ch in value for ch in "\n\r\0")):
            raise BlockedError(f"{key} must be an absolute path without '..', got {value!r}")
    if not isinstance(cfg["maps"], list) or not all(isinstance(m, str) for m in cfg["maps"]):
        raise BlockedError("maps must be a list of OLD=NEW strings")
    PathMap(cfg["maps"])
    if Path(cfg["experiment_dir"]).name != EXPERIMENT_ID:
        raise BlockedError(f"experiment_dir must be a directory named {EXPERIMENT_ID}")
    return dict(cfg, gpu=gpu_spec(cfg.get("gpu")))


def input_roots(cfg):
    """Every input location the campaign root must stay apart from."""
    roots = [cfg["source_root"], cfg["orchestration_root"], cfg["baseline_dir"], cfg["validation_bank_dir"],
             str(Path(cfg["checkpoint_inventory"]).parent), str(Path(cfg["source_manifest"]).parent),
             str(Path(cfg["python"]).parent)]
    for spec in cfg["maps"]:
        roots += spec.split("=", 1)
    return roots


def check_paths(cfg, protected=()):
    """Interpreter, sources and a safe campaign root (no overlap with inputs, no symlinked roots)."""
    python = Path(cfg["python"])
    if not python.is_file() or not os.access(python, os.X_OK):
        raise BlockedError(f"python is not an executable file: {python}")
    source = Path(cfg["source_root"])
    if not (source / "policy_study" / "__init__.py").is_file() or not (source / "policy_models").is_dir():
        raise BlockedError(f"source_root lacks policy_study/ and policy_models/: {source}")
    tools = Path(cfg["orchestration_root"]).resolve()
    if tools != REPO_ROOT or not (tools / "scripts" / "hawk_replanning.py").is_file():
        raise BlockedError(f"orchestration_root {tools} is not the running checkout {REPO_ROOT}")
    if overlaps(source, tools):
        raise BlockedError("frozen evaluator source and orchestration checkout must be separate directories")
    exp = Path(cfg["experiment_dir"])
    resolved = exp.resolve()
    if len(resolved.parts) < 3 or resolved.name != EXPERIMENT_ID:
        raise BlockedError(f"unsafe experiment_dir {resolved}")
    if not resolved.parent.is_dir():
        raise BlockedError(f"parent of experiment_dir does not exist: {resolved.parent}")
    for path in (exp, *(exp / w for w in WORKER_ORDER)):
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise BlockedError(f"{path} must be a real directory, not a symlink or file")
    for root in (*input_roots(cfg), *protected):
        if overlaps(resolved, root):
            raise BlockedError(f"experiment_dir overlaps an input: {root}")


def cpu_runtime(cfg, run=subprocess.run):
    """Interpreter versions and policy_study origin without importing torch or touching a GPU."""
    env = dict(os.environ, **FIXED_ENV)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    r = run([cfg["python"], "-B", "-c", CPU_PROBE], cwd=cfg["source_root"], env=env,
            capture_output=True, text=True, check=True, timeout=300)
    got = json.loads(r.stdout.strip().splitlines()[-1])
    origin = Path(got.get("policy_study") or "").resolve()
    if origin.parent != Path(cfg["source_root"]).resolve() / "policy_study":
        raise BlockedError("interpreter imports policy_study outside the source snapshot")
    if any(not got.get(k) for k in VERSIONS):
        raise BlockedError(f"runtime versions missing: {[k for k in VERSIONS if not got.get(k)]}")
    return got


def preflight(cfg, run=subprocess.run):
    """CPU-only check before sbatch: config paths, baseline, worker partition, interpreter and source,
    and any existing worker plans/locks. Writes nothing; makes no GPU profile, plan or allocation."""
    check_paths(cfg)
    totals = check_coverage(WORKERS)
    mapper = PathMap(cfg["maps"])
    baseline = check_baseline([cfg["baseline_dir"]], cfg["checkpoint_inventory"], cfg["source_manifest"],
                              cfg["validation_bank_dir"], cfg["source_root"], mapper)
    check_paths(cfg, baseline["protected"])
    runtime = cpu_runtime(cfg, run)
    campaign = Path(cfg["experiment_dir"]).resolve()
    designs = designs_for(cfg)
    workers = {}
    for worker in WORKER_ORDER:
        design = designs[worker]
        check_runtime({"runtime": runtime}, baseline["chosen"], design)
        if (campaign / f"{worker}.lock").exists():
            raise BlockedError(f"{campaign / (worker + '.lock')} exists: a worker may be running; if stale, "
                               "confirm no process uses it and remove it by hand")
        root = campaign / worker
        info = {"tasks": list(design.tasks), "design": design.counts(), "plan": "absent (created by the worker)"}
        if (root / "plan.json").exists():
            plan, root, sha = load_plan(root / "plan.json", design)
            check_profile_gpu(plan["profile"], cfg["gpu"])
            check_inputs(plan, root)
            info["plan"] = {"sha256": sha, "gpu_uuid": plan["profile"]["gpu_uuid"], "host": plan["profile"]["host"],
                            "complete": {s: "%d/%d" % stage_status(plan, root, sha, s, design) for s in STAGES}}
        elif root.exists() and any(root.iterdir()):
            raise BlockedError(f"{root} is not empty but has no plan.json")
        workers[worker] = info
    return {"experiment_id": EXPERIMENT_ID, "experiment_dir": str(campaign), "gpu": cfg["gpu"],
            "totals": totals, "workers": workers,
            "runtime": {k: runtime[k] for k in VERSIONS}}
