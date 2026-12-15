"""Allocated GPU, runtime and CPU affinity of one Hawk worker.

1. resolve_device: under the CUDA_VISIBLE_DEVICES that Slurm set for this task (any form, never
   interpreted), PyTorch must see exactly one device; its UUID comes from
   torch.cuda.get_device_properties(0).uuid and is confirmed by nvidia-smi.
2. The worker then freezes CUDA_VISIBLE_DEVICES to that UUID.
3. capture_profile: under the frozen UUID, PyTorch device 0 and nvidia-smi must name that same
   GPU of the expected family and memory range; runtime versions, interpreter, source origin and
   CPU affinity are recorded.

gpu = {"family": substring of the device name, "memory_mib": (low, high)}; default A100 40GB.
"""
import json
from pathlib import Path
import socket
import subprocess

from ..common import BlockedError, NVIDIA_GPU_UUID_RE
from ..design import FIXED_ENV
from ..evaluation import runtime_probe
from ..paired.spec import VERSIONS
from .stages import CPUS_PER_WORKER, DEFAULT_GPU, PYTHON_VERSIONS

TORCH_PROBE = '''
import torch
n = torch.cuda.device_count()
p = torch.cuda.get_device_properties(0) if n == 1 else None
u = getattr(p, 'uuid', None) if p is not None else None
u = str(u) if u is not None else None
v.update(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), visible_devices=n,
         device_name=p.name if p is not None else None,
         device_uuid=None if not u else (u if u.startswith('GPU-') else 'GPU-' + u))
print(json.dumps(v))
'''
DEVICE_PROBE = runtime_probe(VERSIONS[2:], TORCH_PROBE)


def check_gpu(name, memory, gpu=DEFAULT_GPU):
    """Device name contains the expected family and total memory lies in the expected range."""
    low, high = gpu["memory_mib"]
    if gpu["family"] not in (name or "") or not isinstance(memory, int) or not low <= memory <= high:
        raise BlockedError(f"GPU {name!r} with {memory!r} MiB is not a {gpu['family']} with {low}-{high} MiB")


def check_profile_gpu(profile, gpu=DEFAULT_GPU):
    """A recorded profile (plan or fresh) matches the expected GPU family and memory range."""
    if profile.get("gpu_family") != gpu["family"]:
        raise BlockedError(f"profile GPU family {profile.get('gpu_family')!r} != expected {gpu['family']!r}")
    check_gpu(profile.get("gpu_name"), profile.get("gpu_memory_mib"), gpu)
    return profile


def _probe(python, source, environ, run, gpu):
    r = run([python, "-B", "-c", DEVICE_PROBE], cwd=source, env=dict(environ, **FIXED_ENV),
            capture_output=True, text=True, check=True, timeout=300)
    got = json.loads(r.stdout.strip().splitlines()[-1])
    if got.get("visible_devices") != 1:
        raise BlockedError(f"PyTorch must see exactly one GPU, saw {got.get('visible_devices')!r}")
    if not isinstance(got.get("device_uuid"), str) or not NVIDIA_GPU_UUID_RE.fullmatch(got["device_uuid"]):
        raise BlockedError(f"PyTorch device 0 has no full GPU UUID ({got.get('device_uuid')!r})")
    if gpu["family"] not in (got.get("device_name") or ""):
        raise BlockedError(f"PyTorch device 0 is {got.get('device_name')!r}, not a {gpu['family']}")
    return got


def query_gpu(uuid, run=subprocess.run, gpu=DEFAULT_GPU):
    """nvidia-smi record of exactly this UUID: (uuid, name, driver, memory MiB)."""
    r = run(["nvidia-smi", "-i", uuid, "--query-gpu=uuid,name,driver_version,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=30)
    rows = [[x.strip() for x in line.split(",")] for line in r.stdout.strip().splitlines()]
    if len(rows) != 1 or len(rows[0]) != 4 or rows[0][0].lower() != uuid.lower():
        raise BlockedError(f"nvidia-smi does not report exactly the GPU {uuid}")
    got_uuid, name, driver, memory = rows[0]
    try:
        memory = int(float(memory))
    except ValueError:
        raise BlockedError(f"nvidia-smi memory.total {memory!r} unreadable") from None
    check_gpu(name, memory, gpu)
    return got_uuid, name, driver, memory


def resolve_device(python, source, environ, run=subprocess.run, gpu=DEFAULT_GPU):
    """UUID of the single GPU Slurm bound to this task, via PyTorch device 0 and nvidia-smi."""
    cvd = environ.get("CUDA_VISIBLE_DEVICES", "")
    if not cvd or "," in cvd:
        raise BlockedError(f"Slurm must expose exactly one GPU to this task (CUDA_VISIBLE_DEVICES={cvd!r})")
    got = _probe(python, source, environ, run, gpu)
    query_gpu(got["device_uuid"], run, gpu)
    return got["device_uuid"]


def capture_profile(python, source, worker, environ, run=subprocess.run, gpu=DEFAULT_GPU):
    """Profile under the frozen UUID; compared before every condition."""
    uuid = environ.get("CUDA_VISIBLE_DEVICES", "")
    if not NVIDIA_GPU_UUID_RE.fullmatch(uuid):
        raise BlockedError("freeze CUDA_VISIBLE_DEVICES to the resolved GPU UUID before profiling")
    got = _probe(python, source, environ, run, gpu)
    if got["device_uuid"].lower() != uuid.lower():
        raise BlockedError(f"PyTorch device 0 is {got['device_uuid']}, not the frozen {uuid}")
    _, name, driver, memory = query_gpu(uuid, run, gpu)
    if Path(got.get("policy_study") or "").resolve().parent != Path(source).resolve() / "policy_study":
        raise BlockedError("interpreter imports policy_study outside the source snapshot")
    if any(not got.get(k) for k in VERSIONS):
        raise BlockedError("runtime versions missing")
    if not any(got["python"] == v or got["python"].startswith(v + ".") for v in PYTHON_VERSIONS):
        raise BlockedError(f"Python {got['python']} is not one of {list(PYTHON_VERSIONS)}")
    affinity = got.get("cpu_affinity")
    if not isinstance(affinity, list) or len(affinity) != CPUS_PER_WORKER:
        raise BlockedError(f"CPU affinity {affinity!r} must be exactly {CPUS_PER_WORKER} CPUs (--cpu-bind=cores)")
    return {"gpu_uuid": uuid, "gpu_name": name, "driver": driver, "host": socket.gethostname(),
            "python": str(Path(python).absolute()), "runtime": {k: got[k] for k in VERSIONS},
            "cuda": got["cuda"], "cudnn": got["cudnn"], "cpu_affinity": affinity, "env": FIXED_ENV,
            "gpu_family": gpu["family"], "gpu_memory_mib": memory, "worker": worker}


def freeze_device(environ, uuid):
    """Children see only this UUID from now on; the Slurm value is kept in the allocation record."""
    if not NVIDIA_GPU_UUID_RE.fullmatch(uuid):
        raise BlockedError(f"not a GPU UUID: {uuid!r}")
    environ["CUDA_VISIBLE_DEVICES"] = uuid   # environ is os.environ in a real worker
    return uuid
