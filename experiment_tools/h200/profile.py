"""Physical GPU, runtime and CPU affinity profile of the H200 pod.

The profile is captured from the actual allocated GPU UUID and the launch interpreter, not the
image tag, and is frozen into the plan; both H values must run under it.
"""
import json
import os
from pathlib import Path
import socket
import subprocess

from ..common import BlockedError
from ..design import FIXED_ENV
from ..evaluation import RUNTIME_KEYS, runtime_probe

VERSIONS = RUNTIME_KEYS + ("h5py",)
TORCH_PROBE = '''
import torch
v.update(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
         visible_devices=torch.cuda.device_count())
v['device_name'] = torch.cuda.get_device_name(0) if torch.cuda.device_count() == 1 else None
print(json.dumps(v))
'''
PROFILE_PROBE = runtime_probe(VERSIONS[2:], TORCH_PROBE)


def capture_profile(python, source):
    """Probe the interpreter and actual UUID selected for this pod, not its image tag."""
    env = dict(os.environ, **FIXED_ENV)
    uuid = env.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid:
        raise BlockedError("set CUDA_VISIBLE_DEVICES to the allocated H200 UUID")
    r = subprocess.run(["nvidia-smi", "-i", uuid,
                        "--query-gpu=uuid,name,driver_version", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True, timeout=30)
    rows = [line.split(", ") for line in r.stdout.strip().splitlines()]
    if len(rows) != 1 or len(rows[0]) != 3 or rows[0][0] != uuid or "H200" not in rows[0][1]:
        raise BlockedError("expected exactly the allocated H200 GPU")
    r = subprocess.run([python, "-B", "-c", PROFILE_PROBE], cwd=source, env=env,
                       capture_output=True, text=True, check=True, timeout=300)
    got = json.loads(r.stdout.strip().splitlines()[-1])
    if got.get("visible_devices") != 1 or "H200" not in (got.get("device_name") or ""):
        raise BlockedError("PyTorch must see exactly one H200")
    if Path(got.get("policy_study") or "").resolve().parent != Path(source).resolve() / "policy_study":
        raise BlockedError("interpreter imports policy_study outside the source snapshot")
    if any(not got.get(k) for k in VERSIONS) or not got.get("cpu_affinity"):
        raise BlockedError("runtime versions or CPU affinity missing")
    return {"gpu_uuid": uuid, "gpu_name": rows[0][1], "driver": rows[0][2],
            "host": socket.gethostname(), "python": str(Path(python).absolute()),
            "runtime": {k: got[k] for k in VERSIONS}, "cuda": got["cuda"], "cudnn": got["cudnn"],
            "cpu_affinity": got["cpu_affinity"], "env": FIXED_ENV}
