"""Generate normalized action chunks from a fixed example input.

Loads EMA weights with policy_models.<method>.load_policy, runs generate_actions
on raw observations and explicit initial noise from an NPZ, checks both sides
of the call and writes ``actions_normalized``. With --reference the result must
match an earlier output before anything is written.

Input NPZ: object (B, 2, 14), robot0_eef_pos (B, 2, 3), robot0_eef_quat (B, 2, 4),
robot0_gripper_qpos (B, 2, 2), initial_noise (B, 16, 7).
"""
import argparse
import importlib
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from policy_models import ACTION_DIM, OBS_DIMS, OBS_HORIZON, PREDICTION_HORIZON  # noqa: E402

from policy_study.tasks import TASKS

METHODS = ("diffusion", "flow")
NOISE_KEY = "initial_noise"
OUTPUT_KEY = "actions_normalized"
RTOL, ATOL = 1e-4, 1e-4  # float32 across devices; same-device reruns should match far tighter


def check_array(name, a, batch, tail):
    """Checks floating dtype, shape (batch, *tail) and finiteness. batch=None accepts any B >= 1."""
    expected = ("B" if batch is None else batch,) + tail
    if a.ndim != 1 + len(tail) or a.shape[1:] != tail or a.shape[0] < 1 \
            or (batch is not None and a.shape[0] != batch):
        raise ValueError(f"{name}: expected shape {expected}, got {a.shape}")
    if a.dtype != np.float32:
        raise ValueError(f"{name}: expected float32, got {a.dtype}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: contains non-finite values")


def load_npz(path):
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise ValueError(f"{path}: expected an NPZ archive")
    with data:
        return {k: data[k] for k in data.files}


def read_input(path, task=TASKS["can"]):
    arrays = load_npz(path)
    expected = set(task.obs_dims) | {NOISE_KEY}
    missing, extra = sorted(expected - set(arrays)), sorted(set(arrays) - expected)
    if missing or extra:
        raise ValueError(f"{path}: missing keys {missing}, unexpected keys {extra}")
    check_array(NOISE_KEY, arrays[NOISE_KEY], None, (PREDICTION_HORIZON, task.action_dim))
    batch = arrays[NOISE_KEY].shape[0]
    for k, d in task.obs_dims.items():
        check_array(k, arrays[k], batch, (OBS_HORIZON, d))
    return arrays, batch


def read_reference(path, batch, task=TASKS["can"]):
    arrays = load_npz(path)
    if OUTPUT_KEY not in arrays:
        raise ValueError(f"{path}: missing key {OUTPUT_KEY!r}")
    ref = arrays[OUTPUT_KEY]
    check_array(f"reference {OUTPUT_KEY}", ref, batch, (PREDICTION_HORIZON, task.action_dim))
    return ref


def check_output(torch, actions, batch, task=TASKS["can"]):
    if not isinstance(actions, torch.Tensor):
        raise TypeError(f"expected torch.Tensor, got {type(actions).__name__}")
    if actions.dtype != torch.float32:
        raise TypeError(f"expected torch.float32, got {actions.dtype}")
    a = actions.detach().cpu().numpy()
    check_array(OUTPUT_KEY, a, batch, (PREDICTION_HORIZON, task.action_dim))
    if np.abs(a).max() > 1.0:
        raise ValueError(f"values outside [-1, 1] (max |a| = {np.abs(a).max():.6g}); clip in generate_actions")
    return a


def call(module, name, *args, **kwargs):
    try:
        return getattr(module, name)(*args, **kwargs)
    except NotImplementedError as e:
        path = module.__name__.replace(".", "/") + ".py"
        raise SystemExit(f"error: {path}: {name}() is not implemented yet ({e}). "
                         f"Fill its TODO following docs/policy_inference.md. No output was written.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=TASKS, default="can")
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--checkpoint", required=True, help="checkpoint.pth with EMA weights")
    p.add_argument("--input", required=True, help="example_input.npz")
    p.add_argument("--output", required=True, help=f"new NPZ with {OUTPUT_KEY} (B, 16, 7); never overwritten")
    p.add_argument("--steps", type=int, default=4, help="sampler steps K (default: 4)")
    p.add_argument("--device", default="cpu", help="torch device (default: cpu)")
    p.add_argument("--reference", help=f"earlier output NPZ; must match with rtol={RTOL}, atol={ATOL}")
    a = p.parse_args(argv)
    task = TASKS[a.task]
    if a.steps < 1:
        p.error("--steps must be >= 1")
    if os.path.exists(a.output):
        p.error(f"{a.output} exists; choose a new --output")
    if not os.path.isfile(a.checkpoint):
        p.error(f"checkpoint not found: {a.checkpoint}")
    try:
        arrays, batch = read_input(a.input, task)
        reference = read_reference(a.reference, batch, task) if a.reference else None
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        raise SystemExit(f"error: {e}")

    try:
        import torch
    except ImportError:
        raise SystemExit("error: torch is not installed; activate the project environment "
                         "(docs/implementation.md#서버-설치)")
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"error: {a.device} requested but CUDA is unavailable; no CPU fallback")
    module = importlib.import_module(f"policy_models.{a.method}")
    observations = {k: torch.from_numpy(arrays[k].astype(np.float32)).to(device) for k in task.obs_dims}
    noise = torch.from_numpy(arrays[NOISE_KEY].astype(np.float32)).to(device)

    policy = call(module, "load_policy", a.checkpoint, a.device)
    if not isinstance(policy, torch.nn.Module):
        raise SystemExit(f"error: load_policy must return torch.nn.Module, got {type(policy).__name__}")
    policy.eval()
    with torch.inference_mode():
        actions = call(module, "generate_actions", policy, observations,
                       initial_noise=noise, steps=a.steps, sampler=module.SAMPLER)
    try:
        result = check_output(torch, actions, batch, task)
    except (TypeError, ValueError) as e:
        raise SystemExit(f"error: generate_actions output: {e}. No output was written.")

    if reference is not None:
        diff = float(np.abs(result - reference).max())
        if not np.allclose(result, reference, rtol=RTOL, atol=ATOL):
            raise SystemExit(f"error: output differs from {a.reference} (max |diff| = {diff:.3g}, "
                             f"rtol={RTOL}, atol={ATOL}). No output was written.")
        print(f"matches {a.reference}: max |diff| = {diff:.3g}")
    with open(a.output, "xb") as f:
        np.savez(f, **{OUTPUT_KEY: result})
    print(f"wrote {a.output}: {OUTPUT_KEY} {result.shape}, method={a.method}, "
          f"sampler={module.SAMPLER}, steps={a.steps}, device={a.device}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
