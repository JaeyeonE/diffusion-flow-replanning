"""Copy a trained robomimic checkpoint into a handoff directory and write its JSON files.

Writes checkpoint.pth, config.json (= ckpt["config"]), normalization.json and
metadata.json as described in templates/handoff/README.md. An existing
checkpoint.pth must be identical to --checkpoint; JSON files are never
overwritten. code_commit is HEAD and requires policy_models/ and scripts/
to be committed, so the recorded commit is the code that produced the files.
example_input.npz / example_output.npz come from docs/policy_inference.md.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from policy_study.tasks import TASKS, validate_dataset  # noqa: E402
from policy_study.contracts import sha256_file
from policy_study.handoff import validate_checkpoint  # noqa: E402

ALGO_NAMES = {"diffusion": "diffusion_policy", "flow": "flow_policy"}
SAMPLERS = {"diffusion": "ddim", "flow": "euler"}


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def write_json(path, obj):
    with open(path, "x") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=TASKS, default="can")
    p.add_argument("--method", required=True, choices=ALGO_NAMES)
    p.add_argument("--checkpoint", required=True, help="robomimic checkpoint, e.g. runs/train/.../last.pth")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out-dir", required=True, help="checkpoints/can/{method}_seed{N}")
    p.add_argument("--selected-by", required=True, help="how this checkpoint was chosen, e.g. 'last epoch'")
    p.add_argument("--example-device", default="cuda:0")
    a = p.parse_args(argv)

    if git("status", "--porcelain", "--", "policy_models", "policy_study", "scripts"):
        raise SystemExit("error: commit policy_models/, policy_study/ and scripts/ first; code_commit must name the code used")
    import torch
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    if ckpt["algo_name"] != ALGO_NAMES[a.method]:
        raise SystemExit(f"error: expected {ALGO_NAMES[a.method]}, got {ckpt['algo_name']}")
    if ckpt["model"].get("ema") is None:
        raise SystemExit("error: checkpoint has no EMA weights")
    task = TASKS[a.task]
    validate_dataset(a.dataset, task)
    config, _, _, _ = validate_checkpoint(ckpt, a.method, 8)
    if ckpt["env_metadata"]["env_name"] != task.env_name:
        raise SystemExit("error: checkpoint task differs from --task")
    stats = ckpt["action_normalization_stats"]["actions"]

    normalization = {
        "hdf5_normalize_obs": config["train"]["hdf5_normalize_obs"],
        "actions": {k: np.asarray(stats[k], dtype=np.float32).tolist() for k in ("scale", "offset")},
    }
    metadata = {
        "task": a.task,
        "method": a.method,
        "train_seed": config["train"]["seed"],
        "checkpoint_sha256": sha256_file(a.checkpoint),
        "global_step": ckpt["variable_state"]["epoch"] * config["experiment"]["epoch_every_n_steps"],
        "selected_by": a.selected_by,
        "dataset_sha256": sha256_file(a.dataset),
        "code_commit": git("rev-parse", "HEAD"),
        "robomimic_commit": git("rev-parse", "HEAD", cwd=os.path.join(ROOT, "vendor", "robomimic")),
        "torch_version": torch.__version__,
        "obs_keys": list(task.obs_dims),
        "action_dim": task.action_dim,
        "example": {"steps": 4, "sampler": SAMPLERS[a.method], "device": a.example_device, "dtype": "float32"},
    }

    # everything is computed before the first write, so a failure leaves no partial handoff
    os.makedirs(a.out_dir, exist_ok=True)
    dst = os.path.join(a.out_dir, "checkpoint.pth")
    if not os.path.exists(dst):
        shutil.copyfile(a.checkpoint, dst)
    elif sha256_file(dst) != metadata["checkpoint_sha256"]:
        raise SystemExit(f"error: {dst} exists and differs from {a.checkpoint}")
    write_json(os.path.join(a.out_dir, "config.json"), config)
    write_json(os.path.join(a.out_dir, "normalization.json"), normalization)
    write_json(os.path.join(a.out_dir, "metadata.json"), metadata)
    print(f"wrote {a.out_dir}: checkpoint.pth config.json normalization.json metadata.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
