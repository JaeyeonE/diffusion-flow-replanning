"""Command line entry points: inspect, smoke, make-bank, evaluate, summarize, compare."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

import numpy as np

from . import metrics, rollout
from .contracts import check_env_compat, sha256_file, to_jsonable


def _demo_keys(data):
    return sorted(data.keys(), key=lambda s: int(s.split("_")[-1]))


def _dump(obj, out=None):
    text = json.dumps(to_jsonable(obj), indent=2)
    if out:
        with open(out, "w") as f:
            f.write(text + "\n")
    print(text)


def cmd_inspect(a):
    import h5py
    with h5py.File(a.dataset, "r") as f:
        data = f["data"]
        demos = _demo_keys(data)
        first = data[demos[0]]
        masks = {k: sorted(to_jsonable(x) for x in f["mask"][k][()]) for k in f["mask"]} if "mask" in f else {}
        overlap = None
        if all(k in masks for k in a.disjoint):
            s0, s1 = (set(masks[k]) for k in a.disjoint)
            overlap = sorted(s0 & s1)
        info = {
            "dataset": os.path.abspath(a.dataset), "sha256": sha256_file(a.dataset),
            "env_args": json.loads(data.attrs["env_args"]), "n_demos": len(demos),
            "total_samples": int(sum(data[d].attrs["num_samples"] for d in demos)),
            "first_demo": {
                "name": demos[0], "num_samples": int(first.attrs["num_samples"]),
                "actions": list(first["actions"].shape), "states": list(first["states"].shape),
                "obs": {k: list(first["obs"][k].shape) for k in first["obs"]},
                "has_model_file": "model_file" in first.attrs, "has_ep_meta": "ep_meta" in first.attrs,
            },
            "masks": {k: len(v) for k, v in masks.items()},
            "disjoint_check": {"keys": a.disjoint, "overlap": overlap},
        }
    _dump(info, a.out)
    if overlap is None or overlap:
        print(f"mask disjoint check failed for {a.disjoint}: overlap={overlap}", file=sys.stderr)
        return 1
    return 0


def _numeric_obs(obs):
    return {k: np.asarray(v, dtype=np.float64) for k, v in obs.items()
            if np.asarray(v).ndim == 1 and np.issubdtype(np.asarray(v).dtype, np.number)}


def runtime_metadata():
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("numpy", "torch", "robomimic", "robosuite", "mujoco", "diffusers", "h5py"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    root = Path(__file__).resolve().parent.parent
    try:
        versions["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        versions["git_diff"] = subprocess.check_output(
            ["git", "diff", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        versions["git_commit"] = None
    versions["implementation_sha256"] = {p.name: sha256_file(p) for p in (root / "policy_study").glob("*.py")}
    return versions


def _state_hash(entry):
    return hashlib.sha256(np.asarray(entry["states"], dtype=np.float64).tobytes()).hexdigest()


def cmd_smoke(a):
    """Replay the first demo twice in fresh envs from its initial state; compare state + obs."""
    import h5py
    import robomimic.utils.file_utils as FileUtils
    env_meta = FileUtils.get_env_metadata_from_dataset(a.dataset)
    with h5py.File(a.dataset, "r") as f:
        demo = f["data"][_demo_keys(f["data"])[0]]
        states, actions = demo["states"][()], demo["actions"][()]
        init = {"states": states[0], "model": to_jsonable(demo.attrs["model_file"])}
        if demo.attrs.get("ep_meta") is not None:
            init["ep_meta"] = to_jsonable(demo.attrs["ep_meta"])
    n = len(actions) if a.steps is None else min(a.steps, len(actions))
    if n < 1 or a.tol < 0:
        raise ValueError("positive smoke steps and nonnegative tolerance required")

    def replay(video):
        np.random.seed(a.seed)
        random.seed(a.seed)
        env = rollout.make_robosuite_env(env_meta, render_offscreen=a.video is not None)
        traj_s, traj_o, frames = [], [], []
        success = False
        try:
            obs = env.reset_to(init)
            for t in range(n + 1):
                if t > 0:
                    obs, _, _, _ = env.step(actions[t - 1])
                traj_s.append(env.get_state()["states"])
                traj_o.append(_numeric_obs(obs))
                success = success or bool(env.is_success()["task"])
                if video:
                    frames.append(rollout.render_cameras(env))
        finally:
            rollout.close_env(env)
        return np.asarray(traj_s), traj_o, frames, success

    s1, o1, frames, success1 = replay(video=a.video is not None)
    s2, o2, _, success2 = replay(video=False)
    obs_err = {k: float(max(np.abs(x[k] - y[k]).max() for x, y in zip(o1, o2))) for k in o1[0]}
    m = min(len(s1), len(states))
    result = {
        "dataset_sha256": sha256_file(a.dataset), "steps": n, "tolerance": a.tol,
        "state_max_err": float(np.abs(s1 - s2).max()),
        "obs_max_err": obs_err,
        "demo_success_replay1": success1, "demo_success_replay2": success2,
        "env_metadata": env_meta, "runtime": runtime_metadata(), "seed": a.seed,
        # informational: replay vs recorded states (open-loop drift is expected)
        "state_vs_dataset_max_err": float(np.abs(s1[:m] - states[:m]).max())
        if s1.shape[1] == states.shape[1] else None,
    }
    result["pass"] = result["state_max_err"] <= a.tol and all(v <= a.tol for v in obs_err.values())
    if a.video:
        rollout.write_video(a.video, frames, rollout.control_freq(env_meta))
        result["video"] = a.video
    _dump(result, a.out)
    return 0 if result["pass"] else 1


def cmd_make_bank(a):
    import robomimic.utils.file_utils as FileUtils
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; refusing to overwrite a bank")
    env_meta = FileUtils.get_env_metadata_from_dataset(a.dataset)
    bank = rollout.make_bank(lambda: rollout.make_robosuite_env(env_meta), env_meta,
                             a.count, a.seed, a.split)
    bank["dataset_sha256"] = sha256_file(a.dataset)
    bank["runtime"] = runtime_metadata()
    if a.exclude_bank:
        other = rollout.load_bank(a.exclude_bank)
        overlap = {_state_hash(e) for e in bank["entries"]} & {_state_hash(e) for e in other["entries"]}
        if overlap:
            raise ValueError(f"new bank overlaps {len(overlap)} physical states with {a.exclude_bank}")
        bank["excluded_bank_sha256"] = sha256_file(a.exclude_bank)
    with open(a.out, "w") as f:
        json.dump(bank, f)
    print(f"wrote {len(bank['entries'])} {a.split} states to {a.out}")
    return 0


def evaluation_horizon(env_metadata, requested=None):
    """Known tasks use their benchmark horizon; external plugins keep 400 by default."""
    if requested is not None:
        return requested
    from .tasks import task_from_env
    try:
        return task_from_env(env_metadata).episode_horizon
    except ValueError:
        return 400


def cmd_evaluate(a):
    from .adapters import build_adapter
    bank = rollout.load_bank(a.bank)
    a.horizon = evaluation_horizon(bank["env_metadata"], a.horizon)
    if a.device not in ("cpu", "cuda", "cuda:0"):
        raise ValueError(
            f"unsupported --device {a.device!r}; use cpu, cuda or cuda:0 (the first GPU visible "
            "through CUDA_VISIBLE_DEVICES). Select the physical GPU with CUDA_VISIBLE_DEVICES, "
            "e.g. CUDA_VISIBLE_DEVICES=1, not with --device")
    meta_path = a.out + ".meta.json"
    if os.path.exists(a.out) or os.path.exists(meta_path):
        raise FileExistsError("output or metadata file already exists; choose a new --out")
    adapter = build_adapter(a.checkpoint, a.device, a.sampler, a.steps, a.action_horizon, a.plugin)
    check_env_compat(adapter.metadata["env_metadata"], bank["env_metadata"])
    train_seed = adapter.metadata["train_seed"]
    if a.train_seed is not None and a.train_seed != train_seed:
        raise SystemExit(f"--train-seed {a.train_seed} != checkpoint train seed {train_seed}")
    run_config = {
        "method": a.method or ("diffusion" if not a.plugin else a.plugin),
        "sampler": a.sampler, "steps": a.steps, "action_horizon": a.action_horizon,
        "train_seed": train_seed, "checkpoint": os.path.abspath(a.checkpoint),
        "checkpoint_sha256": adapter.metadata["checkpoint_sha256"], "plugin": a.plugin,
        "bank": os.path.abspath(a.bank), "bank_sha256": sha256_file(a.bank),
        "horizon": a.horizon, "device": a.device, "base_seed": a.base_seed,
    }
    env_meta = bank["env_metadata"]
    manifest = {"run_config": run_config, "adapter_metadata": adapter.metadata,
                "env_metadata": env_meta, "runtime": runtime_metadata(), "status": "started"}
    with open(meta_path, "x") as f:
        json.dump(to_jsonable(manifest), f, indent=2)
    records = rollout.evaluate(
        lambda: rollout.make_robosuite_env(env_meta, render_offscreen=a.video_dir is not None),
        adapter, bank, a.out, a.horizon, a.action_horizon, run_config, base_seed=a.base_seed,
        video_dir=a.video_dir, artifact_dir=a.artifact_dir, warmup_calls=a.warmup_calls)
    summary = rollout.summarize(records)
    manifest.update(summary=summary, status="complete" if summary["comparison_complete"] else "incomplete")
    with open(meta_path, "w") as f:
        json.dump(to_jsonable(manifest), f, indent=2)
    _dump({"run_config": run_config, "adapter_metadata": {k: v for k, v in adapter.metadata.items()
                                                          if k != "env_metadata"}, "summary": summary})
    return 0 if summary["comparison_complete"] else 2


def cmd_summarize(a):
    records = [r for p in a.records for r in metrics.load_jsonl(p)]
    _dump(metrics.group_summary(records), a.out)
    return 0


def cmd_compare(a):
    _dump(metrics.paired_success_difference(metrics.load_jsonl(a.a), metrics.load_jsonl(a.b),
                                            n_boot=a.n_boot, seed=a.seed), a.out)
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="policy-study")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("inspect", help="hdf5 metadata, shapes, checksum, mask disjointness")
    s.add_argument("--dataset", required=True)
    s.add_argument("--disjoint", nargs=2, default=["train", "valid"])
    s.add_argument("--out")
    s.set_defaults(fn=cmd_inspect)

    s = sub.add_parser("smoke", help="replay first demo twice in fresh envs")
    s.add_argument("--dataset", required=True)
    s.add_argument("--steps", type=int)
    s.add_argument("--tol", type=float, default=1e-8)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--video")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_smoke)

    s = sub.add_parser("make-bank", help="initial states from env.reset random scenes")
    s.add_argument("--dataset", required=True, help="source of env metadata only")
    s.add_argument("--count", type=int, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--split", choices=rollout.SPLITS, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--exclude-bank", help="reject physical states shared with this validation/test bank")
    s.set_defaults(fn=cmd_make_bank)

    s = sub.add_parser("evaluate", help="roll out a trained checkpoint on a bank")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--bank", required=True)
    s.add_argument("--sampler", required=True,
                   help="ddpm/ddim for the built-in diffusion adapter; plugins validate their own")
    s.add_argument("--steps", type=int, required=True, help="K, sampler steps")
    s.add_argument("--action-horizon", type=int, required=True, help="H, executed actions per call")
    s.add_argument("--plugin", help="module:factory for non-diffusion adapters (Flow)")
    s.add_argument("--method", help="label stored in records")
    s.add_argument("--train-seed", type=int, help="assert checkpoint training seed")
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--horizon", type=int, help="max control steps; default: task horizon (400 or 700), unknown tasks 400")
    s.add_argument("--base-seed", type=int, default=0)
    s.add_argument("--warmup-calls", type=int, default=1)
    s.add_argument("--video-dir", help="enables video; marks timing not comparable")
    s.add_argument("--artifact-dir", help="per-episode actions/states npz")
    s.add_argument("--out", required=True, help="new episode JSONL; existing output is never appended")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("summarize", help="per-training-seed success, NFE, latency")
    s.add_argument("records", nargs="+")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_summarize)

    s = sub.add_parser("compare", help="paired bootstrap success difference A - B")
    s.add_argument("--a", required=True)
    s.add_argument("--b", required=True)
    s.add_argument("--n-boot", type=int, default=10000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_compare)
    return p


def main(argv=None):
    # Respect an explicit GPU assignment (index, UUID, or "" for CPU-only); default to GPU 0
    # only when unset. --device cuda:0 then means the first *visible* GPU.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
