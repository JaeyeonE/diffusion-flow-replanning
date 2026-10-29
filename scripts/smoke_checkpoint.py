"""Check official DiffusionPolicy checkpoints, EMA weights, and adapter outputs."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="0", MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID="0")  # before any torch import

import argparse
import copy
import gc
import hashlib
import json
import random
import re
import sys
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from policy_study import rollout  # noqa: E402
from policy_study.adapters import DiffusionAdapter, eval_config_dict  # noqa: E402
from policy_study.cli import runtime_metadata  # noqa: E402
from policy_study.contracts import sha256_file, to_jsonable  # noqa: E402

KIND = "random_initialization_smoke"
OBS_KEYS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]
SEED, TO, TP, H, AC_DIM, ATOL = 0, 2, 16, 8, 7, 1e-6


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out-dir", required=True, help="new directory; an existing one is never reused")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--obs-keys", nargs="+", default=OBS_KEYS)
    p.add_argument("--no-rollout", action="store_true")
    a = p.parse_args()
    if os.path.exists(a.out_dir):
        raise SystemExit(f"{a.out_dir} exists; choose a unique --out-dir")
    import h5py
    import torch
    from robomimic.utils import file_utils as FileUtils, obs_utils as ObsUtils, train_utils as TrainUtils
    from robomimic.algo import algo_factory
    from robomimic.config import config_factory
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"{a.device} requested but CUDA is unavailable; no CPU fallback")
    checks = {}

    def check(name, ok):
        checks[name] = bool(ok)

    def release():
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    config = config_factory("diffusion_policy")
    with config.unlocked():
        config.train.data = [{"path": os.path.abspath(a.dataset)}]
        config.train.seed, config.train.seq_length, config.train.frame_stack = SEED, TP, TO
        hz = config.algo.horizon
        hz.observation_horizon, hz.prediction_horizon, hz.action_horizon = TO, TP, H
        config.observation.modalities.obs.low_dim = list(a.obs_keys)
        for k in config.algo.optim_params:  # read by the cosine LR scheduler at construction (train.py sets these)
            config.algo.optim_params[k]["num_train_batches"] = 1
            config.algo.optim_params[k]["num_epochs"] = 1
    ObsUtils.initialize_obs_utils_with_config(config)
    env_meta = FileUtils.get_env_metadata_from_dataset(a.dataset)
    shape_meta = FileUtils.get_shape_metadata_from_dataset(
        config.train.data[0], config.train.action_keys, all_obs_keys=config.all_obs_keys)
    with h5py.File(a.dataset, "r") as f:  # same first demo as get_shape_metadata_from_dataset
        demo = f["data"][list(f["data"].keys())[0]]
        acts = demo["actions"][()]
        hist = {k: demo["obs"][k][:TO].astype(np.float64) for k in a.obs_keys}
        entry = {"id": "first_demo_initial_state", "states": demo["states"][0],
                 "model": to_jsonable(demo.attrs["model_file"]), "ep_meta": to_jsonable(demo.attrs.get("ep_meta"))}
    deltas = re.findall(r'"control_delta": (true|false)', json.dumps(env_meta["env_kwargs"].get("controller_configs")))
    check("action_keys_default", list(config.train.action_keys) == ["actions"])
    check("action_dim_7", shape_meta["ac_dim"] == AC_DIM and acts.ndim == 2 and acts.shape[1] == AC_DIM)
    check("action_delta_controller", deltas and all(d == "true" for d in deltas))
    check("actions_in_unit_range", np.all(np.abs(acts) <= 1.0))
    if not all(checks.values()):
        raise SystemExit(f"dataset action representation is not delta 7-D 'actions': {checks}")
    check("obs_shapes_match", list(shape_meta["all_shapes"]) == sorted(a.obs_keys) and all(
        hist[k].shape == (TO,) + tuple(shape_meta["all_shapes"][k]) for k in a.obs_keys))
    os.makedirs(a.out_dir)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    algo = algo_factory("diffusion_policy", config, shape_meta["all_shapes"], shape_meta["ac_dim"], device)
    unet = algo.nets["policy"]["noise_pred_net"]
    check("ema_enabled", algo.ema is not None)
    check("official_unet", type(unet).__name__ == "ConditionalUnet1D")
    with torch.no_grad():  # no gradient step: make nets != EMA so checks can tell which weights drive inference
        for prm in algo.nets.parameters():
            prm.add_(1e-2 * torch.randn_like(prm))
    model_info = {
        "algo_class": type(algo).__name__, "noise_pred_net_class": type(unet).__name__,
        "parameter_count": sum(x.numel() for x in algo.nets.parameters()),
        "noise_pred_net_parameter_count": sum(x.numel() for x in unet.parameters()),
        "config_sha256": hashlib.sha256(json.dumps(json.loads(config.dump()), sort_keys=True).encode()).hexdigest()}
    ckpt_path = os.path.join(a.out_dir, KIND + ".pth")
    TrainUtils.save_model(algo, config, env_meta, shape_meta, ckpt_path)
    mem = {g: {k: v.detach().cpu().clone() for k, v in algo.serialize()[g].items()} for g in ("nets", "ema")}
    del algo, unet
    release()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    check("ckpt_keys", {"model", "config", "algo_name", "shape_metadata", "env_metadata"} <= set(ck)
          and ck["algo_name"] == "diffusion_policy")
    check("ckpt_model_groups", {"nets", "optimizers", "lr_schedulers", "ema"} <= set(ck["model"]))
    check("ckpt_shape_metadata", ck["shape_metadata"]["ac_dim"] == AC_DIM
          and list(ck["shape_metadata"]["all_shapes"]) == sorted(a.obs_keys))
    for g in ("nets", "ema"):
        sd = ck["model"][g]
        check(f"ckpt_{g}_equal_memory", sd is not None and set(sd) == set(mem[g])
              and all(torch.equal(sd[k], mem[g][k]) for k in mem[g]))
    check("ema_differs_from_nets", any(not torch.equal(mem["nets"][k], mem["ema"][k]) for k in mem["nets"]))
    del mem

    def official_chunk(ckpt_dict):  # official RolloutPolicy, same seed/reset order as DiffusionAdapter
        policy, _ = FileUtils.policy_from_checkpoint(device=device, ckpt_dict=ckpt_dict)
        torch.manual_seed(SEED)
        policy.start_episode()
        with torch.inference_mode():
            return np.stack([policy(dict(hist)) for _ in range(H)])
    ck4 = copy.deepcopy(ck)
    ck4["config"] = json.dumps(eval_config_dict(json.loads(ck["config"]), "ddim", 4, H))
    ref = official_chunk(copy.deepcopy(ck4))
    release()
    ck4["model"]["ema"] = ck4["model"]["nets"]  # ablation: EMA slot holds the (different) raw nets
    ref_nets = official_chunk(ck4)
    del ck, ck4
    release()
    sampling, rec = {}, None
    for k in (4, 1):
        adapter = DiffusionAdapter(ckpt_path, a.device, "ddim", k, H)
        adapter.reset(SEED)
        p1 = adapter.predict(hist)
        adapter.reset(SEED)
        p2 = adapter.predict(hist)
        grid = adapter.metadata["sampler_grid"]
        sampling[f"K{k}"] = {"nfe": [p1.nfe, p2.nfe], "grid": grid, "shape": list(p1.actions.shape),
                             "reset_repeat_max_abs_diff": float(np.abs(p1.actions - p2.actions).max())}
        check(f"K{k}_nfe", p1.nfe == p2.nfe == k)
        check(f"K{k}_grid", len(grid) == k and all(x > y for x, y in zip(grid, grid[1:])))
        check(f"K{k}_shape", p1.actions.shape == (H, AC_DIM))
        check(f"K{k}_finite", np.all(np.isfinite(p1.actions)) and np.all(np.isfinite(p2.actions)))
        check(f"K{k}_reset_repeat_allclose", np.allclose(p1.actions, p2.actions, rtol=0, atol=ATOL))
        check(f"K{k}_adapter_uses_ema", adapter.metadata["ema"])
        if k == 4:
            sampling["K4"]["max_abs_diff_vs_official"] = float(np.abs(p1.actions - ref).max())
            sampling["K4"]["max_abs_diff_ema_vs_nets"] = float(np.abs(ref - ref_nets).max())
            check("K4_matches_official_policy_from_checkpoint", np.allclose(p1.actions, ref, rtol=0, atol=ATOL))
            check("K4_ema_weights_drive_output", not np.allclose(ref, ref_nets, rtol=0, atol=ATOL))
            if not a.no_rollout:
                rec = rollout.run_episode(lambda: rollout.make_robosuite_env(env_meta), adapter, entry, 2, SEED, H)
                rec.update(label="function_smoke", success_interpretation="none: random weights")
                check("rollout_function_smoke", rec["status"] == "ok" and rec["nfe_per_call"] == [4])
        del adapter
        release()
    out = {"kind": KIND, "pass": all(checks.values()), "checks": checks, "sampling": sampling,
           "checkpoint": os.path.abspath(ckpt_path), "checkpoint_sha256": sha256_file(ckpt_path), **model_info,
           "dataset": os.path.abspath(a.dataset), "dataset_sha256": sha256_file(a.dataset), "obs_keys": a.obs_keys,
           "horizons": {"observation": TO, "prediction": TP, "action": H, "seq_length": TP, "frame_stack": TO},
           "seed": SEED, "device": a.device, "atol": ATOL, "rollout": rec, "runtime": runtime_metadata()}
    with open(os.path.join(a.out_dir, KIND + ".json"), "x") as f:
        json.dump(to_jsonable(out), f, indent=2)
    print(json.dumps({"pass": out["pass"], "checks": checks}, indent=2))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
