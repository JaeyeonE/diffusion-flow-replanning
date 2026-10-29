"""Policy adapters. Torch/robomimic are imported lazily so contracts stay NumPy-only."""
import copy
import json
import time

import numpy as np

from .contracts import Prediction, load_factory, sha256_file, validate_horizons


def eval_config_dict(config, sampler, steps, action_horizon):
    """Returns a modified deep copy of a robomimic diffusion_policy config dict.

    The training noise schedule (DDPM or DDIM block that was enabled at training)
    is copied into the evaluation sampler block. The input dict is not modified.
    """
    cfg = copy.deepcopy(config)
    algo = cfg["algo"]
    if algo["ddpm"]["enabled"] == algo["ddim"]["enabled"]:
        raise ValueError("checkpoint must enable exactly one of ddpm/ddim")
    trained = algo["ddpm"] if algo["ddpm"]["enabled"] else algo["ddim"]
    train_steps = int(trained["num_train_timesteps"])
    if not 1 <= steps <= train_steps:
        raise ValueError(f"K={steps} must be in [1, num_train_timesteps={train_steps}]")
    hz = algo["horizon"]
    validate_horizons(hz["observation_horizon"], hz["prediction_horizon"], action_horizon)
    hz["action_horizon"] = action_horizon

    if sampler == "ddpm":
        if not algo["ddpm"]["enabled"]:
            raise ValueError("ddpm sampler requires a DDPM-trained checkpoint")
        if steps != train_steps:
            raise ValueError("ddpm sampler runs the full chain; use ddim for K < num_train_timesteps")
        algo["ddpm"]["num_inference_timesteps"] = steps
    elif sampler == "ddim":
        schedule = {k: trained[k] for k in
                    ("num_train_timesteps", "beta_schedule", "clip_sample", "prediction_type")}
        algo["ddim"].update(schedule)
        algo["ddim"]["num_inference_timesteps"] = steps
        algo["ddim"]["enabled"] = True
        algo["ddpm"]["enabled"] = False
    else:
        raise ValueError(f"unknown sampler {sampler!r}")
    return cfg


def env_action_dim(action_keys, action_config, action_stats, model_ac_dim):
    """Action dimension after RolloutPolicy un-normalization and rot_6d conversion."""
    if action_stats is None:
        return int(model_ac_dim)
    dim = 0
    for k in action_keys:
        if action_config.get(k, {}).get("format") == "rot_6d":
            dim += 3
        else:
            dim += int(action_stats[k]["offset"].shape[-1])
    return dim


class DiffusionAdapter:
    """Official robomimic DiffusionPolicyUNet behind RolloutPolicy.

    The algo action queue has maxlen H and is filled with naction[To-1:To-1+H];
    predict() drains it H times so that only the first call runs inference.
    """

    def __init__(self, checkpoint, device, sampler, steps, action_horizon):
        import torch
        import robomimic.utils.file_utils as FileUtils

        self._torch = torch
        self.device = torch.device(device)
        # Checkpoints are trusted project artifacts. Map storage explicitly so a
        # checkpoint saved on cuda:1 cannot allocate outside the assigned GPU.
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if ckpt["algo_name"] != "diffusion_policy":
            raise ValueError(f"expected diffusion_policy checkpoint, got {ckpt['algo_name']}")
        # policy_from_checkpoint mutates normalization stats in place: work on a copy
        ckpt_eval = copy.deepcopy(ckpt)
        config = json.loads(ckpt["config"])
        ckpt_eval["config"] = json.dumps(eval_config_dict(config, sampler, steps, action_horizon))
        self.policy, _ = FileUtils.policy_from_checkpoint(device=self.device, ckpt_dict=ckpt_eval)
        self.algo = self.policy.policy
        gc = self.algo.global_config

        hz = gc.algo.horizon
        self.obs_horizon = int(hz.observation_horizon)
        self.prediction_horizon = int(hz.prediction_horizon)
        self.action_horizon = int(hz.action_horizon)
        self.obs_keys = list(gc.all_obs_keys)
        self.action_dim = env_action_dim(
            gc.train.action_keys, gc.train.action_config,
            self.policy.action_normalization_stats, ckpt["shape_metadata"]["ac_dim"])

        nets = self.algo.ema.averaged_model if self.algo.ema is not None else self.algo.nets
        self._calls = 0
        nets["policy"]["noise_pred_net"].register_forward_hook(self._count_forward)
        self.metadata = {
            "algo": "diffusion_policy",
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "sampler": sampler, "steps": steps, "action_horizon": self.action_horizon,
            "ema": self.algo.ema is not None,
            "train_seed": int(gc.train.seed),
            "env_metadata": ckpt["env_metadata"],
            "eval_algo_config": json.loads(ckpt_eval["config"])["algo"],
            "device": str(self.device), "dtype": "float32",
            "latency_scope": "observation_processing_sampling_and_action_conversion",
        }
        self.algo.noise_scheduler.set_timesteps(steps)
        self.metadata["sampler_grid"] = self.algo.noise_scheduler.timesteps.tolist()
        self.metadata["start_timestep"] = self.metadata["sampler_grid"][0]

    def _count_forward(self, module, inputs, output):
        self._calls += 1

    def _sync(self):
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)

    def reset(self, seed):
        self._torch.manual_seed(seed)
        self.policy.start_episode()

    def predict(self, history):
        queue = self.algo.action_queue
        if queue is None or len(queue) != 0:
            raise RuntimeError("action queue not empty before predict(); reset() missing?")
        obs = {k: history[k] for k in self.obs_keys}
        self._sync()
        self._calls = 0
        t0 = time.perf_counter()
        with self._torch.inference_mode():
            actions = [self.policy(obs)]
            nfe = self._calls
            for _ in range(self.action_horizon - 1):
                actions.append(self.policy(obs))
        self._sync()
        latency = time.perf_counter() - t0
        if self._calls != nfe or len(queue) != 0:
            raise RuntimeError("inference ran during queue drain or queue length != H")
        return Prediction(actions=np.stack(actions), nfe=nfe, latency_s=latency)


def build_adapter(checkpoint, device, sampler, steps, action_horizon, plugin=None):
    if plugin:
        factory = load_factory(plugin)
        adapter = factory(checkpoint=checkpoint, device=device, sampler=sampler,
                          steps=steps, action_horizon=action_horizon)
        adapter.metadata.setdefault("checkpoint_sha256", sha256_file(checkpoint))
        adapter.metadata.setdefault("plugin", plugin)
        return adapter
    return DiffusionAdapter(checkpoint, device, sampler, steps, action_horizon)
