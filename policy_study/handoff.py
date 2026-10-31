"""Evaluation adapter around dvkim's policy_models.{diffusion,flow} handoff functions.

CLI plugins: ``policy_study.handoff:diffusion_factory`` and ``policy_study.handoff:flow_factory``.
Both call ``load_policy`` and ``generate_actions`` unchanged. The adapter owns what
policy_models leaves out: explicit initial noise from a generator seeded by
reset(seed), selecting index 1..H of the (1, 16, 7) normalized chunk,
un-normalizing with the checkpoint action stats, NFE and latency measurement.

Supported checkpoints: registered robomimic PH low_dim tasks, raw observations (no obs
normalization), a single ``actions`` key with 7-D or 14-D axis-angle delta actions, and
action normalization null (identity stats) or min_max. Anything else is refused
when the adapter is built. Torch is imported lazily.
"""
import importlib
import json
import time

import numpy as np

from policy_models import ACTION_DIM, OBS_HORIZON, PREDICTION_HORIZON
from .tasks import task_from_env
from .contracts import Prediction, sha256_file, validate_horizons

ALGO_NAMES = {"diffusion": "diffusion_policy", "flow": "flow_policy"}
SAMPLERS = {"diffusion": "ddim", "flow": "euler"}
DIFFUSION_TRAIN_TIMESTEPS = 100  # DDIM grid starts at 99 for every K
ACTION_NORMALIZATIONS = (None, "min_max")
ACTION_FORMATS = (None, "rot_axis_angle")


def _positive_int(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def action_stats(ckpt, normalization, action_dim=ACTION_DIM):
    """(scale, offset) float64 (action_dim,) from ckpt["action_normalization_stats"]["actions"]."""
    stats = ckpt.get("action_normalization_stats")
    if not isinstance(stats, dict) or set(stats) != {"actions"}:
        raise ValueError(f"action_normalization_stats must hold exactly 'actions', got "
                         f"{None if stats is None else sorted(stats)}")
    out = []
    for field in ("scale", "offset"):
        if field not in stats["actions"]:
            raise ValueError(f"action_normalization_stats['actions'] missing {field!r}")
        a = np.asarray(stats["actions"][field], dtype=np.float64)
        if a.shape not in ((action_dim,), (1, action_dim)):
            raise ValueError(f"action {field} shape {a.shape} must be ({action_dim},) or (1, {action_dim})")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"action {field} contains non-finite values")
        out.append(a.reshape(action_dim))
    scale, offset = out
    if np.any(scale <= 0):
        raise ValueError(f"action scale must be positive, got {scale.tolist()}")
    if normalization is None and not (np.all(scale == 1) and np.all(offset == 0)):
        raise ValueError("config action normalization is null but checkpoint stats are not identity")
    return scale, offset


def validate_checkpoint(ckpt, method, action_horizon):
    """Checks algo, config, shape and env metadata; returns (config, scale, offset)."""
    if ckpt.get("algo_name") != ALGO_NAMES[method]:
        raise ValueError(f"expected {ALGO_NAMES[method]} checkpoint, got {ckpt.get('algo_name')!r}")
    if ckpt.get("model", {}).get("ema") is None:
        raise ValueError("checkpoint has no EMA weights (ckpt['model']['ema'] is None)")
    config = json.loads(ckpt["config"]) if isinstance(ckpt["config"], str) else ckpt["config"]
    if config.get("algo_name") != ckpt["algo_name"]:
        raise ValueError(f"config algo_name {config.get('algo_name')!r} != {ckpt['algo_name']!r}")
    algo, train = config["algo"], config["train"]
    hz = algo["horizon"]
    if (hz["observation_horizon"], hz["prediction_horizon"]) != (OBS_HORIZON, PREDICTION_HORIZON):
        raise ValueError(f"horizon (To, Tp)=({hz['observation_horizon']}, {hz['prediction_horizon']}) "
                         f"!= ({OBS_HORIZON}, {PREDICTION_HORIZON})")
    validate_horizons(hz["observation_horizon"], hz["prediction_horizon"], action_horizon)
    if (train["frame_stack"], train["seq_length"]) != (OBS_HORIZON, PREDICTION_HORIZON):
        raise ValueError("frame_stack/seq_length do not match the To=2, Tp=16 handoff")
    if not algo["ema"]["enabled"]:
        raise ValueError("config disables EMA")

    task = task_from_env(ckpt.get("env_metadata"))
    obs_dims, action_dim = task.obs_dims, task.action_dim

    # observations: raw low-dim values only
    if train.get("hdf5_normalize_obs") or ckpt.get("obs_normalization_stats") is not None:
        raise ValueError("observation normalization is not supported; raw observations are required")
    modalities = config["observation"]["modalities"]["obs"]
    if set(modalities.get("low_dim", [])) != set(obs_dims) or any(
            v for k, v in modalities.items() if k != "low_dim"):
        raise ValueError(f"observation modalities must be low_dim {sorted(obs_dims)} only, got {modalities}")
    shape_meta = ckpt["shape_metadata"]
    shapes = {k: [int(x) for x in v] for k, v in shape_meta["all_shapes"].items()}
    if shapes != {k: [d] for k, d in obs_dims.items()} or set(shape_meta["all_obs_keys"]) != set(obs_dims) \
            or shape_meta.get("use_images"):
        raise ValueError(f"shape_metadata observations {shapes} do not match {obs_dims}")

    # actions: one task-sized axis-angle action key
    if int(shape_meta["ac_dim"]) != action_dim:
        raise ValueError(f"ac_dim={shape_meta['ac_dim']} != {action_dim}")
    if list(train.get("action_keys", ["actions"])) != ["actions"]:
        raise ValueError(f"only action_keys ['actions'] is supported, got {train['action_keys']}")
    action_config = (train.get("action_config") or {}).get("actions") or {}
    if action_config.get("format") not in ACTION_FORMATS:
        raise ValueError(f"action format {action_config.get('format')!r} is not supported")
    normalization = action_config.get("normalization")
    if normalization not in ACTION_NORMALIZATIONS:
        raise ValueError(f"action normalization {normalization!r} is not supported")
    scale, offset = action_stats(ckpt, normalization, action_dim)

    if method == "diffusion":
        if algo["ddpm"]["enabled"] == algo["ddim"]["enabled"]:
            raise ValueError("diffusion checkpoint must enable exactly one of ddpm/ddim")
        trained = algo["ddpm"] if algo["ddpm"]["enabled"] else algo["ddim"]
        if int(trained["num_train_timesteps"]) != DIFFUSION_TRAIN_TIMESTEPS:
            raise ValueError(f"num_train_timesteps={trained['num_train_timesteps']} != {DIFFUSION_TRAIN_TIMESTEPS}")
        if trained["prediction_type"] != "epsilon":
            raise ValueError(f"only epsilon prediction is supported, got {trained['prediction_type']!r}")
    elif algo["ddpm"]["enabled"] or algo["ddim"]["enabled"]:
        raise ValueError("flow checkpoint must not enable a ddpm/ddim noise scheduler")
    return config, normalization, scale, offset


class HandoffAdapter:
    """PolicyAdapter over policy_models.<method>.load_policy / generate_actions.

    ``module`` defaults to ``policy_models.<method>``; tests may pass an object with
    the same functions (and ``ddim_edges`` / ``TIME_SCALE``).
    """
    obs_horizon = OBS_HORIZON
    prediction_horizon = PREDICTION_HORIZON
    action_dim = ACTION_DIM

    def __init__(self, method, checkpoint, device, sampler, steps, action_horizon, module=None):
        if method not in ALGO_NAMES:
            raise ValueError(f"method must be one of {sorted(ALGO_NAMES)}, got {method!r}")
        if sampler != SAMPLERS[method]:
            raise ValueError(f"{method} supports sampler {SAMPLERS[method]!r}, got {sampler!r}")
        steps = _positive_int("K (steps)", steps)
        action_horizon = _positive_int("H (action_horizon)", action_horizon)
        validate_horizons(OBS_HORIZON, PREDICTION_HORIZON, action_horizon)
        if method == "diffusion" and steps > DIFFUSION_TRAIN_TIMESTEPS:
            raise ValueError(f"K={steps} must be <= {DIFFUSION_TRAIN_TIMESTEPS} for diffusion")

        import torch
        self._torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(f"{device} requested but CUDA is unavailable")
        self._module = module if module is not None else importlib.import_module(f"policy_models.{method}")
        if getattr(self._module, "SAMPLER", sampler) != sampler:
            raise ValueError(f"policy_models.{method}.SAMPLER is {self._module.SAMPLER!r}, not {sampler!r}")

        # Checkpoints are trusted project artifacts; map to CPU so nothing lands on another GPU.
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config, normalization, self._scale, self._offset = validate_checkpoint(ckpt, method, action_horizon)
        self.method, self.sampler, self.steps, self.action_horizon = method, sampler, steps, action_horizon
        self.task = task_from_env(ckpt["env_metadata"])
        self.obs_dims = self.task.obs_dims
        self.action_dim = self.task.action_dim
        self.obs_keys = list(self.obs_dims)
        self._start = OBS_HORIZON - 1  # index 0 is the previous control step

        self.policy = self._module.load_policy(checkpoint, str(self.device))
        self.policy.eval()
        self._check_ema(ckpt["model"]["ema"])
        self._calls, self._time_inputs = 0, []
        self.policy["policy"]["noise_pred_net"].register_forward_hook(self._count_forward)
        self._generator = torch.Generator(device=self.device)
        self._seeded = False

        self.metadata = {
            "task": self.task.name, "method": method, "algo_name": ckpt["algo_name"],
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
            "train_seed": int(config["train"]["seed"]), "env_metadata": ckpt["env_metadata"],
            "sampler": sampler, "steps": steps, "action_horizon": action_horizon,
            "prediction_slice": [self._start, self._start + action_horizon],
            "ema": True, "ema_check": "load_policy state_dict == ckpt['model']['ema']",
            "device": str(self.device), "dtype": "float32",
            "obs_normalization": None,
            "action_normalization": {"mode": normalization, "scale": self._scale.tolist(),
                                     "offset": self._offset.tolist(),
                                     "inverse": "raw = normalized * scale + offset"},
            "initial_noise": f"torch.randn((1, 16, {self.action_dim}), float32) from torch.Generator(device) seeded by reset(seed)",
            "nfe_source": "forward hook on policy['policy']['noise_pred_net']",
            "latency_scope": "observation_processing_sampling_and_action_conversion",
        }
        self.metadata.update(self._grid(config))
        del ckpt

    def _grid(self, config):
        """Network time inputs per call; predict() checks them against the hook."""
        if self.method == "diffusion":
            algo = config["algo"]
            trained = algo["ddpm"] if algo["ddpm"]["enabled"] else algo["ddim"]
            edges = np.asarray(self._module.ddim_edges(self.steps, int(trained["num_train_timesteps"])))
            self._expected_inputs = edges[:-1].astype(np.float64)
            return {"sampler_grid": edges[:-1].tolist(), "start_timestep": int(edges[0]),
                    "timestep_edges": edges.tolist(),
                    "noise_schedule": {k: trained[k] for k in
                                       ("num_train_timesteps", "beta_schedule", "clip_sample", "prediction_type")}}
        time_scale = float(self._module.TIME_SCALE)
        u = [i / self.steps for i in range(self.steps)]
        self._expected_inputs = time_scale * np.asarray(u, dtype=np.float64)
        return {"sampler_grid": u, "u_edges": [i / self.steps for i in range(self.steps + 1)],
                "time_scale": time_scale, "time_inputs": self._expected_inputs.tolist(),
                "start_timestep": 0.0}

    def _check_ema(self, ema_state):
        torch = self._torch
        if any(m.training for m in self.policy.modules()):
            raise RuntimeError("policy is not in eval mode")
        loaded = self.policy.state_dict()
        if set(loaded) != set(ema_state) or any(
                not torch.equal(loaded[k].detach().cpu(), torch.as_tensor(v).cpu()) for k, v in ema_state.items()):
            raise ValueError("load_policy did not return the checkpoint EMA weights")

    def _count_forward(self, module, inputs, output):
        self._calls += 1
        # keep the tensor; reading it here would add a device sync inside the timed region
        self._time_inputs.append(inputs[1] if len(inputs) > 1 else None)

    def _sync(self):
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)

    def reset(self, seed):
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError(f"seed must be a nonnegative integer, got {seed!r}")
        self._generator.manual_seed(int(seed))
        self._seeded = True

    def _observations(self, history):
        obs = {}
        for k, d in self.obs_dims.items():
            if k not in history:
                raise KeyError(f"history missing key {k!r}")
            v = np.asarray(history[k])
            if v.shape != (OBS_HORIZON, d) or not np.issubdtype(v.dtype, np.number) or not np.all(np.isfinite(v)):
                raise ValueError(f"history {k!r} must be finite numeric ({OBS_HORIZON}, {d}), got {v.dtype} {v.shape}")
            obs[k] = self._torch.from_numpy(v.astype(np.float32)[None]).to(self.device)
        return obs

    def _normalized(self, out):
        torch = self._torch
        if not isinstance(out, torch.Tensor) or out.dtype != torch.float32:
            raise TypeError(f"generate_actions must return torch.float32, got "
                            f"{getattr(out, 'dtype', type(out).__name__)}")
        if tuple(out.shape) != (1, PREDICTION_HORIZON, self.action_dim):
            raise ValueError(f"generate_actions shape {tuple(out.shape)} != (1, {PREDICTION_HORIZON}, {self.action_dim})")
        a = out.detach().cpu().numpy()
        if not np.all(np.isfinite(a)):
            raise ValueError("generate_actions returned non-finite values")
        if np.abs(a).max() > 1.0:
            raise ValueError(f"generate_actions output outside [-1, 1] (max |a| = {np.abs(a).max():.6g})")
        return a

    def _check_calls(self, nfe):
        if nfe != self.steps:
            raise RuntimeError(f"measured NFE {nfe} != K={self.steps}")
        if any(t is None for t in self._time_inputs):
            raise RuntimeError("noise_pred_net was called without a positional time input")
        with self._torch.inference_mode():
            seen = np.stack([t.reshape(-1).double().cpu().numpy() for t in self._time_inputs])
        if not np.allclose(seen, self._expected_inputs[:, None], rtol=0, atol=1e-4):
            raise RuntimeError(f"network time inputs {seen[:, 0].tolist()} != sampler_grid "
                               f"{self._expected_inputs.tolist()}")

    def predict(self, history):
        if not self._seeded:
            raise RuntimeError("predict() before reset(seed)")
        torch = self._torch
        self._sync()
        self._calls, self._time_inputs = 0, []
        t0 = time.perf_counter()
        with torch.inference_mode():
            obs = self._observations(history)
            noise = torch.randn((1, PREDICTION_HORIZON, self.action_dim), generator=self._generator,
                                device=self.device, dtype=torch.float32)
            out = self._module.generate_actions(self.policy, obs, initial_noise=noise,
                                                steps=self.steps, sampler=self.sampler)
            normalized = self._normalized(out)
            chunk = normalized[0, self._start:self._start + self.action_horizon].astype(np.float64)
            actions = chunk * self._scale + self._offset
        self._sync()
        latency = time.perf_counter() - t0
        nfe = self._calls
        self._check_calls(nfe)
        return Prediction(actions=actions, nfe=nfe, latency_s=latency)


def diffusion_factory(checkpoint, device, sampler, steps, action_horizon):
    return HandoffAdapter("diffusion", checkpoint, device, sampler, steps, action_horizon)


def flow_factory(checkpoint, device, sampler, steps, action_horizon):
    return HandoffAdapter("flow", checkpoint, device, sampler, steps, action_horizon)
