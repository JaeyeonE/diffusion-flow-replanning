"""Data contracts shared by the evaluator and policy adapters. NumPy only."""
import hashlib
import importlib
from dataclasses import dataclass
from typing import Any, Dict, List, Protocol, Sequence

import numpy as np

OBS_HORIZON = 2


class ObsHistory:
    """Per-key history of raw numeric observations, each of shape (D,).

    reset() fills all slots with the first observation; push() is called after
    every control step, so predict() always sees the latest K observations.
    """

    def __init__(self, keys: Sequence[str], k_obs: int = OBS_HORIZON):
        self.keys = list(keys)
        self.k_obs = k_obs
        self._frames: List[Dict[str, np.ndarray]] = []

    def _select(self, obs):
        out = {}
        for k in self.keys:
            if k not in obs:
                raise KeyError(f"observation missing key {k!r}")
            v = np.asarray(obs[k])
            if v.ndim != 1 or not np.issubdtype(v.dtype, np.number):
                raise ValueError(f"observation {k!r} must be numeric (D,), got {v.dtype} {v.shape}")
            if not np.all(np.isfinite(v)):
                raise ValueError(f"observation {k!r} contains non-finite values")
            out[k] = v.astype(np.float64, copy=True)
        return out

    def reset(self, obs):
        first = self._select(obs)
        self._frames = [first] * self.k_obs

    def push(self, obs):
        if not self._frames:
            raise RuntimeError("push() before reset()")
        self._frames = self._frames[1:] + [self._select(obs)]

    def array(self) -> Dict[str, np.ndarray]:
        """Returns {key: [K, D]} with the oldest observation first."""
        return {k: np.stack([f[k] for f in self._frames]) for k in self.keys}


@dataclass
class Prediction:
    actions: np.ndarray   # (H, env_action_dim), environment units, already executable
    nfe: int              # measured network evaluations for this call
    latency_s: float      # full generation wall time (device-synchronized)


class PolicyAdapter(Protocol):
    """Contract for Diffusion (built in) and Flow (jyheo plugin) adapters.

    Plugin entry point: ``module:factory`` with
    ``factory(checkpoint, device, sampler, steps, action_horizon) -> PolicyAdapter``.
    The adapter owns checkpoint loading, observation/action normalization and
    any rotation conversion; the evaluator never slices or rescales actions.
    """
    obs_keys: List[str]
    action_dim: int          # environment action dimension
    obs_horizon: int         # must equal OBS_HORIZON
    action_horizon: int      # H, executed actions per call
    prediction_horizon: int  # Tp, predicted actions (index 0 = previous step)
    metadata: Dict[str, Any] # must contain "train_seed" and "env_metadata"

    def reset(self, seed: int) -> None: ...
    def predict(self, history: Dict[str, np.ndarray]) -> Prediction: ...


def validate_horizons(obs_horizon, prediction_horizon, action_horizon):
    if obs_horizon != OBS_HORIZON:
        raise ValueError(f"obs_horizon must be {OBS_HORIZON}, got {obs_horizon}")
    max_h = prediction_horizon - obs_horizon + 1
    if not 1 <= action_horizon <= max_h:
        raise ValueError(f"H={action_horizon} must be in [1, Tp-To+1={max_h}]")


def validate_adapter(adapter, action_horizon, env_action_dim):
    validate_horizons(adapter.obs_horizon, adapter.prediction_horizon, adapter.action_horizon)
    if adapter.action_horizon != action_horizon:
        raise ValueError(f"adapter H={adapter.action_horizon} != requested H={action_horizon}")
    if adapter.action_dim != env_action_dim:
        raise ValueError(f"adapter action_dim={adapter.action_dim} != env {env_action_dim}")
    for field in ("train_seed", "env_metadata"):
        if field not in adapter.metadata:
            raise ValueError(f"adapter.metadata missing {field!r}")


def validate_prediction(pred, action_horizon, action_dim):
    if not isinstance(pred, Prediction):
        raise TypeError(f"predict() must return Prediction, got {type(pred).__name__}")
    a = np.asarray(pred.actions)
    if a.shape != (action_horizon, action_dim):
        raise ValueError(f"action chunk shape {a.shape} != {(action_horizon, action_dim)}")
    if not np.all(np.isfinite(a)):
        raise ValueError("action chunk contains non-finite values")
    if isinstance(pred.nfe, (bool, np.bool_)) or not isinstance(pred.nfe, (int, np.integer)) or pred.nfe < 1:
        raise ValueError(f"measured NFE must be a positive integer, got {pred.nfe}")
    if not np.isfinite(pred.latency_s) or pred.latency_s < 0:
        raise ValueError(f"generation latency must be finite and nonnegative, got {pred.latency_s}")
    return a


def check_env_compat(policy_meta, eval_meta):
    """Compare task, version and control semantics, allowing render-only changes."""
    for key in ("env_name", "type", "env_version"):
        if policy_meta.get(key) != eval_meta.get(key):
            raise ValueError(f"{key} differs between checkpoint and evaluation env metadata")
    p, e = policy_meta.get("env_kwargs", {}), eval_meta.get("env_kwargs", {})
    for key in ("robots", "controller_configs", "control_freq", "ignore_done", "horizon",
                "gripper_types", "robot_configs"):
        if p.get(key) != e.get(key):
            raise ValueError(f"{key} differs between checkpoint and evaluation env metadata")


def load_factory(spec: str):
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"plugin must be 'module:factory', got {spec!r}")
    return getattr(importlib.import_module(module_name), attr)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, bytes):
        return x.decode("utf-8")
    return x
