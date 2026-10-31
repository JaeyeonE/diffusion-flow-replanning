"""Task boundaries shared by training, export and evaluation (robomimic PH v1.5)."""
from dataclasses import dataclass
import json
import numpy as np


@dataclass(frozen=True)
class TaskSpec:
    name: str
    env_name: str
    object_dim: int
    robots: int
    episode_horizon: int

    @property
    def obs_dims(self):
        dims = {"object": self.object_dim}
        for i in range(self.robots):
            dims.update({f"robot{i}_eef_pos": 3, f"robot{i}_eef_quat": 4,
                         f"robot{i}_gripper_qpos": 2})
        return dims

    @property
    def action_dim(self):
        return 7 * self.robots

    @property
    def dataset_relative_path(self):
        return f"v1.5/{self.name}/ph/low_dim_v15.hdf5"


TASKS = {t.name: t for t in (
    TaskSpec("can", "PickPlaceCan", 14, 1, 400),
    TaskSpec("square", "NutAssemblySquare", 14, 1, 400),
    TaskSpec("lift", "Lift", 10, 1, 400),
    TaskSpec("tool_hang", "ToolHang", 44, 1, 700),
    TaskSpec("transport", "TwoArmTransport", 41, 2, 700),
)}
ADDITIONAL_TASKS = ("square", "lift", "tool_hang", "transport")


def task_from_env(env_metadata):
    name = env_metadata.get("env_name") if isinstance(env_metadata, dict) else None
    for task in TASKS.values():
        if task.env_name == name:
            return task
    raise ValueError(f"unsupported env_metadata env_name={name!r}")


def validate_dataset(path, task):
    """Fail before training on wrong env, dimensions, nonfinite data or split leakage.

    Inspect every demonstration. Normalization is subsequently fitted by robomimic
    on the train mask and shared with valid; this function never fits on valid.
    """
    import h5py
    with h5py.File(path, "r") as f:
        env = json.loads(f["data"].attrs["env_args"])
        if task_from_env(env) != task:
            raise ValueError(f"dataset env {env['env_name']} does not match task {task.name}")
        masks = {}
        for key, count in (("train", 180), ("valid", 20)):
            names = [x.decode() if isinstance(x, bytes) else str(x) for x in f[f"mask/{key}"][()]]
            if len(names) != count or len(set(names)) != count:
                raise ValueError(f"{key} mask must contain {count} unique demonstrations")
            masks[key] = set(names)
        if masks["train"] & masks["valid"]:
            raise ValueError("train/valid masks overlap")
        if masks["train"] | masks["valid"] != set(f["data"]):
            raise ValueError("train/valid masks must partition all demonstrations")
        for name in sorted(f["data"]):
            demo = f["data"][name]
            actions = demo["actions"][()]
            if actions.ndim != 2 or actions.shape[1] != task.action_dim or len(actions) == 0:
                raise ValueError(f"{name}: expected nonempty actions (T, {task.action_dim})")
            if not np.isfinite(actions).all():
                raise ValueError(f"{name}: nonfinite actions")
            for key, dim in task.obs_dims.items():
                obs = demo["obs"][key][()]
                if obs.shape != (len(actions), dim) or not np.isfinite(obs).all():
                    raise ValueError(f"{name}: invalid observation {key}, expected {(len(actions), dim)}")
    return {"task": task.name, "env_name": task.env_name, "demos": 200,
            "train_demos": 180, "valid_demos": 20, "obs_dims": task.obs_dims,
            "action_dim": task.action_dim, "episode_horizon": task.episode_horizon}
