"""Train Diffusion (official robomimic diffusion_policy) or Flow (flow_policy) on robomimic PH low_dim v1.5.

Runs robomimic.scripts.train.train with the shared settings of
templates/handoff/config.json: train/valid masks, frame_stack 2, seq_length 16,
batch 100, raw observations, min_max action normalization from the train
demos. Gradient updates = num_epochs * epoch_every_n_steps.
Rollouts are off; robomimic writes models/../last.pth after every epoch.
"""
import argparse
import os
import sys
from contextlib import contextmanager

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from policy_models import OBS_HORIZON, PREDICTION_HORIZON  # noqa: E402

from policy_study.tasks import TASKS, validate_dataset

ALGO_NAMES = {"diffusion": "diffusion_policy", "flow": "flow_policy"}


@contextmanager
def training_normalization(train_utils):
    """Pinned robomimic fits valid stats separately; use train stats for both splits."""
    original = train_utils.load_data_for_training

    def load(config, obs_keys):
        trainset, validset = original(config, obs_keys)
        if validset is not None:
            validset.set_action_normalization_stats(trainset.get_action_normalization_stats())
        return trainset, validset

    train_utils.load_data_for_training = load
    try:
        yield
    finally:
        train_utils.load_data_for_training = original


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=TASKS, default="can")
    p.add_argument("--dry-run", action="store_true", help="validate data and print resolved config without training")
    p.add_argument("--method", required=True, choices=ALGO_NAMES)
    p.add_argument("--dataset", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-epochs", type=int, required=True)
    p.add_argument("--epoch-every-n-steps", type=int, default=100)
    p.add_argument("--output-dir", help="default: runs/train/<task>")
    a = p.parse_args(argv)
    if a.num_epochs < 1 or a.epoch_every_n_steps < 1 or a.seed < 0:
        p.error("epochs and steps must be positive; seed must be nonnegative")
    a.output_dir = a.output_dir or os.path.join("runs", "train", a.task)
    task = TASKS[a.task]
    validate_dataset(a.dataset, task)
    name = f"{a.method}_seed{a.seed}"
    if os.path.exists(os.path.join(a.output_dir, name)):
        p.error(f"{os.path.join(a.output_dir, name)} exists; robomimic would offer to delete it. Choose a new --output-dir")

    import robomimic.utils.torch_utils as TorchUtils
    from robomimic.config import config_factory
    from robomimic.scripts.train import train
    if a.method == "flow":
        from policy_models import flow_algo  # noqa: F401  registers flow_policy

    config = config_factory(ALGO_NAMES[a.method])
    with config.values_unlocked():
        config.experiment.name = name
        config.experiment.validate = True
        config.experiment.rollout.enabled = False
        config.experiment.render_video = False
        config.experiment.save.enabled = False
        config.experiment.epoch_every_n_steps = a.epoch_every_n_steps
        config.train.data = [{"path": os.path.abspath(a.dataset)}]
        config.train.output_dir = os.path.abspath(a.output_dir)
        config.train.hdf5_filter_key = "train"
        config.train.hdf5_validation_filter_key = "valid"
        config.train.hdf5_normalize_obs = False
        config.train.action_config["actions"]["normalization"] = "min_max"
        config.train.frame_stack = OBS_HORIZON
        config.train.seq_length = PREDICTION_HORIZON
        config.train.batch_size = 100
        config.train.num_epochs = a.num_epochs
        config.train.seed = a.seed
        config.observation.modalities.obs.low_dim = list(task.obs_dims)
    config.lock()
    if a.dry_run:
        print(config.dump())
        return 0
    import robomimic.utils.train_utils as TrainUtils
    with training_normalization(TrainUtils):
        train(config, device=TorchUtils.get_torch_device(try_to_use_cuda=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
