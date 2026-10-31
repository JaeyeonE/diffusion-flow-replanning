"""Task boundaries, normalization sharing and task-sized adapter inference."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np

from policy_study.tasks import TASKS, validate_dataset
from policy_study.handoff import HandoffAdapter, validate_checkpoint
from policy_study.experiments import load_plan
from scripts.train_policy import training_normalization
from scripts.example_generate import read_input
from test_handoff import base_config, FakeMethod, HAS_TORCH


def checkpoint(task, method="flow"):
    cfg = base_config(method)
    cfg["observation"]["modalities"]["obs"]["low_dim"] = list(task.obs_dims)
    return {"algo_name": cfg["algo_name"], "config": cfg, "model": {"ema": {}},
            "shape_metadata": {"ac_dim": task.action_dim,
                "all_shapes": {k: [v] for k, v in task.obs_dims.items()},
                "all_obs_keys": list(task.obs_dims), "use_images": False},
            "env_metadata": {"env_name": task.env_name},
            "action_normalization_stats": {"actions": {
                "scale": np.full((1, task.action_dim), 0.5),
                "offset": np.full((1, task.action_dim), 0.1)}}}


class TaskBoundaries(unittest.TestCase):
    def test_cli_infers_horizon_but_preserves_explicit_override(self):
        from policy_study.cli import evaluation_horizon, build_parser
        args = build_parser().parse_args(["evaluate", "--checkpoint", "model.pth", "--bank", "bank.json",
                                         "--sampler", "euler", "--steps", "1", "--action-horizon", "8",
                                         "--out", "out.jsonl"])
        self.assertIsNone(args.horizon)
        self.assertEqual(evaluation_horizon({"env_name": "ToolHang"}, args.horizon), 700)
        for task in TASKS.values():
            self.assertEqual(evaluation_horizon({"env_name": task.env_name}), task.episode_horizon)
            self.assertEqual(evaluation_horizon({"env_name": task.env_name}, 3), 3)
        self.assertEqual(evaluation_horizon({"env_name": "ExternalPluginEnv"}), 400)

    def test_known_task_checkpoints_and_dimension_rejection(self):
        for task in TASKS.values():
            for method in ("diffusion", "flow"):
                ck = checkpoint(task, method)
                self.assertEqual(validate_checkpoint(ck, method, 8)[2].shape, (task.action_dim,))
                ck["shape_metadata"]["ac_dim"] += 1
                with self.assertRaises(ValueError):
                    validate_checkpoint(ck, method, 8)
        ck = checkpoint(TASKS["transport"])
        del ck["shape_metadata"]["all_shapes"]["robot1_eef_pos"]
        with self.assertRaises(ValueError):
            validate_checkpoint(ck, "flow", 8)
        ck = checkpoint(TASKS["transport"])
        ck["action_normalization_stats"]["actions"]["scale"] = np.ones((1, 7))
        with self.assertRaises(ValueError):
            validate_checkpoint(ck, "flow", 8)
        ck = checkpoint(TASKS["can"])
        ck["env_metadata"]["env_name"] = "Lift"
        with self.assertRaises(ValueError):
            validate_checkpoint(ck, "flow", 8)

    def test_train_stats_shared_with_valid_and_patch_restored(self):
        train_stats = {"actions": {"scale": np.ones(14), "offset": np.zeros(14)}}
        trainset = SimpleNamespace(get_action_normalization_stats=lambda: train_stats)
        validset = SimpleNamespace(stats="own valid stats")
        validset.set_action_normalization_stats = lambda stats: setattr(validset, "stats", stats)
        original = lambda cfg, obs_keys: (trainset, validset)
        utils = SimpleNamespace(load_data_for_training=original)
        with training_normalization(utils):
            utils.load_data_for_training({}, obs_keys=[])
            self.assertIs(validset.stats, train_stats)
        self.assertIs(utils.load_data_for_training, original)

    def test_task_matrices_and_transport_example(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("square", "lift", "tool_hang", "transport"):
            plan = load_plan(root / f"configs/{name}_eval.json")
            self.assertEqual(len(plan.runs), 36)
            self.assertEqual(plan.bank, root / f"runs/{name}/test.json")
            for run in plan.runs:
                self.assertIn(name, run.checkpoint.parts)
                pos = run.command.index("--horizon")
                self.assertEqual(run.command[pos + 1], str(TASKS[name].episode_horizon))
        task = TASKS["transport"]
        arrays = {k: np.zeros((1, 2, d), np.float32) for k, d in task.obs_dims.items()}
        arrays["initial_noise"] = np.zeros((1, 16, 14), np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.npz"
            np.savez(path, **arrays)
            self.assertEqual(read_input(path, task)[1], 1)
            with self.assertRaises(ValueError):
                read_input(path)

    @unittest.skipUnless(importlib.util.find_spec("h5py"), "h5py not installed")
    def test_dataset_partition_and_task_boundary(self):
        import h5py
        task = TASKS["transport"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.hdf5"
            with h5py.File(path, "w") as f:
                data = f.create_group("data")
                data.attrs["env_args"] = json.dumps({"env_name": task.env_name})
                for i in range(200):
                    d = data.create_group(f"demo_{i}")
                    d.create_dataset("actions", data=np.zeros((2, 14), np.float32))
                    obs = d.create_group("obs")
                    for k, dim in task.obs_dims.items():
                        obs.create_dataset(k, data=np.zeros((2, dim), np.float32))
                f.create_dataset("mask/train", data=np.array([f"demo_{i}".encode() for i in range(180)]))
                f.create_dataset("mask/valid", data=np.array([f"demo_{i}".encode() for i in range(180, 200)]))
            self.assertEqual(validate_dataset(path, task)["action_dim"], 14)
            with self.assertRaises(ValueError):
                validate_dataset(path, TASKS["can"])
            with h5py.File(path, "a") as f:
                f["mask/valid"][0] = b"demo_0"
            with self.assertRaisesRegex(ValueError, "overlap"):
                validate_dataset(path, task)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class MultitaskInference(unittest.TestCase):
    def test_task_sized_action_slice_nfe_normalization_and_reset(self):
        import torch
        for task in TASKS.values():
            def nets():
                class Net(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.linear = torch.nn.Linear(task.action_dim, task.action_dim)
                    def forward(self, x, t, global_cond=None):
                        return torch.tanh(self.linear(x))
                return torch.nn.ModuleDict({"policy": torch.nn.ModuleDict({"noise_pred_net": Net()})})

            class Method(FakeMethod):
                def load_policy(self, path, device):
                    n = nets()
                    n.load_state_dict(torch.load(path, weights_only=False)["model"]["ema"])
                    return n.to(device)

            for method in ("diffusion", "flow"):
                with self.subTest(task=task.name, method=method), tempfile.TemporaryDirectory() as tmp:
                    ck = checkpoint(task, method)
                    ck["model"]["ema"] = nets().state_dict()
                    path = Path(tmp) / "checkpoint.pth"
                    torch.save(ck, path)
                    module = Method(method)
                    adapter = HandoffAdapter(method, path, "cpu", module.SAMPLER, 4, 8, module=module)
                    hist = {k: np.zeros((2, d)) for k, d in task.obs_dims.items()}
                    adapter.reset(5)
                    pred = adapter.predict(hist)
                    adapter.reset(5)
                    np.testing.assert_array_equal(pred.actions, adapter.predict(hist).actions)
                    self.assertEqual(pred.actions.shape, (8, task.action_dim))
                    self.assertEqual(pred.nfe, 4)
                    tensors = {k: torch.from_numpy(v.astype(np.float32)[None]) for k, v in hist.items()}
                    with torch.no_grad():
                        out = module.generate_actions(module.load_policy(path, "cpu").eval(), tensors,
                            initial_noise=torch.randn((1, 16, task.action_dim), generator=torch.Generator().manual_seed(5)),
                            steps=4, sampler=module.SAMPLER).numpy()
                    np.testing.assert_allclose(pred.actions, out[0, 1:9].astype(np.float64) * 0.5 + 0.1)
