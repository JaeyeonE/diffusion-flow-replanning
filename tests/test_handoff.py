"""policy_study.handoff: checkpoint boundary, action conversion, measured NFE, reset seeding, EMA.

TestHandoffAdapter needs torch only: a tiny network stands in for the U-Net and
is loaded from a torch.save checkpoint with the real robomimic field layout.
TestHandoffWithPolicyModels runs dvkim's policy_models with random weights.
"""
import importlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from collections import OrderedDict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from policy_models import OBS_DIMS, diffusion  # noqa: E402
from policy_study import handoff  # noqa: E402
from policy_study.contracts import load_factory, sha256_file, validate_adapter, validate_prediction  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_ROBOMIMIC = all(importlib.util.find_spec(m) for m in ("torch", "robomimic", "diffusers"))
SCALE = np.array([[0.5, 2.0, 1.5, 0.1, 0.2, 0.3, 1.0]], dtype=np.float32)
OFFSET = np.array([[0.1, -0.2, 0.3, 0.0, 0.05, -0.05, 0.5]], dtype=np.float32)


def history(seed=0):
    rng = np.random.default_rng(seed)
    return {k: rng.standard_normal((2, d)) for k, d in OBS_DIMS.items()}


def make_nets():
    import torch

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.x = torch.nn.Linear(7, 7)
            self.cond = torch.nn.Linear(2 * sum(OBS_DIMS.values()), 7)
            self.drop = torch.nn.Dropout(0.5)  # random unless the adapter puts the policy in eval mode

        def forward(self, x, t, global_cond=None):
            return self.drop(torch.tanh(self.x(x) + self.cond(global_cond)[:, None] + 0.01 * t.float()[:, None, None]))

    return torch.nn.ModuleDict({"policy": torch.nn.ModuleDict({"noise_pred_net": Net()})})


class FakeMethod:
    """Stands in for policy_models.<method>: same function signatures, tiny network."""

    def __init__(self, method, weights="ema", extra_calls=0, time_offset=0, post=None):
        self.method, self.weights = method, weights
        self.extra_calls, self.time_offset, self.post = extra_calls, time_offset, post
        self.SAMPLER = handoff.SAMPLERS[method]
        self.TIME_SCALE = 99.0
        self.grad_enabled = []

    ddim_edges = staticmethod(diffusion.ddim_edges)

    def load_policy(self, checkpoint, device):
        import torch
        nets = make_nets()
        nets.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"][self.weights])
        return nets.to(device)

    def generate_actions(self, policy, observations, *, initial_noise, steps, sampler):
        import torch
        self.grad_enabled.append(torch.is_grad_enabled())
        cond = torch.cat([v.flatten(1) for v in observations.values()], 1)
        b = initial_noise.shape[0]
        if self.method == "diffusion":
            times = [torch.full((b,), int(t) + self.time_offset, dtype=torch.long)
                     for t in self.ddim_edges(steps, 100)[:-1]]
        else:
            times = [torch.full((b,), 99.0 * i / steps + self.time_offset) for i in range(steps)]
        x = initial_noise
        for t in times + times[:self.extra_calls]:
            x = x + policy["policy"]["noise_pred_net"](x, t, global_cond=cond) / steps
        x = x.clamp(-1, 1)
        return self.post(x) if self.post else x


def base_config(method):
    schedule = {"num_train_timesteps": 100, "beta_schedule": "squaredcos_cap_v2", "clip_sample": True,
                "prediction_type": "epsilon"}
    return {
        "algo_name": handoff.ALGO_NAMES[method],
        "algo": {"horizon": {"observation_horizon": 2, "action_horizon": 8, "prediction_horizon": 16},
                 "ema": {"enabled": True, "power": 0.75},
                 "ddpm": dict(schedule, enabled=method == "diffusion"),
                 "ddim": dict(schedule, enabled=False)},
        "train": {"seed": 3, "frame_stack": 2, "seq_length": 16, "hdf5_normalize_obs": False,
                  "action_keys": ["actions"], "action_config": {"actions": {"normalization": "min_max"}}},
        "observation": {"modalities": {"obs": {"low_dim": list(OBS_DIMS), "rgb": [], "depth": [], "scan": []}}},
    }


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestHandoffAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def save(self, method="flow", mutate=None, name="ckpt.pth"):
        """Checkpoint in robomimic save_model layout; EMA and nets weights differ."""
        import torch
        torch.manual_seed(0)
        nets, ema = make_nets(), make_nets()
        config = base_config(method)
        ckpt = {"algo_name": handoff.ALGO_NAMES[method],
                "model": {"nets": nets.state_dict(), "ema": ema.state_dict()},
                "shape_metadata": {"ac_dim": 7, "all_shapes": OrderedDict((k, [d]) for k, d in OBS_DIMS.items()),
                                   "all_obs_keys": list(OBS_DIMS), "use_images": False},
                "env_metadata": {"env_name": "PickPlaceCan", "type": 1, "env_kwargs": {"control_freq": 20}},
                "action_normalization_stats": {"actions": {"scale": SCALE.copy(), "offset": OFFSET.copy()}},
                "obs_normalization_stats": None}
        if mutate:
            mutate(ckpt, config)
        ckpt["config"] = json.dumps(config)
        path = os.path.join(self.tmp.name, name)
        torch.save(ckpt, path)
        return path

    def adapter(self, method="flow", steps=4, H=8, sampler=None, module=None, path=None, **mutate):
        path = path or self.save(method, **mutate)
        return handoff.HandoffAdapter(method, path, "cpu", sampler or handoff.SAMPLERS[method], steps, H,
                                      module=module or FakeMethod(method))

    def reference(self, method, path, seed, obs, steps, calls=1):
        """Normalized (1, 16, 7) of the call-th predict after reset(seed), with a fresh EMA load."""
        import torch
        fake = FakeMethod(method)
        policy = fake.load_policy(path, "cpu").eval()
        g = torch.Generator().manual_seed(seed)
        tensors = {k: torch.from_numpy(obs[k].astype(np.float32)[None]) for k in OBS_DIMS}
        with torch.inference_mode():
            for _ in range(calls):
                out = fake.generate_actions(policy, tensors, initial_noise=torch.randn((1, 16, 7), generator=g),
                                            steps=steps, sampler=fake.SAMPLER)
        return out.numpy()

    def test_index1_chunk_unnormalized_with_checkpoint_stats(self):
        for method in ("flow", "diffusion"):
            with self.subTest(method=method):
                path = self.save(method)
                a = self.adapter(method, steps=4, H=5, path=path)
                validate_adapter(a, 5, 7)
                obs = history()
                a.reset(7)
                pred = a.predict(obs)
                actions = validate_prediction(pred, 5, 7)
                ref = self.reference(method, path, 7, obs, 4)[0].astype(np.float64)
                np.testing.assert_allclose(actions, ref[1:6] * SCALE + OFFSET, rtol=0, atol=1e-12)
                # neither index 0..H-1 nor the normalized values would pass
                self.assertFalse(np.allclose(actions, ref[0:5] * SCALE + OFFSET))
                self.assertFalse(np.allclose(actions, ref[1:6]))
                self.assertEqual(a.metadata["prediction_slice"], [1, 6])

    def test_null_action_normalization_is_identity(self):
        """Current handoff checkpoints: action normalization null with identity stats."""
        def null_norm(ckpt, cfg):
            cfg["train"]["action_config"]["actions"]["normalization"] = None
            ckpt["action_normalization_stats"]["actions"] = {"scale": np.ones((1, 7), np.float32),
                                                             "offset": np.zeros((1, 7), np.float32)}
        path = self.save(mutate=null_norm)
        a = self.adapter(path=path)
        obs = history()
        a.reset(0)
        np.testing.assert_array_equal(a.predict(obs).actions, self.reference("flow", path, 0, obs, 4)[0, 1:9])
        self.assertIsNone(a.metadata["action_normalization"]["mode"])

    def test_nfe_is_measured_by_forward_hook(self):
        for method, steps in (("flow", 1), ("flow", 7), ("diffusion", 1), ("diffusion", 10)):
            with self.subTest(method=method, steps=steps):
                a = self.adapter(method, steps=steps)
                a.reset(0)
                self.assertEqual(a.predict(history()).nfe, steps)
        for module in (FakeMethod("flow", extra_calls=1), FakeMethod("diffusion", extra_calls=2)):
            a = self.adapter(module.method, module=module)
            a.reset(0)
            with self.assertRaisesRegex(RuntimeError, "NFE"):
                a.predict(history())

    def test_time_inputs_checked_against_recorded_grid(self):
        for module in (FakeMethod("flow", time_offset=0.5), FakeMethod("diffusion", time_offset=-1)):
            a = self.adapter(module.method, module=module)
            a.reset(0)
            with self.assertRaisesRegex(RuntimeError, "sampler_grid"):
                a.predict(history())

    def test_grid_metadata(self):
        path = self.save("diffusion")
        m = self.adapter("diffusion", steps=4, path=path).metadata
        self.assertEqual(m["sampler_grid"], [99, 74, 49, 24])
        self.assertEqual(m["timestep_edges"], [99, 74, 49, 24, -1])
        self.assertEqual(m["start_timestep"], 99)
        self.assertEqual(self.adapter("diffusion", steps=1).metadata["timestep_edges"], [99, -1])
        self.assertEqual(self.adapter("diffusion", steps=100).metadata["sampler_grid"], list(range(99, -1, -1)))
        self.assertEqual((m["method"], m["sampler"], m["steps"], m["action_horizon"], m["train_seed"]),
                         ("diffusion", "ddim", 4, 8, 3))
        self.assertEqual(m["checkpoint_sha256"], sha256_file(path))
        self.assertEqual(m["env_metadata"]["env_name"], "PickPlaceCan")
        self.assertEqual((m["ema"], m["device"], m["dtype"]), (True, "cpu", "float32"))
        self.assertEqual(m["noise_schedule"]["num_train_timesteps"], 100)
        np.testing.assert_allclose(m["action_normalization"]["scale"], SCALE[0])
        f = self.adapter("flow", steps=4).metadata
        self.assertEqual(f["sampler_grid"], [0.0, 0.25, 0.5, 0.75])
        self.assertEqual(f["u_edges"], [0.0, 0.25, 0.5, 0.75, 1.0])
        self.assertEqual(f["time_inputs"], [0.0, 24.75, 49.5, 74.25])
        self.assertEqual((f["time_scale"], f["start_timestep"]), (99.0, 0.0))

    def test_reset_reproduces_noise_sequence(self):
        a = self.adapter()
        obs = history()
        with self.assertRaisesRegex(RuntimeError, "reset"):
            a.predict(obs)
        a.reset(5)
        first = [a.predict(obs).actions for _ in range(3)]
        a.reset(5)
        again = [a.predict(obs).actions for _ in range(3)]
        for x, y in zip(first, again):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(np.allclose(first[0], first[1]))  # each call draws new noise
        a.reset(6)
        self.assertFalse(np.allclose(a.predict(obs).actions, first[0]))
        for bad in (-1, True, 1.0):
            with self.assertRaises(ValueError):
                a.reset(bad)

    def test_second_call_matches_generator_sequence(self):
        path = self.save()
        a = self.adapter(path=path)
        obs = history(1)
        a.reset(9)
        a.predict(obs)
        np.testing.assert_allclose(a.predict(obs).actions,
                                   self.reference("flow", path, 9, obs, 4, calls=2)[0, 1:9].astype(np.float64)
                                   * SCALE.astype(np.float64) + OFFSET.astype(np.float64),
                                   rtol=0, atol=1e-12)

    def test_ema_weights_eval_and_inference_mode(self):
        import torch
        path = self.save()
        fake = FakeMethod("flow")
        a = self.adapter(path=path, module=fake)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = a.policy.state_dict()
        self.assertTrue(all(torch.equal(state[k], v) for k, v in ckpt["model"]["ema"].items()))
        self.assertFalse(all(torch.equal(state[k], v) for k, v in ckpt["model"]["nets"].items()))
        self.assertFalse(any(m.training for m in a.policy.modules()))
        a.reset(0)
        a.predict(history())
        self.assertEqual(fake.grad_enabled, [False])
        self.assertTrue(torch.is_grad_enabled())
        with self.assertRaisesRegex(ValueError, "EMA"):
            self.adapter(path=path, module=FakeMethod("flow", weights="nets"))
        with self.assertRaisesRegex(ValueError, "EMA"):
            self.adapter(mutate=lambda ckpt, cfg: ckpt["model"].update(ema=None))
        with self.assertRaisesRegex(ValueError, "EMA"):
            self.adapter(mutate=lambda ckpt, cfg: cfg["algo"]["ema"].update(enabled=False))

    def test_rejects_bad_horizon_steps_and_sampler(self):
        path = self.save("diffusion")
        for kw in ({"H": 0}, {"H": 16}, {"H": 8.0}, {"steps": 0}, {"steps": True}, {"steps": 4.0},
                   {"steps": 101}, {"sampler": "ddpm"}, {"sampler": "euler"}):
            with self.subTest(**kw), self.assertRaises(ValueError):
                self.adapter("diffusion", path=path, **kw)
        self.assertEqual(self.adapter("diffusion", H=15, path=path).action_horizon, 15)
        with self.assertRaises(ValueError):
            self.adapter("flow", sampler="ddim")
        with self.assertRaisesRegex(ValueError, "horizon"):
            self.adapter(mutate=lambda ckpt, cfg: cfg["algo"]["horizon"].update(prediction_horizon=10))

    def test_rejects_unsupported_checkpoints(self):
        def train(**kw):
            return lambda ckpt, cfg: cfg["train"].update(kw)

        def actions(**kw):
            return lambda ckpt, cfg: cfg["train"]["action_config"]["actions"].update(kw)

        def stats(**kw):
            return lambda ckpt, cfg: ckpt["action_normalization_stats"]["actions"].update(kw)

        cases = {
            "obs_norm_config": train(hdf5_normalize_obs=True),
            "obs_norm_stats": lambda ckpt, cfg: ckpt.update(obs_normalization_stats={"object": {}}),
            "rot_6d": actions(format="rot_6d"),
            "gaussian": actions(normalization="gaussian"),
            "two_action_keys": train(action_keys=["actions", "action_dict/abs_pos"]),
            "ac_dim": lambda ckpt, cfg: ckpt["shape_metadata"].update(ac_dim=10),
            "no_stats": lambda ckpt, cfg: ckpt.update(action_normalization_stats=None),
            "stats_shape": stats(scale=np.ones(6, np.float32)),
            "stats_nan": stats(offset=np.full((1, 7), np.nan, np.float32)),
            "scale_zero": stats(scale=np.zeros((1, 7), np.float32)),
            "null_not_identity": actions(normalization=None),
            "env": lambda ckpt, cfg: ckpt["env_metadata"].update(env_name="Lift"),
            "rgb": lambda ckpt, cfg: cfg["observation"]["modalities"]["obs"].update(rgb=["agentview_image"]),
            "obs_shape": lambda ckpt, cfg: ckpt["shape_metadata"]["all_shapes"].update(object=[10]),
            "flow_with_scheduler": lambda ckpt, cfg: cfg["algo"]["ddpm"].update(enabled=True),
        }
        for name, mutate in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.adapter(mutate=mutate)
        for name, mutate in {"sample_prediction": lambda c, cfg: cfg["algo"]["ddpm"].update(prediction_type="sample"),
                             "T50": lambda c, cfg: cfg["algo"]["ddpm"].update(num_train_timesteps=50)}.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.adapter("diffusion", mutate=mutate)
        with self.assertRaisesRegex(ValueError, "diffusion_policy"):
            self.adapter("diffusion", path=self.save("flow", name="flow.pth"))

    def test_rejects_bad_normalized_output_and_history(self):
        import torch
        posts = {"shape": lambda x: x[:, :8], "dtype": lambda x: x.double(),
                 "nan": lambda x: x * torch.nan, "range": lambda x: x * 3}
        for name, post in posts.items():
            a = self.adapter(module=FakeMethod("flow", post=post))
            a.reset(0)
            with self.subTest(name), self.assertRaises((TypeError, ValueError)):
                a.predict(history())
        a = self.adapter()
        a.reset(0)
        bad = history()
        bad["object"] = bad["object"][:1]
        with self.assertRaises(ValueError):
            a.predict(bad)
        with self.assertRaises(KeyError):
            a.predict({k: v for k, v in history().items() if k != "object"})

    def test_plugin_entry_points(self):
        self.assertIs(load_factory("policy_study.handoff:flow_factory"), handoff.flow_factory)
        self.assertIs(load_factory("policy_study.handoff:diffusion_factory"), handoff.diffusion_factory)
        # arguments are checked before the checkpoint is opened
        with self.assertRaisesRegex(ValueError, "sampler"):
            handoff.flow_factory("missing.pth", "cpu", "ddim", 4, 8)
        with self.assertRaisesRegex(ValueError, "K"):
            handoff.diffusion_factory("missing.pth", "cpu", "ddim", 101, 8)


@unittest.skipUnless(HAS_ROBOMIMIC, "torch/robomimic not installed")
class TestHandoffWithPolicyModels(unittest.TestCase):
    """Factories with dvkim's load_policy / generate_actions on random-weight checkpoints."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def save(self, algo_name):
        import torch
        import robomimic.utils.obs_utils as ObsUtils
        import robomimic.utils.train_utils as TrainUtils
        from robomimic.algo import algo_factory
        from robomimic.config import config_factory
        from policy_models import flow_algo  # noqa: F401  registers flow_policy
        config = config_factory(algo_name)
        with config.values_unlocked():
            config.train.frame_stack, config.train.seq_length = 2, 16
            config.observation.modalities.obs.low_dim = list(OBS_DIMS)
            for k in config.algo.optim_params:
                config.algo.optim_params[k]["num_train_batches"] = 1
                config.algo.optim_params[k]["num_epochs"] = 1
        ObsUtils.initialize_obs_utils_with_config(config)
        shapes = OrderedDict((k, [OBS_DIMS[k]]) for k in sorted(OBS_DIMS))
        torch.manual_seed(0)
        algo = algo_factory(algo_name, config, shapes, 7, torch.device("cpu"))
        with torch.no_grad():
            for prm in algo.nets.parameters():
                prm.add_(1e-2 * torch.randn_like(prm))
        path = os.path.join(self.tmp.name, f"{algo_name}.pth")
        shape_meta = {"ac_dim": 7, "all_shapes": shapes, "all_obs_keys": list(shapes), "use_images": False}
        # default robomimic action_config: actions normalization null -> identity stats
        identity = {"actions": {"scale": np.ones((1, 7), np.float32), "offset": np.zeros((1, 7), np.float32)}}
        TrainUtils.save_model(algo, config, {"env_name": "PickPlaceCan", "type": 1, "env_kwargs": {}}, shape_meta,
                              path, action_normalization_stats=identity)
        return algo, path

    def check(self, method):
        import torch
        module = importlib.import_module(f"policy_models.{method}")
        algo, path = self.save(handoff.ALGO_NAMES[method])
        factory = getattr(handoff, f"{method}_factory")
        adapter = factory(checkpoint=path, device="cpu", sampler=module.SAMPLER, steps=4, action_horizon=8)
        obs = history()
        adapter.reset(11)
        pred = adapter.predict(obs)
        self.assertEqual(pred.nfe, 4)
        tensors = {k: torch.from_numpy(obs[k].astype(np.float32)[None]) for k in OBS_DIMS}
        noise = torch.randn((1, 16, 7), generator=torch.Generator().manual_seed(11))
        nets = algo.nets.eval()
        nets.noise_scheduler = algo.noise_scheduler  # as diffusion.load_policy attaches it; None for flow
        with torch.inference_mode():
            ema_out = module.generate_actions(module.load_policy(path, "cpu").eval(), tensors,
                                              initial_noise=noise, steps=4, sampler=module.SAMPLER)
            nets_out = module.generate_actions(nets, tensors, initial_noise=noise, steps=4,
                                               sampler=module.SAMPLER)
        np.testing.assert_array_equal(pred.actions, ema_out[0, 1:9].numpy())
        self.assertFalse(np.allclose(pred.actions, nets_out[0, 1:9].numpy()))
        adapter.reset(11)
        np.testing.assert_array_equal(adapter.predict(obs).actions, pred.actions)
        return adapter

    def test_diffusion_factory(self):
        self.assertEqual(self.check("diffusion").metadata["sampler_grid"], [99, 74, 49, 24])

    def test_flow_factory(self):
        self.assertEqual(self.check("flow").metadata["time_inputs"], [0.0, 24.75, 49.5, 74.25])


if __name__ == "__main__":
    unittest.main()
