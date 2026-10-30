"""policy_models with random weights: DDIM update, NFE, determinism, EMA checkpoint round-trip."""
import importlib.util
import os
import sys
import tempfile
import unittest
from collections import OrderedDict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
HAS_ROBOMIMIC = all(importlib.util.find_spec(m) for m in ("torch", "robomimic", "diffusers"))
B = 2


@unittest.skipUnless(HAS_ROBOMIMIC, "torch/robomimic not installed")
class TestPolicyModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from policy_models import ACTION_DIM, OBS_DIMS, OBS_HORIZON, PREDICTION_HORIZON
        cls.torch = torch
        g = torch.Generator().manual_seed(0)
        cls.obs = {k: torch.randn(B, OBS_HORIZON, d, generator=g) for k, d in OBS_DIMS.items()}
        cls.noise = torch.randn(B, PREDICTION_HORIZON, ACTION_DIM, generator=g)
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def save_random_checkpoint(self, algo_name, ema=True):
        """Random-init algo saved with TrainUtils.save_model; nets perturbed so EMA != nets."""
        import robomimic.utils.obs_utils as ObsUtils
        import robomimic.utils.train_utils as TrainUtils
        from robomimic.algo import algo_factory
        from robomimic.config import config_factory
        from policy_models import OBS_DIMS, flow_algo  # noqa: F401  registers flow_policy
        torch = self.torch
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
        if not ema:
            algo.ema = None
        path = os.path.join(self.tmp.name, f"{algo_name}_{ema}.pth")
        shape_meta = {"ac_dim": 7, "all_shapes": shapes, "all_obs_keys": list(shapes), "use_images": False}
        TrainUtils.save_model(algo, config, {}, shape_meta, path)
        return algo, path

    def count_calls(self, policy):
        calls = []
        policy["policy"]["noise_pred_net"].register_forward_hook(lambda *_: calls.append(1))
        return calls

    def run_generate(self, module, policy, steps):
        with self.torch.inference_mode():
            return module.generate_actions(policy, self.obs, initial_noise=self.noise, steps=steps,
                                           sampler=module.SAMPLER)

    def check_round_trip(self, module, algo_name):
        torch = self.torch
        algo, path = self.save_random_checkpoint(algo_name)
        policy = module.load_policy(path, "cpu").eval()
        ema_sd, nets_sd = algo.ema.averaged_model.state_dict(), algo.nets.state_dict()
        for k, v in policy.state_dict().items():
            self.assertTrue(torch.equal(v, ema_sd[k]), k)
        self.assertTrue(any(not torch.equal(ema_sd[k], nets_sd[k]) for k in ema_sd))
        calls = self.count_calls(policy)
        for steps in (1, 4):
            calls.clear()
            a1 = self.run_generate(module, policy, steps)
            self.assertEqual(len(calls), steps)
            a2 = self.run_generate(module, policy, steps)
            self.assertEqual(tuple(a1.shape), (B, 16, 7))
            self.assertEqual(a1.dtype, torch.float32)
            self.assertTrue(torch.equal(a1, a2))
            self.assertLessEqual(float(a1.abs().max()), 1.0)
        _, no_ema = self.save_random_checkpoint(algo_name, ema=False)
        with self.assertRaisesRegex(ValueError, "EMA"):
            module.load_policy(no_ema, "cpu")
        return policy

    def test_flow_round_trip_nfe_determinism(self):
        from policy_models import flow
        policy = self.check_round_trip(flow, "flow_policy")
        with self.assertRaises(ValueError):
            flow.generate_actions(policy, self.obs, initial_noise=self.noise, steps=4, sampler="ddim")

    def test_flow_euler_and_loss_match_definition(self):
        from policy_models import flow
        torch = self.torch
        algo, _ = self.save_random_checkpoint("flow_policy")
        nets = algo.nets.eval()
        net = nets["policy"]["noise_pred_net"]
        with torch.no_grad():
            cond = flow.condition(nets, self.obs)
            x = self.noise
            for i in range(4):
                x = x + net(x, torch.full((B,), 99.0 * i / 4), global_cond=cond) / 4
            self.assertTrue(torch.allclose(flow.generate_actions(nets, self.obs, initial_noise=self.noise, steps=4,
                                                                 sampler="euler"), x.clamp(-1, 1)))
            a = torch.rand(B, 16, 7) * 2 - 1
            u = torch.tensor([0.25, 0.8])
            x_u = torch.stack([(1 - u[i]) * self.noise[i] + u[i] * a[i] for i in range(B)])
            expected = ((net(x_u, 99.0 * u, global_cond=cond) - (a - self.noise)) ** 2).mean()
            self.assertTrue(torch.allclose(flow.compute_loss(nets, self.obs, a, self.noise, u), expected))
            # float time input must reach the embedding unrounded
            t = torch.full((B,), 49.5)
            self.assertFalse(torch.equal(net(x_u, t, global_cond=cond), net(x_u, t.floor(), global_cond=cond)))

    def test_diffusion_round_trip_nfe_determinism(self):
        from policy_models import diffusion
        self.check_round_trip(diffusion, "diffusion_policy")

    def test_diffusion_matches_diffusers_ddim_step(self):
        """For K dividing T the endpoint grid equals diffusers' t - T // K step, so updates must match."""
        from diffusers.schedulers.scheduling_ddim import DDIMScheduler
        from policy_models import diffusion
        from policy_models.flow import condition
        torch = self.torch
        _, path = self.save_random_checkpoint("diffusion_policy")
        policy = diffusion.load_policy(path, "cpu").eval()
        trained = policy.noise_scheduler.config
        np_edges = diffusion.ddim_edges(4, 100)
        self.assertEqual(np_edges.tolist(), [99, 74, 49, 24, -1])
        self.assertEqual(diffusion.ddim_edges(1, 100).tolist(), [99, -1])
        for steps in (4, 100):
            ddim = DDIMScheduler(num_train_timesteps=trained.num_train_timesteps,
                                 beta_schedule=trained.beta_schedule, clip_sample=trained.clip_sample,
                                 set_alpha_to_one=True, steps_offset=0, prediction_type=trained.prediction_type)
            ddim.set_timesteps(steps)
            ddim.timesteps = torch.from_numpy(diffusion.ddim_edges(steps, 100)[:-1])
            with torch.inference_mode():
                cond = condition(policy, self.obs)  # same observation encoding for both methods
                x = self.noise
                for t in ddim.timesteps:
                    eps = policy["policy"]["noise_pred_net"](x, t, global_cond=cond)
                    x = ddim.step(model_output=eps, timestep=t, sample=x).prev_sample
                ours = self.run_generate(diffusion, policy, steps)
            self.assertTrue(torch.allclose(ours, x.clamp(-1, 1), rtol=0, atol=1e-5),
                            float((ours - x).abs().max()))


if __name__ == "__main__":
    unittest.main()
