"""CPU-only random-init Transport: real U-Net loss, EMA checkpoint and adapter.

No optimizer step or simulator rollout. This verifies 14-D integration, not policy quality.
"""
import gc
import importlib.util
from collections import OrderedDict
from pathlib import Path
import tempfile
import unittest
import numpy as np

HAS_ROBOMIMIC = all(importlib.util.find_spec(m) for m in ("torch", "robomimic", "diffusers"))


@unittest.skipUnless(HAS_ROBOMIMIC, "torch/robomimic not installed")
class TransportModels(unittest.TestCase):
    def check_method(self, method):
        import torch
        from robomimic.algo import algo_factory
        from robomimic.config import config_factory
        import robomimic.utils.obs_utils as ObsUtils
        import robomimic.utils.train_utils as TrainUtils
        from policy_models import diffusion, flow, flow_algo  # noqa: F401 registers flow
        from policy_study.tasks import TASKS
        from policy_study.handoff import HandoffAdapter

        task = TASKS["transport"]
        module = {"diffusion": diffusion, "flow": flow}[method]
        config = config_factory(f"{method}_policy")
        with config.values_unlocked():
            config.train.frame_stack, config.train.seq_length = 2, 16
            config.train.action_config["actions"]["normalization"] = "min_max"
            config.observation.modalities.obs.low_dim = list(task.obs_dims)
            for key in config.algo.optim_params:
                config.algo.optim_params[key]["num_train_batches"] = 1
                config.algo.optim_params[key]["num_epochs"] = 1
        ObsUtils.initialize_obs_utils_with_config(config)
        shapes = OrderedDict((k, [d]) for k, d in task.obs_dims.items())
        torch.manual_seed(0)
        algo = algo_factory(f"{method}_policy", config, shapes, task.action_dim, torch.device("cpu"))
        # SequenceDataset supplies frame_stack + seq_length - 1 frames.
        raw_batch = {"obs": {k: torch.randn(1, 17, d) for k, d in task.obs_dims.items()},
                     "actions": torch.rand(1, 17, 14) * 2 - 1}
        batch = algo.process_batch_for_training(raw_batch)
        batch = algo.postprocess_batch_for_training(batch, obs_normalization_stats=None)
        self.assertIsNone(batch["goal_obs"])
        self.assertEqual(tuple(batch["actions"].shape), (1, 16, 14))
        obs = batch["obs"]
        algo.set_eval()
        info = algo.train_on_batch(batch, epoch=1, validate=True)
        self.assertTrue(torch.isfinite(info["losses"]["l2_loss"]).all())
        self.assertTrue(all(p.grad is None for p in algo.nets.parameters()))
        self.assertEqual(tuple(flow.condition(algo.nets, obs).shape), (1, 118))
        policy = algo.ema.averaged_model.eval()
        policy.noise_scheduler = algo.noise_scheduler
        with torch.inference_mode():
            reference = module.generate_actions(policy, obs,
                initial_noise=torch.randn((1, 16, 14), generator=torch.Generator().manual_seed(7)),
                steps=1, sampler=module.SAMPLER).numpy()
        self.assertEqual(reference.shape, (1, 16, 14))
        self.assertTrue(np.isfinite(reference).all())
        shape_meta = {"ac_dim": 14, "all_shapes": shapes, "all_obs_keys": list(shapes), "use_images": False}
        stats = {"actions": {"scale": np.full((1, 14), 0.5, np.float32),
                              "offset": np.full((1, 14), 0.1, np.float32)}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "random_init.pth"
            TrainUtils.save_model(algo, config, {"env_name": task.env_name, "type": 1, "env_kwargs": {}},
                                  shape_meta, str(path), action_normalization_stats=stats)
            del algo, policy
            gc.collect()
            adapter = HandoffAdapter(method, path, "cpu", module.SAMPLER, 1, 8)
            hist = {k: v[0].numpy() for k, v in obs.items()}
            adapter.reset(7)
            prediction = adapter.predict(hist)
            self.assertEqual(prediction.actions.shape, (8, 14))
            self.assertEqual(prediction.nfe, 1)
            self.assertEqual(adapter.metadata["task"], "transport")
            np.testing.assert_allclose(prediction.actions,
                reference[0, 1:9].astype(np.float64) * 0.5 + float(np.float32(0.1)), rtol=0, atol=1e-7)
            del adapter
            gc.collect()

    def test_diffusion_transport_loss_ema_and_adapter(self):
        self.check_method("diffusion")

    def test_flow_transport_loss_ema_and_adapter(self):
        self.check_method("flow")
