"""Regression checks for plugin input, simulator errors and evaluation records."""
import json
import os
import tempfile
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from policy_study import rollout
from policy_study.adapters import DiffusionAdapter
from policy_study.contracts import Prediction, check_env_compat, validate_prediction
from test_evaluation import ENTRY, FakeAdapter, FakeEnv, run


class TestBoundaryRegression(unittest.TestCase):
    def test_invalid_plugin_nfe_and_latency(self):
        for nfe, latency in ((1.9, 0.1), (True, 0.1), (0, 0.1), (1, float("nan")), (1, -1)):
            with self.subTest(nfe=nfe, latency=latency), self.assertRaises(ValueError):
                validate_prediction(Prediction(np.zeros((2, 2)), nfe, latency), 2, 2)

    def test_env_control_frequency_must_match(self):
        meta = {"env_name": "PickPlaceCan", "env_kwargs": {"control_freq": 20, "robots": ["Panda"]}}
        other = {"env_name": "PickPlaceCan", "env_kwargs": {"control_freq": 10, "robots": ["Panda"]}}
        with self.assertRaisesRegex(ValueError, "control_freq"):
            check_env_compat(meta, other)

    def test_artifact_failure_keeps_policy_outcome(self):
        with tempfile.TemporaryDirectory() as d, patch.object(rollout, "render_cameras", return_value=np.zeros((8, 16, 3))), \
                patch.object(rollout, "write_video", side_effect=OSError("disk full")):
            rec = run(FakeAdapter(), success_at=2, video_path=os.path.join(d, "video.mp4"))
        self.assertTrue(rec["success"])
        self.assertEqual(rec["status"], "ok")
        self.assertIn("disk full", rec["artifact_errors"][0])
        self.assertFalse(rec["comparison_complete"])
        self.assertFalse(rollout.summarize([rec])["comparison_complete"])

    def test_simulator_error_after_generation_counts_model_work(self):
        class BrokenEnv(FakeEnv):
            def step(self, action):
                raise RuntimeError("physics error")
        rec = rollout.run_episode(BrokenEnv, FakeAdapter(H=3, steps=4), ENTRY, 7, 0, 3)
        self.assertEqual((rec["status"], rec["control_steps"], rec["n_calls"], rec["nfe_total"]),
                         ("error", 0, 1, 4))

    def test_bad_state_restore_is_rejected(self):
        class BadRestore(FakeEnv):
            def reset_to(self, state):
                self.t = 1
                return self._obs()
        rec = rollout.run_episode(BadRestore, FakeAdapter(), ENTRY, 7, 0, 3)
        self.assertEqual(rec["status"], "error")
        self.assertIn("did not restore", rec["error"])

    def test_zero_horizon_performs_no_model_calls(self):
        rec = run(FakeAdapter(), horizon=0)
        self.assertEqual((rec["status"], rec["nfe_total"]), ("error", 0))

    def test_record_keeps_sampler_and_control_steps_separate(self):
        bank = {"entries": [ENTRY], "env_metadata": {}, "split": "test"}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "episodes.jsonl")
            recs = rollout.evaluate(FakeEnv, FakeAdapter(H=3, steps=4), bank, path, 7, 3,
                                    {"steps": 4}, warmup_calls=1)
            with open(path) as f:
                saved = json.loads(f.readline())
            self.assertEqual((saved["steps"], saved["control_steps"], saved["nfe_total"]), (4, 7, 12))
            self.assertEqual(saved["timing"], "comparable")
            with self.assertRaises(FileExistsError):
                rollout.evaluate(FakeEnv, FakeAdapter(), bank, path, 7, 3, {})
            self.assertTrue(recs[0]["comparison_complete"])

    def test_error_denominator_is_marked_incomplete(self):
        records = [run(FakeAdapter(), success_at=1), run(FakeAdapter(fail_on_call=0))]
        summary = rollout.summarize(records)
        self.assertEqual((summary["attempted"], summary["valid"], summary["errors"]), (2, 1, 1))
        self.assertEqual(summary["success_rate"], 1.0)
        self.assertFalse(summary["comparison_complete"])


class TestDiffusionQueueBoundary(unittest.TestCase):
    def test_real_forward_hook_and_inference_mode(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch is not installed")
        adapter = DiffusionAdapter.__new__(DiffusionAdapter)
        adapter._torch, adapter.device = torch, torch.device("cpu")
        adapter.obs_keys, adapter.action_horizon = ["x"], 3
        adapter.algo = SimpleNamespace(action_queue=deque(maxlen=3))
        adapter._calls = 0
        net = torch.nn.Linear(1, 1)
        net.register_forward_hook(adapter._count_forward)
        calls = []

        def policy(obs):
            self.assertFalse(torch.is_grad_enabled())
            calls.append(obs["x"].copy())
            if not adapter.algo.action_queue:
                for _ in range(4):
                    net(torch.ones(1, 1))
                adapter.algo.action_queue.extend([np.array([i, i]) for i in (1, 2, 3)])
            return adapter.algo.action_queue.popleft()

        adapter.policy = policy
        pred = adapter.predict({"x": np.array([[0.], [1.]])})
        self.assertEqual(pred.nfe, 4)
        self.assertEqual(len(calls), 3)
        np.testing.assert_array_equal(pred.actions[:, 0], [1, 2, 3])
        self.assertEqual(len(adapter.algo.action_queue), 0)
        self.assertTrue(torch.is_grad_enabled())


if __name__ == "__main__":
    unittest.main()
