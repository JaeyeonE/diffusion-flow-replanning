"""CPU checks of the evaluation boundary with a fake env/adapter. unittest + numpy only."""
import json
import os
import tempfile
import unittest

import numpy as np

from policy_study import metrics, rollout
from policy_study.adapters import env_action_dim, eval_config_dict
from policy_study.contracts import ObsHistory, Prediction, load_factory


class _Inner:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeEnv:
    """Observation x == number of steps taken; success once x reaches success_at."""
    action_dimension = 2

    def __init__(self, success_at=None):
        self.success_at, self.t, self.env = success_at, 0, _Inner()

    def _obs(self):
        return {"x": np.array([float(self.t)]), "image": np.zeros((2, 2, 3))}

    def reset(self):
        self.t = 0

    def reset_to(self, state):
        self.t = int(state["states"][0])
        return self._obs()

    def get_state(self):
        return {"states": np.array([float(self.t)]), "model": "<xml/>", "ep_meta": "{}"}

    def step(self, action):
        self.t += 1
        return self._obs(), 0.0, False, {}

    def is_success(self):
        return {"task": self.success_at is not None and self.t >= self.success_at}


class FakeAdapter:
    obs_keys, action_dim, obs_horizon, prediction_horizon = ["x"], 2, 2, 16

    def __init__(self, H=3, steps=4, fail_on_call=None, bad_shape=False):
        self.action_horizon, self.steps = H, steps
        self.fail_on_call, self.bad_shape = fail_on_call, bad_shape
        self.metadata = {"train_seed": 1, "env_metadata": {}}
        self.histories, self.net_calls = [], 0

    def reset(self, seed):
        self.histories, self.net_calls = [], 0

    def _net(self):
        self.net_calls += 1

    def predict(self, history):
        if len(self.histories) == self.fail_on_call:
            raise RuntimeError("boom")
        self.histories.append(history["x"][:, 0].copy())
        before = self.net_calls
        for _ in range(self.steps):
            self._net()
        call = len(self.histories) - 1
        H = self.action_horizon + (1 if self.bad_shape else 0)
        acts = np.stack([[call, j] for j in range(H)]).astype(float)
        return Prediction(actions=acts, nfe=self.net_calls - before, latency_s=0.01)


ENTRY = {"id": "test-s0-0000", "states": [0.0], "model": "<xml/>", "ep_meta": "{}"}


def run(adapter, horizon=7, success_at=None, envs=None, **kw):
    def make_env():
        env = FakeEnv(success_at)
        if envs is not None:
            envs.append(env)
        return env
    return rollout.run_episode(make_env, adapter, ENTRY, horizon, seed=0,
                               action_horizon=adapter.action_horizon, **kw)


class TestHistory(unittest.TestCase):
    def test_reset_repeats_and_push_shifts(self):
        h = ObsHistory(["x"])
        h.reset({"x": np.array([1.0, 2.0])})
        np.testing.assert_array_equal(h.array()["x"], [[1, 2], [1, 2]])
        h.push({"x": np.array([3.0, 4.0])})
        np.testing.assert_array_equal(h.array()["x"], [[1, 2], [3, 4]])

    def test_rejects_non_vector(self):
        with self.assertRaises(ValueError):
            ObsHistory(["x"]).reset({"x": np.zeros((2, 2))})


class TestRollout(unittest.TestCase):
    def test_history_actions_and_horizon(self):
        a = FakeAdapter(H=3)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ep.npz")
            rec = run(a, horizon=7, artifact_path=path)
            art = np.load(path)
            np.testing.assert_array_equal(art["call_index"], [0, 0, 0, 1, 1, 1, 2])
            np.testing.assert_array_equal(art["chunk_index"], [0, 1, 2, 0, 1, 2, 0])
            np.testing.assert_array_equal(art["actions"][:, 0], art["call_index"])
            np.testing.assert_array_equal(art["states"][:, 0], np.arange(8))
        self.assertEqual((rec["status"], rec["termination"], rec["control_steps"]), ("ok", "horizon", 7))
        self.assertEqual(rec["n_calls"], 3)
        # history: first obs repeated, then the last two observations at each call
        np.testing.assert_array_equal(np.stack(a.histories), [[0, 0], [2, 3], [5, 6]])

    def test_measured_nfe(self):
        rec = run(FakeAdapter(H=4, steps=5), horizon=8)
        self.assertEqual(rec["nfe_per_call"], [5, 5])
        self.assertEqual(rec["nfe_total"], 10)

    def test_early_success_stops_mid_chunk(self):
        rec = run(FakeAdapter(H=3), horizon=100, success_at=5)
        self.assertEqual((rec["success"], rec["termination"], rec["control_steps"], rec["n_calls"]),
                         (True, "success", 5, 2))

    def test_exception_recorded_and_env_closed(self):
        envs = []
        rec = run(FakeAdapter(H=3, fail_on_call=1), envs=envs)
        self.assertEqual(rec["status"], "error")
        self.assertIn("RuntimeError: boom", rec["error"])
        self.assertEqual(rec["control_steps"], 3)
        self.assertFalse(rec["success"])
        self.assertTrue(envs[0].env.closed)

    def test_wrong_chunk_shape_is_error(self):
        rec = run(FakeAdapter(H=3, bad_shape=True))
        self.assertEqual(rec["status"], "error")
        self.assertIn("shape", rec["error"])

    def test_summary_denominators(self):
        recs = [run(FakeAdapter(), success_at=2), run(FakeAdapter(fail_on_call=0)), run(FakeAdapter())]
        s = rollout.summarize(recs)
        self.assertEqual((s["scheduled"], s["completed"], s["errors"]), (3, 2, 1))
        self.assertAlmostEqual(s["success_rate_scheduled"], 1 / 3)
        self.assertAlmostEqual(s["success_rate_completed"], 1 / 2)

    def test_bank_roundtrip_and_split(self):
        bank = rollout.make_bank(FakeEnv, {"env_name": "PickPlaceCan"}, 3, 7, "test")
        self.assertEqual([e["id"] for e in bank["entries"]], [f"test-s7-000{i}" for i in range(3)])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bank.json")
            with open(p, "w") as f:
                json.dump(bank, f)
            self.assertEqual(rollout.load_bank(p)["entries"][0]["states"], [0.0])
            bank["split"] = "train"
            with open(p, "w") as f:
                json.dump(bank, f)
            with self.assertRaises(ValueError):
                rollout.load_bank(p)
        with self.assertRaises(ValueError):
            rollout.make_bank(FakeEnv, {}, 1, 0, "train")


def _dp_config():
    return {"algo": {
        "horizon": {"observation_horizon": 2, "action_horizon": 8, "prediction_horizon": 16},
        "ddpm": {"enabled": True, "num_train_timesteps": 100, "num_inference_timesteps": 100,
                 "beta_schedule": "squaredcos_cap_v2", "clip_sample": True, "prediction_type": "epsilon"},
        "ddim": {"enabled": False, "num_train_timesteps": 50, "num_inference_timesteps": 10,
                 "beta_schedule": "linear", "clip_sample": False, "set_alpha_to_one": True,
                 "steps_offset": 0, "prediction_type": "sample"}}}


class TestDiffusionConfig(unittest.TestCase):
    def test_ddim_override_copies_training_schedule(self):
        cfg = _dp_config()
        out = eval_config_dict(cfg, "ddim", 10, 8)
        ddim = out["algo"]["ddim"]
        self.assertEqual(cfg, _dp_config())  # input untouched
        self.assertTrue(ddim["enabled"])
        self.assertFalse(out["algo"]["ddpm"]["enabled"])
        self.assertEqual((ddim["num_train_timesteps"], ddim["beta_schedule"], ddim["clip_sample"],
                          ddim["prediction_type"], ddim["num_inference_timesteps"]),
                         (100, "squaredcos_cap_v2", True, "epsilon", 10))

    def test_limits(self):
        with self.assertRaises(ValueError):
            eval_config_dict(_dp_config(), "ddim", 101, 8)
        with self.assertRaises(ValueError):
            eval_config_dict(_dp_config(), "ddim", 10, 16)
        with self.assertRaises(ValueError):
            eval_config_dict(_dp_config(), "ddpm", 10, 8)
        self.assertEqual(eval_config_dict(_dp_config(), "ddim", 10, 15)["algo"]["horizon"]["action_horizon"], 15)

    def test_env_action_dim_rot6d(self):
        stats = {"pos": {"offset": np.zeros((1, 3))}, "rot": {"offset": np.zeros((1, 6))},
                 "grip": {"offset": np.zeros((1, 1))}}
        cfg = {"rot": {"format": "rot_6d"}}
        self.assertEqual(env_action_dim(["pos", "rot", "grip"], cfg, stats, 10), 7)

    def test_load_factory_spec(self):
        self.assertIs(load_factory("policy_study.contracts:ObsHistory"), ObsHistory)
        with self.assertRaises(ValueError):
            load_factory("no_colon")


def _rec(i, success, status="ok", train_seed=1, timing="comparable"):
    return {"initial_state_id": f"s{i}", "train_seed": train_seed, "episode_seed": i,
            "success": success, "status": status, "timing": timing, "method": "m",
            "sampler": "ddim", "steps": 10, "action_horizon": 8, "checkpoint_sha256": "c",
            "bank_sha256": "b", "horizon": 400, "split": "validation",
            "latency_s_per_call": [0.1 * (i + 1)], "nfe_per_call": [10]}


class TestMetrics(unittest.TestCase):
    def test_paired_difference(self):
        a = [_rec(i, True) for i in range(10)]
        b = [_rec(i, i < 5) for i in range(10)]
        r = metrics.paired_success_difference(a, b, n_boot=500)
        self.assertAlmostEqual(r["diff"], 0.5)
        self.assertLessEqual(r["ci_low"], 0.5)
        self.assertGreaterEqual(r["ci_high"], 0.5)

    def test_paired_refuses_errors_and_mismatch(self):
        a = [_rec(i, True) for i in range(3)]
        with self.assertRaises(ValueError):
            metrics.paired_success_difference(a, a[:2] + [_rec(2, False, status="error")])
        with self.assertRaises(ValueError):
            metrics.paired_success_difference(a, [_rec(i, True, train_seed=2) for i in range(3)])

    def test_group_latency_excludes_video_runs(self):
        recs = [_rec(0, True), _rec(1, False), _rec(2, True, timing="not_comparable_video"),
                _rec(3, True, train_seed=2)]
        rows = metrics.group_summary(recs, keys=("method", "train_seed"))
        self.assertEqual([r["train_seed"] for r in rows], [1, 2])
        self.assertAlmostEqual(rows[0]["latency_s_median"], 0.15)
        self.assertEqual(rows[0]["scheduled"], 3)


if __name__ == "__main__":
    unittest.main()
