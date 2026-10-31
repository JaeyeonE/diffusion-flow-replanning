"""Regression checks for mixing runs and overstating paired evidence."""
import copy
import unittest

from policy_study.metrics import group_summary, paired_success_difference


def record(i, **changes):
    out = {
        "initial_state_id": f"test-{i}", "episode_seed": i, "train_seed": 1,
        "status": "ok", "success": True, "method": "diffusion", "sampler": "ddim",
        "steps": 4, "action_horizon": 8, "checkpoint_sha256": "checkpoint-a",
        "bank_sha256": "bank-a", "horizon": 400, "split": "test",
        "nfe_per_call": [4], "latency_s_per_call": [0.01], "timing": "comparable",
    }
    out.update(changes)
    return out


class TestComparisonIntegrity(unittest.TestCase):
    def test_summary_separates_checkpoint_bank_and_horizon(self):
        records = [record(0), record(0, checkpoint_sha256="checkpoint-b"),
                   record(0, bank_sha256="bank-b"), record(0, horizon=200)]
        self.assertEqual(len(group_summary(records)), 4)

    def test_duplicate_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            group_summary([record(0), record(0)])

    def test_paired_conditions_allow_different_checkpoint_and_steps(self):
        a = [record(i) for i in range(4)]
        b = [record(i, checkpoint_sha256="checkpoint-b", steps=100, success=i < 2)
             for i in range(4)]
        result = paired_success_difference(a, b, n_boot=200)
        self.assertEqual(result["diff"], 0.5)
        self.assertFalse(result["equivalence_established"])

    def test_training_seeds_cannot_be_pooled(self):
        a = [record(0), record(1, train_seed=2)]
        with self.assertRaisesRegex(ValueError, "train_seed"):
            paired_success_difference(a, a)

    def test_mixed_conditions_and_missing_metadata_rejected(self):
        for field in ("checkpoint_sha256", "bank_sha256", "horizon", "sampler", "steps"):
            with self.subTest(field=field):
                a = [record(0), record(1)]
                a[1][field] = "different"
                with self.assertRaises(ValueError):
                    paired_success_difference(a, a)
        a = [record(0)]
        del a[0]["bank_sha256"]
        with self.assertRaisesRegex(ValueError, "bank_sha256"):
            paired_success_difference(a, a)

    def test_environment_pairing_and_artifact_failure(self):
        a = [record(0)]
        for field, value in (("bank_sha256", "bank-b"), ("horizon", 200),
                             ("split", "validation"), ("artifact_errors", ["disk full"])):
            with self.subTest(field=field):
                b = copy.deepcopy(a)
                b[0][field] = value
                with self.assertRaises(ValueError):
                    paired_success_difference(a, b)

    def test_identical_outcomes_do_not_prove_equivalence(self):
        a = [record(i) for i in range(50)]
        result = paired_success_difference(a, a, n_boot=100)
        self.assertTrue(result["degenerate_bootstrap"])
        self.assertFalse(result["equivalence_established"])

    def test_invalid_bootstrap_settings(self):
        for args in ({"n_boot": 0}, {"n_boot": 1.5}, {"alpha": 1.0}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                paired_success_difference([record(0)], [record(0)], **args)


if __name__ == "__main__":
    unittest.main()
