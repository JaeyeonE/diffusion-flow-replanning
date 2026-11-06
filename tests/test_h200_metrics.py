"""Fresh H8/H2 timing receipts: synthetic files, no GPU or simulator execution."""
import copy
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_replanning_metrics import all_success, runtime, sha, write_evidence, write_runner
from policy_study import replanning_metrics as rm
from experiment_tools.analysis.collect import collect


class TestSameEnvironmentMetrics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.new, self.base = self.root / "new", self.root / "reference"
        self.tasks = ("can",)
        self.sides = {}
        for h, root in ((2, self.new), (8, self.base)):
            write_runner(root, self.tasks, h=h, n=50, success_fn=all_success)
            self.sides[h] = collect(root, h, 50)[0]
        self.profile = {"gpu_uuid": "GPU-abc", "cpu_affinity": [0, 1, 2, 3],
                        "runtime": {k: runtime(2)[k] for k in rm.RUNTIME_VERSION_KEYS}}
        self.receipt = {
            "experiment_id": "1106_replanning-h200", "stage": "same_environment", "pass": True,
            "error": None, "plan_sha256": "a" * 64, "created_at": "2026-11-06T00:00:00Z",
            "profile": self.profile, "checks": []}
        for task, method, seed, k, h in itertools.product(self.tasks, rm.METHODS, rm.TRAIN_SEEDS, rm.STEPS, (2, 8)):
            cond = self.sides[h][task, method, seed, k]
            rc = cond["meta"]["run_config"]
            self.receipt["checks"].append({"task": task, "method": method, "train_seed": seed, "steps": k,
                "action_horizon": h, "episodes": 50, "bank_sha256": rc["bank_sha256"],
                "checkpoint_sha256": rc["checkpoint_sha256"], "jsonl_sha256": sha(cond["path"]),
                "meta_sha256": sha(cond["path"] + ".meta.json")})
        self.evidence = self.make_evidence()

    def make_evidence(self, receipt=None, mutate=None):
        def change(doc, folder):
            path = folder / "same_environment.json"
            path.write_text(json.dumps(receipt or self.receipt))
            doc["calibration"]["receipt"] = {"path": path.name, "sha256": sha(path)}
            for label in ("baseline", "new"):
                doc[label]["cpu_affinity"] = list(self.profile["cpu_affinity"])
            if mutate:
                mutate(doc)
        return write_evidence(self.root / "evidence", mutate=change)

    def report(self, **kwargs):
        return rm.analyze(self.new, self.base, expected_episodes=50, n_boot=10, tasks=self.tasks,
                          timing_evidence=self.evidence, baseline_role="current_environment", **kwargs)

    def test_complete_fresh_baseline_has_primary_success_and_measured_timing(self):
        report = self.report()
        self.assertEqual(report["status"], "complete", report["audit"])
        self.assertTrue(report["official_success_rate_comparison"])
        self.assertTrue(report["official_latency_comparison"], report["timing_evidence"])
        self.assertEqual(report["latency_gate"], rm.SAME_ENVIRONMENT_GATE)
        self.assertIn("fresh H8", report["baseline_h8"]["role"])
        self.assertNotIn("historical baseline", report["success_rate_note"])
        self.assertFalse(any("reused observationally" in s for s in report["limitations"]))
        self.assertEqual(len(report["timing_evidence"]["calibration"]["checks"]), 36)

    def test_full_five_task_matrix(self):
        for h, root in ((2, self.new), (8, self.base)):
            write_runner(root, rm.TASK_NAMES[1:], h=h, n=50, success_fn=all_success)
            self.sides[h] = collect(root, h, 50)[0]
        checks = []
        for h, conds in self.sides.items():
            for (task, method, seed, k), cond in conds.items():
                rc = cond["meta"]["run_config"]
                checks.append({"task": task, "method": method, "train_seed": seed, "steps": k,
                    "action_horizon": h, "episodes": 50, "bank_sha256": rc["bank_sha256"],
                    "checkpoint_sha256": rc["checkpoint_sha256"], "jsonl_sha256": sha(cond["path"]),
                    "meta_sha256": sha(cond["path"] + ".meta.json")})
        self.receipt["checks"] = checks
        self.make_evidence()
        report = rm.analyze(self.new, self.base, n_boot=10, timing_evidence=self.evidence,
                            baseline_role="current_environment")
        self.assertTrue(report["official_latency_comparison"], report["timing_evidence"])
        self.assertEqual(report["design"]["episodes_total"], 9000)

    def test_hash_matrix_runtime_and_profile_tampering_blocks_timing(self):
        changes = {
            "missing condition": lambda d: d["checks"].pop(),
            "duplicate condition": lambda d: d["checks"].append(dict(d["checks"][0])),
            "wrong hash": lambda d: d["checks"][0].update(jsonl_sha256="b" * 64),
            "wrong meta hash": lambda d: d["checks"][0].update(meta_sha256="b" * 64),
            "wrong bank": lambda d: d["checks"][0].update(bank_sha256="wrong"),
            "wrong episode count": lambda d: d["checks"][0].update(episodes=3),
            "wrong task": lambda d: d["checks"][0].update(task="square"),
            "wrong runtime": lambda d: d["profile"]["runtime"].update(torch="other"),
            "wrong UUID": lambda d: d["profile"].update(gpu_uuid="GPU-other"),
            "wrong affinity": lambda d: d["profile"].update(cpu_affinity=[9]),
            "missing profile": lambda d: d.pop("profile"),
            "failed receipt": lambda d: d.update(error="interrupted"),
            "wrong experiment": lambda d: d.update(experiment_id="other"),
            "invalid plan digest": lambda d: d.update(plan_sha256="not-a-sha"),
        }
        for label, change in changes.items():
            with self.subTest(label=label):
                receipt = copy.deepcopy(self.receipt)
                change(receipt)
                self.make_evidence(receipt=receipt)
                report = self.report()
                self.assertFalse(report["official_latency_comparison"], label)
                self.assertFalse(report["timing_evidence"]["valid"], label)
                self.assertTrue(report["official_success_rate_comparison"])

    def test_changed_file_invalidates_receipt_without_changing_success(self):
        cond = next(iter(self.sides[8].values()))
        path = Path(cond["path"])
        path.write_text(path.read_text() + "\n")  # valid JSONL, different artifact bytes
        report = self.report()
        self.assertEqual(report["status"], "complete")
        self.assertFalse(report["official_latency_comparison"])
        self.assertTrue(any("jsonl_sha256 mismatch" in r for r in report["timing_evidence"]["reasons"]))

    def test_current_and_historical_receipts_are_not_interchangeable(self):
        historical = rm.analyze(self.new, self.base, n_boot=10, tasks=self.tasks, timing_evidence=self.evidence)
        self.assertFalse(historical["official_latency_comparison"])
        self.assertTrue(any("requires --baseline-role" in r for r in historical["timing_evidence"]["reasons"]))
        self.evidence = write_evidence(self.root / "old-evidence")
        current = self.report()
        self.assertFalse(current["official_latency_comparison"])
        self.assertTrue(any("requires a same_environment receipt" in r for r in current["timing_evidence"]["reasons"]))

    def test_role_validation(self):
        with self.assertRaises(ValueError):
            rm.analyze(self.new, self.base, baseline_role="unknown")
        with self.assertRaises(ValueError):
            self.report(analysis_purpose="timing")


if __name__ == "__main__":
    unittest.main()
