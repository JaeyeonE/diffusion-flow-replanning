"""Experiment plans must be complete and collision-free before execution."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from policy_study.experiments import execute_plan, load_plan, preflight


TEMPLATE = Path(__file__).resolve().parents[1] / "configs" / "can_eval.json"


class TestExperimentPlans(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config_path = self.root / "configs" / "can.json"
        self.config_path.parent.mkdir()
        self.config = json.loads(TEMPLATE.read_text())

    def plan(self):
        self.config_path.write_text(json.dumps(self.config))
        return load_plan(self.config_path)

    def inputs(self, plan):
        plan.bank.parent.mkdir(parents=True, exist_ok=True)
        plan.bank.write_text(json.dumps({
            "format": "policy_study.bank.v1", "split": "test", "env_metadata": {},
            "entries": [{"id": "test-0", "states": [0.0], "model": "<xml/>"}]}))
        for run in plan.runs:
            run.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            run.checkpoint.write_bytes(b"checkpoint fixture")

    def diffusion_only(self):
        self.config["models"] = self.config["models"][:1]
        self.config["sampler_steps"] = [1, 4]

    def test_template_has_36_unique_conditions(self):
        plan = self.plan()
        self.assertEqual(len(plan.runs), 36)
        self.assertEqual(len({run.output for run in plan.runs}), 36)
        self.assertEqual(len({run.name for run in plan.runs}), 36)
        for run in plan.runs:
            self.assertIn("policy_study.cli", run.command)
            self.assertIn("--train-seed", run.command)
        self.assertFalse(plan.output_dir.exists())

    def test_k_h_changes_only_planned_conditions(self):
        self.config["sampler_steps"] = [4, 16]
        self.config["action_horizons"] = [2, 8]
        plan = self.plan()
        self.assertEqual(len(plan.runs), 24)
        self.assertEqual({r.command[r.command.index("--steps") + 1] for r in plan.runs}, {"4", "16"})
        self.assertEqual({r.command[r.command.index("--action-horizon") + 1] for r in plan.runs}, {"2", "8"})

    def test_paths_resolve_from_config_root_not_cwd(self):
        plan = self.plan()
        self.assertEqual(plan.root, self.root.resolve())
        self.assertEqual(plan.bank, (self.root / "runs" / "test.json").resolve())
        self.assertEqual(plan.runs[0].checkpoint, (self.root / "checkpoints" / "can" / "diffusion_seed0" / "checkpoint.pth").resolve())

    def test_missing_input_blocks_all_subprocesses(self):
        self.diffusion_only()
        plan = self.plan()
        with patch("policy_study.experiments.subprocess.run") as run:
            with self.assertRaises(FileNotFoundError):
                execute_plan(plan)
            run.assert_not_called()
        self.assertFalse(plan.output_dir.exists())

    def test_later_missing_checkpoint_blocks_first_condition(self):
        self.config["models"] = self.config["models"][:2]
        plan = self.plan()
        plan.bank.parent.mkdir(parents=True)
        plan.bank.write_text("{}")
        first = plan.runs[0].checkpoint
        first.parent.mkdir(parents=True)
        first.write_bytes(b"fixture")
        with patch("policy_study.experiments.subprocess.run") as run:
            with self.assertRaises(FileNotFoundError):
                execute_plan(plan)
            run.assert_not_called()

    def test_existing_output_or_sidecar_blocks_all_conditions(self):
        self.diffusion_only()
        plan = self.plan()
        self.inputs(plan)
        plan.output_dir.mkdir()
        for suffix in ("", ".meta.json"):
            with self.subTest(suffix=suffix):
                path = Path(str(plan.runs[-1].output) + suffix)
                path.write_text("preserved")
                with patch("policy_study.experiments.subprocess.run") as run:
                    with self.assertRaises(FileExistsError):
                        execute_plan(plan)
                    run.assert_not_called()
                self.assertEqual(path.read_text(), "preserved")
                path.unlink()

    def test_placeholder_and_noncallable_plugin_rejected(self):
        self.config["models"][3]["plugin"] = "REPLACE_WITH_FLOW_MODULE:factory"
        plan = self.plan()
        self.inputs(plan)
        with self.assertRaisesRegex(ValueError, "placeholder"):
            preflight(plan)
        self.config["models"] = self.config["models"][3:4]
        self.config["models"][0]["plugin"] = "sys:version"
        with self.assertRaisesRegex(TypeError, "callable"):
            preflight(self.plan())

    def test_failure_stops_before_next_condition(self):
        self.diffusion_only()
        plan = self.plan()
        self.inputs(plan)
        with patch("policy_study.experiments.subprocess.run",
                   return_value=subprocess.CompletedProcess([], 2)) as run:
            self.assertEqual(execute_plan(plan), 2)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.kwargs, {"cwd": plan.root, "shell": False})
            self.assertIsInstance(run.call_args.args[0], list)

    def test_valid_plan_runs_each_condition(self):
        self.diffusion_only()
        plan = self.plan()
        self.inputs(plan)
        with patch("policy_study.experiments.subprocess.run",
                   return_value=subprocess.CompletedProcess([], 0)) as run:
            self.assertEqual(execute_plan(plan), 0)
            self.assertEqual(run.call_count, 2)

    def test_duplicate_names_or_steps_rejected(self):
        original = copy.deepcopy(self.config)
        self.config["models"][1]["name"] = self.config["models"][0]["name"]
        with self.assertRaisesRegex(ValueError, "duplicate model"):
            self.plan()
        self.config = original
        self.config["sampler_steps"] = [4, 4]
        with self.assertRaisesRegex(ValueError, "duplicate values"):
            self.plan()

    def test_flow_without_plugin_and_unsafe_name_rejected(self):
        self.config["models"] = self.config["models"][3:4]
        del self.config["models"][0]["plugin"]
        with self.assertRaisesRegex(ValueError, "plugin"):
            self.plan()
        self.config["models"][0]["name"] = "../outside"
        with self.assertRaisesRegex(ValueError, "model name"):
            self.plan()


if __name__ == "__main__":
    unittest.main()
