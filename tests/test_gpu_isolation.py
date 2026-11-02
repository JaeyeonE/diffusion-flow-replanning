"""Entry points must respect an explicit CUDA_VISIBLE_DEVICES and pass it to evaluation subprocesses.

No CUDA work is performed: CLI commands are stubbed and the plan subprocesses only report
their environment.
"""
import dataclasses
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from policy_study import cli
from policy_study.experiments import execute_plan, load_plan


TEMPLATE = Path(__file__).resolve().parents[1] / "configs" / "can_eval.json"
# Physical GPU 1, a GPU UUID, and an empty CPU-only assignment must all survive unchanged.
EXPLICIT_VALUES = ("1", "GPU-0b6c4e5a-1f2d-4c3b-9a8e-7d6f5e4c3b2a", "")
REPORT_ENV = ("import json, os, sys; "
              "json.dump(os.environ.get('CUDA_VISIBLE_DEVICES'), open(sys.argv[1], 'w'))")


class TestCliGpuEnvironment(unittest.TestCase):
    def run_main_capturing_env(self):
        seen = {}

        def fake_summarize(args):
            seen["value"] = os.environ.get("CUDA_VISIBLE_DEVICES")
            return 0

        # build_parser binds cmd_summarize at call time, so the stub runs instead of real work.
        with patch("policy_study.cli.cmd_summarize", side_effect=fake_summarize):
            self.assertEqual(cli.main(["summarize", "unused.jsonl"]), 0)
        return seen["value"]

    def test_explicit_value_is_preserved(self):
        for value in EXPLICIT_VALUES:
            with self.subTest(value=value), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": value}):
                self.assertEqual(self.run_main_capturing_env(), value)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], value)

    def test_defaults_to_gpu0_only_when_absent(self):
        with patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(self.run_main_capturing_env(), "0")

    def test_device_default_is_first_visible_gpu(self):
        args = cli.build_parser().parse_args(
            ["evaluate", "--checkpoint", "c", "--bank", "b", "--sampler", "ddim",
             "--steps", "1", "--action-horizon", "1", "--out", "o"])
        self.assertEqual(args.device, "cuda:0")

    def evaluate_args(self, device, out):
        return cli.build_parser().parse_args(
            ["evaluate", "--checkpoint", "c", "--bank", "b", "--sampler", "ddim", "--steps", "1",
             "--action-horizon", "1", "--horizon", "10", "--device", device, "--out", out])

    def test_physical_gpu_index_rejected_with_accurate_message(self):
        with patch("policy_study.cli.rollout.load_bank", return_value={"env_metadata": {}}):
            with self.assertRaises(ValueError) as ctx:
                cli.cmd_evaluate(self.evaluate_args("cuda:1", "unused.jsonl"))
        message = str(ctx.exception)
        self.assertIn("CUDA_VISIBLE_DEVICES", message)
        self.assertIn("first GPU visible", message)
        self.assertNotIn("assigned GPU 0", message)

    def test_cuda0_passes_device_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "existing.jsonl"
            out.write_text("")
            # Reaching the output-collision check proves the device was accepted, without
            # building an adapter or touching CUDA.
            for device in ("cuda:0", "cuda", "cpu"):
                with self.subTest(device=device), \
                        patch("policy_study.cli.rollout.load_bank", return_value={"env_metadata": {}}):
                    with self.assertRaises(FileExistsError):
                        cli.cmd_evaluate(self.evaluate_args(device, str(out)))


class TestExperimentGpuEnvironment(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config_path = self.root / "configs" / "can.json"
        self.config_path.parent.mkdir()
        self.config = json.loads(TEMPLATE.read_text())
        self.config["models"] = self.config["models"][:1]
        self.config["sampler_steps"] = [1, 4]

    def plan(self):
        self.config_path.write_text(json.dumps(self.config))
        plan = load_plan(self.config_path)
        plan.bank.parent.mkdir(parents=True, exist_ok=True)
        plan.bank.write_text(json.dumps({
            "format": "policy_study.bank.v1", "split": "test", "env_metadata": {},
            "entries": [{"id": "test-0", "states": [0.0], "model": "<xml/>"}]}))
        for run in plan.runs:
            run.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            run.checkpoint.write_bytes(b"checkpoint fixture")
        return plan

    def env_reporting_plan(self):
        """Same plan, but each condition is a real child process that records its environment."""
        plan = self.plan()
        runs = tuple(dataclasses.replace(
            run, command=(sys.executable, "-c", REPORT_ENV, str(run.output))) for run in plan.runs)
        return dataclasses.replace(plan, runs=runs)

    def child_values(self, plan):
        self.assertEqual(execute_plan(plan), 0)
        return [json.loads(run.output.read_text()) for run in plan.runs]

    def test_subprocesses_inherit_explicit_value(self):
        for value in EXPLICIT_VALUES:
            with self.subTest(value=value), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": value}):
                plan = self.env_reporting_plan()
                self.assertEqual(self.child_values(plan), [value] * len(plan.runs))
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], value)
                for run in plan.runs:
                    run.output.unlink()

    def test_subprocesses_default_to_gpu0_only_when_absent(self):
        with patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            plan = self.env_reporting_plan()
            self.assertEqual(self.child_values(plan), ["0"] * len(plan.runs))

    def test_generated_command_keeps_first_visible_gpu_device(self):
        plan = self.plan()
        for run in plan.runs:
            self.assertEqual(run.command[run.command.index("--device") + 1], "cuda:0")

    def test_physical_gpu_device_rejected_with_accurate_message(self):
        self.config["device"] = "cuda:1"
        with self.assertRaises(ValueError) as ctx:
            self.plan()
        self.assertIn("CUDA_VISIBLE_DEVICES", str(ctx.exception))
        self.assertNotIn("assigned GPU", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
