"""Failure paths of scripts/example_generate.py: nothing is written unless generation succeeds."""
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "example_generate.py")
SHAPES = {"object": (1, 2, 14), "robot0_eef_pos": (1, 2, 3), "robot0_eef_quat": (1, 2, 4),
          "robot0_gripper_qpos": (1, 2, 2), "initial_noise": (1, 16, 7)}


def run(*args):
    return subprocess.run([sys.executable, SCRIPT, *args], cwd=ROOT, capture_output=True, text=True)


class TestExampleGenerate(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name
        self.ckpt = os.path.join(d.name, "checkpoint.pth")
        open(self.ckpt, "wb").close()
        self.out = os.path.join(d.name, "out.npz")

    def write_input(self, **override):
        rng = np.random.default_rng(0)
        arrays = {k: rng.standard_normal(s).astype(np.float32) for k, s in SHAPES.items()}
        arrays.update(override)
        path = os.path.join(self.dir, "input.npz")
        np.savez(path, **arrays)
        return path

    def args(self, inp, method="flow"):
        return ("--method", method, "--checkpoint", self.ckpt, "--input", inp, "--output", self.out)

    def test_help_needs_no_torch(self):
        r = run("--help")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--reference", r.stdout)

    def test_bad_input_shape_is_rejected_before_loading(self):
        r = run(*self.args(self.write_input(robot0_eef_quat=np.zeros((1, 2, 3), np.float32))))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("robot0_eef_quat", r.stderr)
        self.assertFalse(os.path.exists(self.out))

    def test_missing_noise_key_is_rejected(self):
        path = os.path.join(self.dir, "input.npz")
        np.savez(path, **{k: np.zeros(s, np.float32) for k, s in SHAPES.items() if k != "initial_noise"})
        r = run(*self.args(path))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("initial_noise", r.stderr)
        self.assertFalse(os.path.exists(self.out))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_unloadable_checkpoint_writes_no_output(self):
        for method in ("diffusion", "flow"):
            with self.subTest(method=method):
                r = run(*self.args(self.write_input(), method))
                self.assertNotEqual(r.returncode, 0)
                self.assertFalse(os.path.exists(self.out))


if __name__ == "__main__":
    unittest.main()
