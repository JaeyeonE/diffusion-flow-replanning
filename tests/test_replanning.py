"""1105_replanning-budget planning and launch gates. No GPU, simulator or real checkpoint.

The baseline is a synthetic tree of policy_study.cli outputs plus a copy of the evaluation
source; the evaluation subprocess and the runtime probe are replaced by fakes that write the
same .jsonl/.meta.json layout. numpy/torch are only needed by the tests that check artifacts
and the real H slice; those skip when unavailable.
"""
import contextlib
import importlib.util
import io
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from experiment_tools import common, design, evaluation  # noqa: E402
from experiment_tools.aga import launch as run  # noqa: E402
from experiment_tools.aga import plan as prep  # noqa: E402
from experiment_tools.aga import stages  # noqa: E402
from experiment_tools.baseline import check_baseline  # noqa: E402

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = HAS_NUMPY and importlib.util.find_spec("torch") is not None
TASK_ENV = {task: env for env, task in design.ENV_TO_TASK.items()}
HOST, GPU, GPU_UUID = "gpu-host", "Test GPU", "GPU-11111111-2222-3333-4444-555555555555"
GPU0_UUID = "GPU-00000000-aaaa-bbbb-cccc-dddddddddddd"   # synthetic GPU0 for gpu0_transport
NEW_FILE = "replanning_metrics.py"  # added after the baseline runs; never compared
RUNTIME = {"python": "3.11.15", "platform": "Linux-test", "numpy": "1.26.4", "torch": "2.7.1",
           "robomimic": "0.5.0", "robosuite": "1.5.1", "mujoco": "3.2.7", "diffusers": "0.11.1",
           "git_commit": "b9f423b", "git_diff": ""}


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*args, **kwargs)


def snapshot(root):
    return {str(p): (p.stat().st_mtime_ns, common.sha256_file(p)) for p in Path(root).rglob("*") if p.is_file()}


def fake_probe(python, cwd, env):  # cpu_affinity is absent from the baseline runtime and must not matter
    return dict({k: RUNTIME[k] for k in evaluation.RUNTIME_KEYS}, policy_study=str(Path(cwd) / "policy_study/__init__.py"),
                cpu_affinity=[4, 5, 6, 7])


def write_bank(path, split, env, ids, offset=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": "policy_study.bank.v1", "split": split, "seed": 10000,
                                "source": "env.reset", "env_metadata": env,
                                "entries": [{"id": sid, "states": [float(offset + i)], "model": "<xml/>",
                                             "ep_meta": None} for i, sid in enumerate(ids)]}))


def write_condition(out, rc, adapter_metadata, env, runtime, ids, latency=0.01, control_steps=11,
                    artifact_dir=None, status="complete"):
    """Same layout as policy_study.cli evaluate: episode JSONL + .meta.json."""
    h, k = rc["action_horizon"], rc["steps"]
    n_calls = math.ceil(control_steps / h)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for i, sid in enumerate(ids):
        rec = dict(rc, initial_state_id=sid, episode_seed=rc["base_seed"] + i, status="ok", success=i % 3 == 0,
                   control_steps=control_steps, termination="horizon", n_calls=n_calls,
                   nfe_per_call=[k] * n_calls, latency_s_per_call=[latency] * n_calls, error=None,
                   artifact_errors=[], nfe_total=k * n_calls, comparison_complete=True, split="test",
                   timing="comparable")
        if artifact_dir:
            import numpy as np
            Path(artifact_dir).mkdir(parents=True, exist_ok=True)
            path = Path(artifact_dir) / f"{sid}_seed{rec['episode_seed']}.npz"
            idx = np.arange(control_steps)
            np.savez_compressed(path, actions=np.zeros((control_steps, 7)), call_index=idx // h,
                                chunk_index=idx % h, states=np.zeros((control_steps + 1, 3)))
            rec["artifact"] = str(path)
        records.append(rec)
    out.write_text("".join(json.dumps(r) + "\n" for r in records))
    n = len(ids)
    meta = {"run_config": rc, "adapter_metadata": adapter_metadata, "env_metadata": env, "runtime": runtime,
            "status": status, "summary": {"attempted": n, "valid": n, "scheduled": n, "completed": n,
                                          "errors": 0, "artifact_errors": 0, "comparison_complete": True}}
    common.meta_path(out).write_text(json.dumps(meta))


class Baseline:
    """Synthetic 1102-like tree: 5 tasks x 2 methods x 3 seeds x K 1/4/8/16/50/100 at H=8,
    a copy of the evaluation source, validation banks, inventory and source manifest."""

    def __init__(self, tmp):
        self.tmp = Path(tmp)
        self.src = self.tmp / "src"
        for d in ("policy_study", "policy_models"):
            (self.src / d).mkdir(parents=True)
            for p in (ROOT / d).glob("*.py"):
                shutil.copy(p, self.src / d / p.name)
        files = {f"{d}/{p.name}": common.sha256_file(p) for d in ("policy_study", "policy_models")
                 for p in sorted((self.src / d).glob("*.py")) if p.name != NEW_FILE}
        self.runtime = dict(RUNTIME, implementation_sha256={
            rel.split("/")[1]: v for rel, v in files.items() if rel.startswith("policy_study/")})
        self.dir = self.tmp / "artifacts" / "1102_sampling-budget-multitask"
        self.vdir = self.tmp / "validation_banks"
        rows = []
        for task in design.TASKS:
            env = {"env_name": TASK_ENV[task], "type": 1, "env_version": "1.5.1",
                   "env_kwargs": {"control_freq": 20}}
            bank = self.dir / "banks" / f"{task}_test.json"
            ids = [f"test-s10000-{i:04d}" for i in range(50)]
            write_bank(bank, "test", env, ids)
            write_bank(self.vdir / task / "validation.json", "validation", env,
                       [f"val-s0-{i:04d}" for i in range(50)], offset=1000)
            for method, seed in itertools.product(design.METHODS, design.TRAIN_SEEDS):
                ckpt = self.tmp / "checkpoints" / task / f"{method}_seed{seed}" / "checkpoint.pth"
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                ckpt.write_bytes(f"{task}/{method}/{seed}".encode())
                sha = common.sha256_file(ckpt)
                rows.append({"task": task, "method": method, "train_seed": seed, "checkpoint": str(ckpt),
                             "sha256": sha})
                for k in (1, 4, 8, 16, 50, 100):
                    rc = {"method": method, "sampler": design.SAMPLERS[method], "steps": k, "action_horizon": 8,
                          "train_seed": seed, "checkpoint": str(ckpt), "checkpoint_sha256": sha,
                          "plugin": f"policy_study.handoff:{method}_factory", "bank": str(bank),
                          "bank_sha256": common.sha256_file(bank), "horizon": 700 if task in ("tool_hang", "transport") else 400,
                          "device": "cuda:0", "base_seed": 0}
                    am = {"task": task, "method": method, "checkpoint": str(ckpt), "checkpoint_sha256": sha,
                          "train_seed": seed, "env_metadata": env, "sampler": rc["sampler"], "steps": k,
                          "action_horizon": 8, "prediction_slice": [1, 9], "device": "cuda:0",
                          "sampler_grid": [99 - i * (100 // k) for i in range(k)], "start_timestep": 99}
                    write_condition(self.dir / "runs" / task / f"{method}_s{seed}_k{k}_h8.jsonl",
                                    rc, am, env, self.runtime, ids)
        self.inventory = self.dir / "checkpoint_inventory.json"
        self.inventory.write_text(json.dumps(rows))
        self.manifest = self.dir / "source_manifest.json"
        self.manifest.write_text(json.dumps({"gpu_uuid": GPU_UUID, "files": files}))
        self.exp_dir = self.tmp / "experiments" / stages.EXPERIMENT_ID

    def args(self, *extra):
        return ["--baseline-dir", str(self.dir), "--checkpoint-inventory", str(self.inventory),
                "--source-manifest", str(self.manifest), "--validation-bank-dir", str(self.vdir),
                "--source-root", str(self.src), "--baseline-host", HOST, "--baseline-gpu-name", GPU, *extra]

    def check(self):
        return check_baseline([self.dir], self.inventory, self.manifest, self.vdir, self.src)

    def meta(self, task="can", method="diffusion", seed=0, k=4):
        return self.dir / "runs" / task / f"{method}_s{seed}_k{k}_h8.jsonl.meta.json"


def edit_json(path, fn):
    doc = json.loads(Path(path).read_text())
    fn(doc)
    Path(path).write_text(json.dumps(doc))


class BaselineCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Baseline(tmp.name)


class TestPrepare(BaselineCase):
    def plan(self):
        return prep.build_plan(self.base.check(), {"host": HOST, "gpu_name": GPU, "gpu_uuid": GPU_UUID})[0]

    def test_condition_counts_and_scope(self):
        conds = self.plan()["conditions"]
        self.assertEqual(len({(c["stage"], c["name"]) for c in conds}), len(conds))
        by = {s: [c for c in conds if c["stage"] == s] for s in stages.STAGES}
        self.assertEqual({s: (len(v), sum(c["episodes"] for c in v)) for s, v in by.items()},
                         {"validation": (30, 90), "calibration": (6, 18), "main": (90, 4500)})
        main = by["main"]
        self.assertEqual({c["task"] for c in main}, set(design.TASKS))
        self.assertEqual({(c["method"], c["sampler"]) for c in main}, {("diffusion", "ddim"), ("flow", "euler")})
        self.assertEqual({c["train_seed"] for c in main}, {0, 1, 2})
        self.assertEqual({c["steps"] for c in main}, {1, 4, 16})
        self.assertEqual({c["action_horizon"] for c in main}, {2})
        self.assertTrue(all(c["warmup_calls"] == 10 and c["episodes"] == 50 for c in main))
        val, cal = by["validation"], by["calibration"]
        self.assertEqual({(c["task"], c["method"], c["train_seed"], c["steps"], c["action_horizon"]) for c in val},
                         set(itertools.product(design.TASKS, design.METHODS, (0,), (1, 4, 16), (2,))))
        self.assertTrue(all(c["artifact_dir"] and c["bank_ids"][0] == "val-s0-0000" for c in val))
        self.assertEqual({(c["task"], c["train_seed"], c["action_horizon"]) for c in cal}, {("can", 0, 8)})
        self.assertEqual({c["steps"] for c in cal}, {1, 4, 16})
        self.assertTrue(all(c["bank_ids"] == [f"test-s10000-{i:04d}" for i in range(3)] for c in cal))

    def test_main_differs_from_baseline_only_in_h(self):
        for c in (c for c in self.plan()["conditions"] if c["stage"] == "main"):
            base = common.read_json(c["baseline"]["meta"])["run_config"]
            self.assertEqual(base["action_horizon"], 8)
            for key in stages.SAME_AS_BASELINE + ("bank", "bank_sha256"):
                self.assertEqual(c[key], base[key], (c["name"], key))
            self.assertEqual(c["action_horizon"], 2)

    def test_dry_run_is_read_only(self):
        before = snapshot(self.base.tmp)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(prep.main(self.base.args()), 0)
        self.assertIn("90 conditions,  4500 episodes", out.getvalue())
        self.assertEqual(snapshot(self.base.tmp), before)
        self.assertFalse(self.base.exp_dir.exists())

    def test_write_plan_only_into_new_named_directory(self):
        before = snapshot(self.base.tmp)
        self.assertEqual(quiet(prep.main, self.base.args("--write-plan", str(self.base.exp_dir))), 0)
        plan = json.loads((self.base.exp_dir / "plan.json").read_text())
        self.assertEqual(plan["experiment_id"], stages.EXPERIMENT_ID)
        for c in plan["conditions"]:
            if c["stage"] != "main":
                self.assertEqual(common.sha256_file(self.base.exp_dir / c["bank"]), c["bank_sha256"])
        written = snapshot(self.base.exp_dir)
        self.assertEqual(quiet(prep.main, self.base.args("--write-plan", str(self.base.exp_dir))), 1)
        self.assertEqual(snapshot(self.base.exp_dir), written)
        for bad in (self.base.tmp / "experiments" / "1105_other", self.base.dir / "x" / stages.EXPERIMENT_ID,
                    self.base.src / stages.EXPERIMENT_ID):
            self.assertEqual(quiet(prep.main, self.base.args("--write-plan", str(bad))), 1)
            self.assertFalse(bad.exists())
        self.assertEqual({k: v for k, v in snapshot(self.base.tmp).items() if stages.EXPERIMENT_ID not in k}, before)


class TestBaselineIntegrity(unittest.TestCase):
    def blocked(self, mutate, pattern):
        with tempfile.TemporaryDirectory() as tmp:
            base = Baseline(tmp)
            mutate(base)
            with self.assertRaisesRegex(common.BlockedError, pattern):
                base.check()

    def test_mismatches_block(self):
        cases = {
            "checkpoint changed": lambda b: (b.tmp / "checkpoints/lift/flow_seed1/checkpoint.pth").write_bytes(b"x"),
            "bank changed": lambda b: (b.dir / "banks/square_test.json").write_text(
                (b.dir / "banks/square_test.json").read_text() + " "),
            "49 episodes": lambda b: Path(str(b.meta())[:-10]).write_text(
                "".join(Path(str(b.meta())[:-10]).read_text().splitlines(True)[:49])),
            "status started": lambda b: edit_json(b.meta(), lambda m: m.update(status="started")),
            "episode error": lambda b: edit_json(b.meta(), lambda m: m["summary"].update(errors=1, valid=49)),
            "missing condition": lambda b: (b.meta().unlink(), Path(str(b.meta())[:-10]).unlink()),
            "video timing": lambda b: Path(str(b.meta())[:-10]).write_text(
                Path(str(b.meta())[:-10]).read_text().replace('"comparable"', '"not_comparable_video_or_no_warmup"')),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                self.blocked(mutate, "baseline incomplete or ambiguous")

    def test_duplicate_complete_baseline_is_ambiguous(self):
        def duplicate(b):
            src = Path(str(b.meta())[:-10])
            shutil.copy(src, b.dir / "copy.jsonl")
            shutil.copy(b.meta(), b.dir / "copy.jsonl.meta.json")
        self.blocked(duplicate, "2 complete")

    def test_source_and_model_hashes(self):
        row = lambda **kw: (lambda b: edit_json(b.inventory, lambda rows: rows[7].update(kw)))
        append = lambda rel: (lambda b: (b.src / rel).write_text((b.src / rel).read_text() + "\n# edit\n"))
        cases = {
            "inventory sha": (row(sha256="0" * 64), "checkpoint_inventory"),
            "inventory path": (row(checkpoint="/elsewhere/checkpoint.pth"), "checkpoint_inventory"),
            "inventory 29 rows": (lambda b: edit_json(b.inventory, lambda rows: rows.pop()), "list of 30"),
            "model source": (append("policy_models/flow.py"), "policy_models/flow.py"),
            "policy source": (append("policy_study/rollout.py"), "policy_study/rollout.py"),
            "manifest hash": (lambda b: edit_json(b.manifest, lambda m: m["files"].update(
                {"policy_models/diffusion.py": "0" * 64})), "policy_models/diffusion.py"),
            "baseline impl hash": (lambda b: edit_json(b.meta(task="lift", k=16), lambda m: m["runtime"][
                "implementation_sha256"].update({"rollout.py": "0" * 64})), "rollout.py"),
            "no gpu uuid": (lambda b: edit_json(b.manifest, lambda m: m.pop("gpu_uuid")), "gpu_uuid"),
        }
        for name, (mutate, pattern) in cases.items():
            with self.subTest(name):
                self.blocked(mutate, pattern)
        with tempfile.TemporaryDirectory() as tmp:  # new analysis/orchestration files are not compared
            base = Baseline(tmp)
            (base.src / "policy_study" / "new_analysis.py").write_text("x = 1\n")
            append(f"policy_study/{NEW_FILE}")(base)
            self.assertNotIn(f"policy_study/{NEW_FILE}", base.check()["code_sha256"])

    def test_validation_bank_disjoint_and_env(self):
        test_states = lambda b: json.loads((b.dir / "banks/square_test.json").read_text())["entries"][4]["states"]
        cases = {
            "overlap": (lambda b: edit_json(b.vdir / "square/validation.json", lambda v: v["entries"][10].update(
                states=test_states(b))), "overlap"),
            "env": (lambda b: edit_json(b.vdir / "lift/validation.json", lambda v: v["env_metadata"].update(
                env_version="0")), "env_metadata"),
            "split": (lambda b: edit_json(b.vdir / "can/validation.json", lambda v: v.update(split="test")), "split"),
            "missing": (lambda b: (b.vdir / "transport/validation.json").unlink(), "missing"),
            "horizon": (lambda b: edit_json(b.meta(task="lift", k=16), lambda m: m["run_config"].update(
                horizon=401)), "disagree"),
        }
        for name, (mutate, pattern) in cases.items():
            with self.subTest(name):
                self.blocked(mutate, pattern)


class RunCase(BaselineCase):
    WORKER = "single_gpu"

    def setUp(self):
        super().setUp()
        extra = ()
        if self.WORKER != "single_gpu":  # each worker plan gets its own root
            self.base.exp_dir = self.base.tmp / "experiments" / self.WORKER / stages.EXPERIMENT_ID
            extra = ("--worker", self.WORKER)
        if self.WORKER == "gpu0_transport":
            extra += ("--transport-gpu-uuid", GPU0_UUID)
        self.assertEqual(quiet(prep.main, self.base.args(*extra, "--write-plan", str(self.base.exp_dir))), 0)
        self.plan_path = self.base.exp_dir / "plan.json"
        self.plan = json.loads(self.plan_path.read_text())
        self.gpu_uuid = self.plan["execution_hardware"]["gpu_uuid"]
        self.alloc = self.base.tmp / "gpu_allocation.json"
        self.write_alloc()
        self.environ = {"CUDA_VISIBLE_DEVICES": self.gpu_uuid, "PATH": "/usr/bin"}
        self.calls = []

    def write_alloc(self, **changes):
        doc = {"experiment_id": stages.EXPERIMENT_ID, "host": HOST, "gpu_uuid": self.gpu_uuid, "exclusive": True,
               "confirmed_by": "jyheo", "expires_at": "2999-01-01T00:00:00Z"}
        doc.update(changes)
        self.alloc.write_text(json.dumps(doc))

    def stage(self, stage):
        return [c for c in self.plan["conditions"] if c["stage"] == stage]

    def cond(self, out):
        exp = self.base.exp_dir.resolve()
        return next(c for c in self.plan["conditions"] if str(evaluation.resolve(exp, c["out"])) == out)

    def fake_output(self, cond, latency=0.01, exit_receipt=True):
        exp = self.base.exp_dir.resolve()
        base = common.read_json(cond["baseline"]["meta"])
        rc = {k: cond[k] for k in evaluation.RUN_KEYS}
        rc["bank"] = str(evaluation.resolve(exp, cond["bank"]))
        h = cond["action_horizon"]
        am = dict(base["adapter_metadata"], action_horizon=h, prediction_slice=[1, 1 + h])
        art = evaluation.resolve(exp, cond["artifact_dir"]) if cond["artifact_dir"] else None
        write_condition(evaluation.resolve(exp, cond["out"]), rc, am, base["env_metadata"], base["runtime"],
                        cond["bank_ids"], latency=latency, artifact_dir=art)
        if exit_receipt:  # as left by a finished launch
            log, ext = evaluation.log_paths(cond, exp)
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("")
            ext.write_text(json.dumps({"returncode": 0}))

    def runner(self, latency=0.01, codes=()):
        codes = list(codes)

        def fake(cmd, cwd, env, shell, stdout, stderr):
            self.calls.append((cmd, env, cwd, shell))
            cond = self.cond(cmd[cmd.index("--out") + 1])
            code = codes.pop(0) if codes else 0
            out = evaluation.resolve(self.base.exp_dir.resolve(), cond["out"])
            if code == 2:  # crashed mid-condition: started metadata, no episodes
                out.write_text("")
                common.meta_path(out).write_text(json.dumps({"status": "started"}))
            elif code == 0:
                self.fake_output(cond, latency, exit_receipt=False)
            return subprocess.CompletedProcess(cmd, code)
        return fake

    def execute(self, stage, runner=None, alloc=True, environ=None, hostname=HOST):
        return quiet(run.execute, self.plan_path, stage, str(self.alloc) if alloc else None,
                     python=sys.executable, runner=runner or self.runner(), probe=fake_probe,
                     environ=self.environ if environ is None else environ, hostname=hostname)


class TestLaunchGates(RunCase):
    def test_allocation_required_and_checked(self):
        cases = [({"alloc": False}, "gpu-allocation"),
                 ({"environ": {}}, "CUDA_VISIBLE_DEVICES"),
                 ({"environ": {"CUDA_VISIBLE_DEVICES": "1"}}, "CUDA_VISIBLE_DEVICES"),
                 ({"environ": {"CUDA_VISIBLE_DEVICES": GPU_UUID + ",GPU-2"}}, "CUDA_VISIBLE_DEVICES"),
                 ({"hostname": "other"}, "host")]
        for kw, pattern in cases:
            with self.subTest(kw=kw), self.assertRaisesRegex(common.BlockedError, pattern):
                self.execute("validation", **kw)
        for change, pattern in (({"exclusive": False}, "exclusive"), ({"confirmed_by": ""}, "confirmed_by"),
                                ({"experiment_id": "1102"}, "experiment_id"), ({"gpu_uuid": "GPU-x"}, "gpu_uuid"),
                                ({"expires_at": "2000-01-01T00:00:00Z"}, "expires_at"),
                                ({"expires_at": "2999-01-01T00:00:00"}, "expires_at"),
                                ({"expires_at": "2999-01-01T09:00:00+09:00"}, "expires_at"),
                                ({"expires_at": None}, "expires_at")):
            self.write_alloc(**change)
            with self.subTest(change=change), self.assertRaisesRegex(common.BlockedError, pattern):
                self.execute("validation")
        self.assertEqual(self.calls, [])
        self.assertFalse((self.base.exp_dir / "validation" / "outputs").exists())

    def test_receipt_gates_reaudit_and_reject_errors(self):
        receipt = self.base.exp_dir / "validation_receipt.json"
        for stage in ("calibration", "main"):
            with self.subTest(stage), self.assertRaisesRegex(common.BlockedError, "validation_receipt"):
                self.execute(stage)
        sha = common.sha256_file(self.plan_path)
        receipt.write_text(json.dumps({"experiment_id": stages.EXPERIMENT_ID, "stage": "validation", "pass": True,
                                       "plan_sha256": sha, "checks": []}))
        with self.assertRaisesRegex(common.BlockedError, "validation not complete"):  # pass:true is not trusted
            self.execute("calibration")
        receipt.write_text(json.dumps({"experiment_id": stages.EXPERIMENT_ID, "stage": "validation", "pass": True,
                                       "plan_sha256": sha, "checks": [], "error": "x"}))
        with self.assertRaisesRegex(common.BlockedError, "not a passing"):
            self.execute("calibration")
        self.assertEqual(self.calls, [])

    def test_existing_lock_blocks(self):
        (self.base.exp_dir / evaluation.LOCK_NAME).write_text("{}")
        with self.assertRaisesRegex(common.BlockedError, "lock"):
            self.execute("validation")
        self.assertEqual(self.calls, [])

    def test_source_checkpoint_or_protected_change_blocks(self):
        def mutated(path, pattern):
            path = Path(path)
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.subTest(str(path)), self.assertRaisesRegex(common.BlockedError, pattern):
                self.execute("validation")
            path.write_bytes(original)
        cond = self.stage("validation")[0]
        mutated(self.base.src / "policy_study/rollout.py", "source changed")
        mutated(self.base.src / "policy_models/flow.py", "source changed")
        mutated(cond["checkpoint"], "checkpoint")
        mutated(cond["baseline"]["jsonl"], "protected baseline")
        mutated(self.base.vdir / "can/validation.json", "protected input")
        self.assertEqual(self.calls, [])

    def test_log_symlink_into_protected_dir_blocks(self):
        protected = self.base.dir / "runs" / "can"
        before = snapshot(self.base.dir)
        logs = self.base.exp_dir / "validation" / "logs"
        logs.parent.mkdir(parents=True, exist_ok=True)
        logs.symlink_to(protected, target_is_directory=True)
        with self.assertRaisesRegex(common.BlockedError, "is outside"):
            self.execute("validation")
        self.assertEqual(self.calls, [])
        self.assertEqual(snapshot(self.base.dir), before)

    def test_malformed_matrix_blocks(self):
        cases = {
            "dropped": lambda p: p["conditions"].pop(),
            "episodes": lambda p: p["conditions"][-1].update(episodes=49),
            "horizon": lambda p: self.stage_of(p, "validation")[0].update(action_horizon=8),
            "k": lambda p: self.stage_of(p, "calibration")[0].update(steps=8),
            "out escapes": lambda p: p["conditions"][-1].update(out="../../x.jsonl"),
            "bank ids": lambda p: p["conditions"][0]["bank_ids"].pop(),
        }
        original = self.plan_path.read_text()
        for name, mutate in cases.items():
            edit_json(self.plan_path, mutate)
            with self.subTest(name), self.assertRaisesRegex(common.BlockedError, "matrix|malformed"):
                run.load_plan(self.plan_path)
            self.plan_path.write_text(original)

    def test_plan_before_worker_split_loads(self):
        edit_json(self.plan_path, lambda p: (p.pop("worker"), p.pop("execution_hardware")))
        plan, _, _ = run.load_plan(self.plan_path)
        self.assertEqual((plan["worker"], plan["execution_hardware"]["gpu_uuid"]), ("single_gpu", GPU_UUID))
        edit_json(self.plan_path, lambda p: p.update(transport_gpu_uuid=GPU0_UUID))
        with self.assertRaisesRegex(common.BlockedError, "only to gpu0_transport"):
            run.load_plan(self.plan_path)

    @staticmethod
    def stage_of(plan, stage):
        return [c for c in plan["conditions"] if c["stage"] == stage]


class TestResume(RunCase):
    """Launch/resume mechanics on the calibration stage; its receipt gate is tested above."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(run, "check_receipts")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_fixed_settings_sequential_and_skip_complete(self):
        cal = self.stage("calibration")
        self.fake_output(cal[0])
        self.assertEqual(self.execute("calibration"), 0)
        self.assertEqual(len(self.calls), len(cal) - 1)
        for cmd, env, cwd, shell in self.calls:
            self.assertEqual({k: env[k] for k in design.FIXED_ENV}, design.FIXED_ENV)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], GPU_UUID)
            self.assertEqual(cwd, str(self.base.src.resolve()))
            self.assertEqual(cmd[cmd.index("--warmup-calls") + 1], "10")
            self.assertEqual(cmd[cmd.index("--action-horizon") + 1], "8")
            self.assertNotIn("--video-dir", cmd)
            self.assertFalse(shell)
            self.assertEqual(cmd[:4], [sys.executable, "-m", "policy_study.cli", "evaluate"])
        self.assertFalse((self.base.exp_dir / evaluation.LOCK_NAME).exists())
        self.calls.clear()
        self.assertEqual(self.execute("calibration"), 0)
        self.assertEqual(self.calls, [])

    def test_partial_interrupted_or_stray_output_blocks_before_any_launch(self):
        cond = self.stage("calibration")[3]
        out = evaluation.resolve(self.base.exp_dir, cond["out"])
        out.parent.mkdir(parents=True)
        common.meta_path(out).write_text(json.dumps({"status": "started"}))
        with self.assertRaisesRegex(common.BlockedError, "partial"):
            self.execute("calibration")
        common.meta_path(out).unlink()
        log, _ = evaluation.log_paths(cond, self.base.exp_dir)
        log.parent.mkdir(parents=True)
        log.write_text("")  # launcher killed before writing the exit receipt
        with self.assertRaisesRegex(common.BlockedError, "without an exit receipt"):
            self.execute("calibration")
        log.unlink()
        (out.parent / "manual.jsonl").write_text("")
        with self.assertRaisesRegex(common.BlockedError, "unexpected"):
            self.execute("calibration")
        self.assertEqual(self.calls, [])

    def test_complete_but_inconsistent_output_blocks(self):
        cond = self.stage("calibration")[0]  # K=1
        self.fake_output(cond)
        out = evaluation.resolve(self.base.exp_dir, cond["out"])
        out.write_text("".join(out.read_text().splitlines(True)[:2]))
        with self.assertRaisesRegex(common.BlockedError, "2 episodes"):
            self.execute("calibration")
        self.fake_output(cond)
        meta = common.meta_path(out)
        meta.write_text(meta.read_text().replace('"steps": 1,', '"steps": 4,', 1))
        with self.assertRaisesRegex(common.BlockedError, "run_config.steps"):
            self.execute("calibration")
        self.assertEqual(self.calls, [])

    def test_allocation_expiry_blocks_next_condition(self):
        inner = self.runner()

        def expiring(*args, **kwargs):
            result = inner(*args, **kwargs)
            self.write_alloc(expires_at="2000-01-01T00:00:00Z")
            return result
        with self.assertRaisesRegex(common.BlockedError, "expires_at"):
            self.execute("calibration", runner=expiring)
        self.assertEqual(len(self.calls), 1)
        self.assertFalse((self.base.exp_dir / evaluation.LOCK_NAME).exists())

    def test_failed_launch_blocks_resume_without_retry(self):
        for codes, failed in (([0, 2], 1), ([1], 0)):  # crash after started meta / nonzero before any output
            with self.subTest(codes=codes):
                shutil.rmtree(self.base.exp_dir / "calibration" / "outputs", ignore_errors=True)
                shutil.rmtree(self.base.exp_dir / "calibration" / "logs", ignore_errors=True)
                self.calls.clear()
                code = codes[-1]
                with self.assertRaisesRegex(common.BlockedError, f"exit {code}"):
                    self.execute("calibration", runner=self.runner(codes=codes))
                self.assertEqual(len(self.calls), len(codes))
                self.assertFalse((self.base.exp_dir / evaluation.LOCK_NAME).exists())
                log, ext = evaluation.log_paths(self.stage("calibration")[failed], self.base.exp_dir)
                self.assertTrue(log.is_file())
                self.assertEqual(json.loads(ext.read_text())["returncode"], code)
                kept = snapshot(self.base.exp_dir / "calibration")
                self.calls.clear()
                with self.assertRaisesRegex(common.BlockedError, f"previous launch exit {code}"):
                    self.execute("calibration")
                self.assertEqual(self.calls, [])
                self.assertEqual(snapshot(self.base.exp_dir / "calibration"), kept)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class TestStageSequence(RunCase):
    def validation(self):
        self.assertEqual(self.execute("validation"), 0)
        self.assertEqual(quiet(run.write_receipt, self.plan_path, "validation"), 0)

    def test_validation_calibration_receipts_then_main(self):
        self.validation()
        self.assertEqual(len(self.calls), 30)
        self.assertTrue(all("--artifact-dir" in cmd and cmd[cmd.index("--action-horizon") + 1] == "2"
                            for cmd, *_ in self.calls))
        self.assertEqual(self.execute("calibration"), 0)
        self.assertEqual(quiet(run.write_receipt, self.plan_path, "calibration"), 0)
        receipt = json.loads((self.base.exp_dir / "calibration_receipt.json").read_text())
        self.assertEqual((receipt["latency_tolerance"], receipt["checks"][0]["task"], receipt["checks"][0]["n_scenes"]),
                         (0.10, "can", 3))
        with self.assertRaisesRegex(common.BlockedError, "already exists"):
            quiet(run.write_receipt, self.plan_path, "calibration")
        self.calls.clear()
        self.assertEqual(self.execute("main"), 0)
        self.assertEqual(len(self.calls), 90)
        outs = sorted((self.base.exp_dir / "main" / "outputs").glob("*.jsonl"))
        self.assertEqual(sum(len(p.read_text().splitlines()) for p in outs), 4500)
        self.assertEqual(quiet(run.status, self.plan_path, "main"), 0)
        edit_json(self.base.exp_dir / "calibration_receipt.json", lambda r: r["checks"][0].update(ratio=1.0001))
        with self.assertRaisesRegex(common.BlockedError, "stale"):
            self.execute("main")

    def test_validation_receipt_rejects_wrong_replanning_cadence(self):
        self.assertEqual(self.execute("validation"), 0)
        cond = self.stage("validation")[0]
        art = next(evaluation.resolve(self.base.exp_dir, cond["artifact_dir"]).glob("*.npz"))
        import numpy as np
        idx = np.arange(11)
        np.savez_compressed(art, actions=np.zeros((11, 7)), call_index=idx // 8, chunk_index=idx % 8,
                            states=np.zeros((12, 3)))
        with self.assertRaisesRegex(common.BlockedError, "2 actions per new observation"):
            quiet(run.write_receipt, self.plan_path, "validation")
        self.assertFalse((self.base.exp_dir / "validation_receipt.json").exists())

    def test_calibration_receipt_rejects_latency_drift(self):
        self.validation()
        self.assertEqual(self.execute("calibration", runner=self.runner(latency=0.0115)), 0)
        with self.assertRaisesRegex(common.BlockedError, "outside"):
            quiet(run.write_receipt, self.plan_path, "calibration")
        self.assertFalse((self.base.exp_dir / "calibration_receipt.json").exists())


def stage_counts(plan):
    out = {}
    for c in plan["conditions"]:
        n, e = out.get(c["stage"], (0, 0))
        out[c["stage"]] = (n + 1, e + c["episodes"])
    return out


class TestWorkerPlans(BaselineCase):
    def plans(self):
        baseline = self.base.check()
        hw = {"host": HOST, "gpu_name": GPU, "gpu_uuid": GPU_UUID}
        return {w: prep.build_plan(baseline, hw, w, transport_gpu_uuid=GPU0_UUID if w == "gpu0_transport" else None)[0]
                for w in stages.WORKERS}

    def test_worker_counts_hardware_and_disjoint_main(self):
        plans = self.plans()
        self.assertEqual({w: stage_counts(p) for w, p in plans.items()}, {
            "single_gpu": {"validation": (30, 90), "calibration": (6, 18), "main": (90, 4500)},
            "gpu0_transport": {"validation": (6, 18), "timing_replay": (18, 900), "main": (18, 900)},
            "gpu1_other": {"validation": (24, 72), "calibration": (6, 18), "main": (72, 3600)}})
        self.assertFalse(hasattr(stages, "GPU0_UUID"))
        self.assertEqual({w: p.get("transport_gpu_uuid") for w, p in plans.items()},
                         {"single_gpu": None, "gpu0_transport": GPU0_UUID, "gpu1_other": None})
        self.assertEqual({w for w, p in plans.items() if "transport_gpu_uuid" in p}, {"gpu0_transport"})
        for w, p in plans.items():
            uuid = GPU0_UUID if w == "gpu0_transport" else GPU_UUID
            self.assertEqual((p["worker"], p["baseline_hardware"], p["execution_hardware"]),
                             (w, {"host": HOST, "gpu_name": GPU, "gpu_uuid": GPU_UUID},
                              {"host": HOST, "gpu_name": GPU, "gpu_uuid": uuid}))
        tasks = {w: {s: {c["task"] for c in p["conditions"] if c["stage"] == s} for s in stages.worker_stages(w)}
                 for w, p in plans.items()}
        other = set(design.TASKS) - {"transport"}
        self.assertEqual(tasks["gpu0_transport"], {s: {"transport"} for s in ("validation", "timing_replay", "main")})
        self.assertEqual(tasks["gpu1_other"], {"validation": other, "calibration": {"can"}, "main": other})
        main = {w: {c["name"]: c for c in p["conditions"] if c["stage"] == "main"} for w, p in plans.items()}
        self.assertFalse(set(main["gpu0_transport"]) & set(main["gpu1_other"]))
        self.assertEqual(len(main["single_gpu"]), 90)
        self.assertEqual({**main["gpu0_transport"], **main["gpu1_other"]}, main["single_gpu"])
        info = plans["gpu0_transport"]["tasks"]["transport"]
        replay = [c for c in plans["gpu0_transport"]["conditions"] if c["stage"] == "timing_replay"]
        self.assertEqual({(c["method"], c["train_seed"], c["steps"], c["action_horizon"], c["episodes"]) for c in replay},
                         set(itertools.product(design.METHODS, (0, 1, 2), (1, 4, 16), (8,), (50,))))
        for c in replay:
            self.assertEqual((c["bank"], c["bank_sha256"], c["bank_ids"], c["artifact_dir"]),
                             (info["bank"], info["bank_sha256"], [f"test-s10000-{i:04d}" for i in range(50)], None))
            self.assertEqual(c["out"], f"timing_replay/outputs/{c['name']}.jsonl")
            twin = main["single_gpu"][c["name"].replace("_h8", "_h2")]
            self.assertEqual({k: c[k] for k in stages.SAME_AS_BASELINE}, {k: twin[k] for k in stages.SAME_AS_BASELINE})

    def test_unknown_worker_blocks(self):
        with self.assertRaises(SystemExit):
            quiet(prep.main, self.base.args("--worker", "gpu2"))
        with self.assertRaisesRegex(common.BlockedError, "unknown worker"):
            prep.build_plan(self.base.check(), {"host": HOST, "gpu_name": GPU, "gpu_uuid": GPU_UUID}, "gpu2")

    def test_transport_gpu_uuid_required_valid_and_only_for_gpu0(self):
        baseline, hw = self.base.check(), {"host": HOST, "gpu_name": GPU, "gpu_uuid": GPU_UUID}
        bad = {"absent": (None, "needs --transport-gpu-uuid"), "empty": ("", "full physical"),
               "index": ("0", "full physical"), "short": ("GPU-x", "full physical"),
               "no prefix": (GPU0_UUID[4:], "full physical"), "list": (f"{GPU0_UUID},{GPU_UUID}", "full physical"),
               "MIG": ("MIG-00000000-aaaa-bbbb-cccc-dddddddddddd", "full physical"),
               "baseline GPU": (GPU_UUID, "baseline GPU")}
        for name, (uuid, pattern) in bad.items():
            with self.subTest(name), self.assertRaisesRegex(common.BlockedError, pattern):
                prep.build_plan(baseline, hw, "gpu0_transport", transport_gpu_uuid=uuid)
        for w in ("single_gpu", "gpu1_other"):
            with self.subTest(w), self.assertRaisesRegex(common.BlockedError, "only to gpu0_transport"):
                prep.build_plan(baseline, hw, w, transport_gpu_uuid=GPU0_UUID)
        exp = self.base.tmp / "experiments" / "x" / stages.EXPERIMENT_ID
        for extra in (("--worker", "gpu0_transport"), ("--worker", "gpu0_transport", "--transport-gpu-uuid", "GPU-x"),
                      ("--transport-gpu-uuid", GPU0_UUID), ("--worker", "gpu1_other", "--transport-gpu-uuid", GPU0_UUID)):
            with self.subTest(extra):
                self.assertEqual(quiet(prep.main, self.base.args(*extra, "--write-plan", str(exp))), 1)
                self.assertFalse(exp.exists())

    def test_standard_workers_independent_of_transport_uuid(self):
        baseline, hw = self.base.check(), {"host": HOST, "gpu_name": GPU, "gpu_uuid": GPU_UUID}
        for w in ("single_gpu", "gpu1_other"):
            with self.subTest(w):
                plan = prep.build_plan(baseline, hw, w)[0]  # positional call stays source compatible
                self.assertEqual(plan["execution_hardware"], hw)
                self.assertNotIn("transport_gpu_uuid", plan)
                self.assertEqual(stages.worker_hardware(hw, w), hw)


class Gpu0Case(RunCase):
    WORKER = "gpu0_transport"


class TestGpu0Gates(Gpu0Case):
    def test_stage_hardware_and_plan_gates(self):
        self.assertEqual((self.gpu_uuid, self.plan["baseline_hardware"]["gpu_uuid"], self.plan["transport_gpu_uuid"]),
                         (GPU0_UUID, GPU_UUID, GPU0_UUID))
        with self.assertRaisesRegex(common.BlockedError, "not part of"):
            self.execute("calibration")
        for stage in ("calibration", "main"):
            with self.subTest(stage), self.assertRaisesRegex(common.BlockedError, "receipts exist only"):
                quiet(run.write_receipt, self.plan_path, stage)
        with self.assertRaisesRegex(common.BlockedError, "validation_receipt"):
            self.execute("timing_replay")
        self.write_alloc(gpu_uuid=GPU_UUID)  # the baseline GPU1 is not this worker's GPU
        with self.assertRaisesRegex(common.BlockedError, "execution GPU UUID"):
            self.execute("validation", environ={"CUDA_VISIBLE_DEVICES": GPU_UUID})
        self.write_alloc()
        with self.assertRaisesRegex(common.BlockedError, "CUDA_VISIBLE_DEVICES"):
            self.execute("validation", environ={"CUDA_VISIBLE_DEVICES": GPU_UUID})
        with self.assertRaisesRegex(common.BlockedError, "host"):
            self.execute("validation", hostname="other")
        replay = lambda p: [c for c in p["conditions"] if c["stage"] == "timing_replay"]
        cases = {
            "unknown worker": (lambda p: p.update(worker="gpu2"), "worker"),
            "worker swapped": (lambda p: p.update(worker="gpu1_other"), "matrix"),
            "gpu1 uuid": (lambda p: p["execution_hardware"].update(gpu_uuid=GPU_UUID), "execution_hardware"),
            "host": (lambda p: p["execution_hardware"].update(host="other"), "execution_hardware"),
            "other gpu0 uuid": (lambda p: p["execution_hardware"].update(gpu_uuid=GPU0_UUID[:-1] + "e"),
                                "execution_hardware"),
            "stored uuid changed": (lambda p: p.update(transport_gpu_uuid=GPU0_UUID[:-1] + "e"), "execution_hardware"),
            "stored uuid invalid": (lambda p: p.update(transport_gpu_uuid="GPU-x"), "full physical"),
            "stored uuid null": (lambda p: p.update(transport_gpu_uuid=None), "needs --transport-gpu-uuid"),
            "task":(lambda p: replay(p)[0].update(task="can"), "matrix"),
            "replay h2": (lambda p: replay(p)[0].update(action_horizon=2), "matrix"),
            "stage": (lambda p: replay(p)[0].update(stage="calibration"), "matrix"),
        }
        original = self.plan_path.read_text()
        for name, (mutate, pattern) in cases.items():
            edit_json(self.plan_path, mutate)
            with self.subTest(name), self.assertRaisesRegex(common.BlockedError, pattern):
                run.load_plan(self.plan_path)
            self.plan_path.write_text(original)
        self.assertEqual(self.calls, [])

    def test_legacy_plan_without_stored_uuid(self):
        """Older gpu0_transport plans take GPU0 from their own execution_hardware; no fallback in source."""
        edit_json(self.plan_path, lambda p: p.pop("transport_gpu_uuid"))
        plan, _, _ = run.load_plan(self.plan_path)
        self.assertEqual(plan["execution_hardware"], {"host": HOST, "gpu_name": GPU, "gpu_uuid": GPU0_UUID})
        legacy = self.plan_path.read_text()
        cases = {
            "baseline uuid": (lambda p: p["execution_hardware"].update(gpu_uuid=GPU_UUID), "baseline GPU"),
            "invalid uuid": (lambda p: p["execution_hardware"].update(gpu_uuid="GPU-x"), "full physical"),
            "no uuid": (lambda p: p["execution_hardware"].pop("gpu_uuid"), "needs --transport-gpu-uuid"),
            "host": (lambda p: p["execution_hardware"].update(host="other"), "execution_hardware"),
            "gpu model": (lambda p: p["execution_hardware"].update(gpu_name="Other GPU"), "execution_hardware"),
        }
        for name, (mutate, pattern) in cases.items():
            edit_json(self.plan_path, mutate)
            with self.subTest(name), self.assertRaisesRegex(common.BlockedError, pattern):
                run.load_plan(self.plan_path)
            self.plan_path.write_text(legacy)
        other = GPU0_UUID[:-1] + "e"  # the live GPU must still match the allocation and the stored UUID
        self.write_alloc(gpu_uuid=other)
        with self.assertRaisesRegex(common.BlockedError, "execution GPU UUID"):
            self.execute("validation", environ={"CUDA_VISIBLE_DEVICES": other})
        self.write_alloc()
        with self.assertRaisesRegex(common.BlockedError, "CUDA_VISIBLE_DEVICES"):
            self.execute("validation", environ={"CUDA_VISIBLE_DEVICES": other})
        self.assertEqual(self.calls, [])
        with mock.patch.object(run, "check_receipts"):  # the legacy plan launches on its own GPU0
            self.assertEqual(self.execute("timing_replay"), 0)
        self.assertEqual(len(self.calls), 18)
        self.assertTrue(all(env["CUDA_VISIBLE_DEVICES"] == GPU0_UUID for _, env, *_ in self.calls))

    def test_independent_roots_and_locks(self):
        other = self.base.tmp / "experiments" / "gpu1_other" / stages.EXPERIMENT_ID
        self.assertEqual(quiet(prep.main, self.base.args("--worker", "gpu1_other", "--write-plan",
                                                         str(self.base.exp_dir))), 1)  # occupied root
        self.assertEqual(quiet(prep.main, self.base.args("--worker", "gpu1_other", "--write-plan", str(other))), 0)
        plan1, exp1, _ = run.load_plan(other / "plan.json")
        self.assertEqual((plan1["worker"], plan1["execution_hardware"]["gpu_uuid"]), ("gpu1_other", GPU_UUID))
        with self.assertRaisesRegex(common.BlockedError, "not part of"):
            run.prereqs(plan1, "timing_replay")
        alloc1 = self.base.tmp / "gpu1_allocation.json"
        alloc1.write_text(json.dumps({"experiment_id": stages.EXPERIMENT_ID, "host": HOST, "gpu_uuid": GPU0_UUID,
                                      "exclusive": True, "confirmed_by": "dvkim", "expires_at": "2999-01-01T00:00:00Z"}))
        with self.assertRaisesRegex(common.BlockedError, "execution GPU UUID"):
            quiet(run.execute, other / "plan.json", "validation", str(alloc1), python=sys.executable,
                  runner=self.runner(), probe=fake_probe, environ={"CUDA_VISIBLE_DEVICES": GPU0_UUID},
                  hostname=HOST)
        exp0 = self.base.exp_dir.resolve()
        locks = [evaluation.acquire_lock(exp0, "timing_replay", HOST), evaluation.acquire_lock(exp1, "main", HOST)]
        with self.assertRaisesRegex(common.BlockedError, "lock"):
            evaluation.acquire_lock(exp0, "main", HOST)
        for lock in locks:
            lock.unlink()
        self.assertEqual(self.calls, [])


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class TestGpu0Sequence(Gpu0Case):
    def test_validation_timing_replay_receipt_then_main(self):
        self.assertEqual(self.execute("validation"), 0)
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(quiet(run.write_receipt, self.plan_path, "validation"), 0)
        self.assertEqual(json.loads((self.base.exp_dir / "validation_receipt.json").read_text())["worker"], self.WORKER)
        with self.assertRaisesRegex(common.BlockedError, "timing_replay_receipt"):
            self.execute("main")
        self.calls.clear()
        # GPU0 per-call latency is twice the GPU1 baseline: no +/-10% requirement for the replay
        self.assertEqual(self.execute("timing_replay", runner=self.runner(latency=0.02)), 0)
        bank = self.plan["tasks"]["transport"]["bank"]
        self.assertEqual(len(self.calls), 18)
        for cmd, env, *_ in self.calls:
            self.assertEqual((cmd[cmd.index("--action-horizon") + 1], cmd[cmd.index("--bank") + 1]), ("8", bank))
            self.assertNotIn("--artifact-dir", cmd)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], GPU0_UUID)
        replay_dir = self.base.exp_dir / "timing_replay"
        outs = sorted((replay_dir / "outputs").glob("*.jsonl"))
        self.assertEqual((len(outs), sum(len(p.read_text().splitlines()) for p in outs)), (18, 900))
        launch = json.loads(next(replay_dir.glob("launch_*.json")).read_text())
        self.assertEqual((launch["worker"], launch["execution_hardware"]["gpu_uuid"], launch["cpu_affinity"],
                          launch["runtime"]["cpu_affinity"]), (self.WORKER, GPU0_UUID, run.cpu_affinity(), [4, 5, 6, 7]))

        self.assertEqual(quiet(run.write_receipt, self.plan_path, "timing_replay"), 0)
        path = self.base.exp_dir / "timing_replay_receipt.json"
        receipt = json.loads(path.read_text())
        self.assertEqual(list(receipt), ["experiment_id", "worker", "stage", "pass", "plan_sha256", "created_at",
                                         "execution_hardware", "checks"])
        self.assertEqual((receipt["experiment_id"], receipt["worker"], receipt["stage"], receipt["pass"],
                          receipt["plan_sha256"], receipt["execution_hardware"]),
                         (stages.EXPERIMENT_ID, self.WORKER, "timing_replay", True, common.sha256_file(self.plan_path),
                          self.plan["execution_hardware"]))
        self.assertIsInstance(receipt["created_at"], str)
        self.assertEqual(len(receipt["checks"]), 18)
        for check in receipt["checks"]:
            self.assertEqual(list(check), ["name", "task", "method", "train_seed", "steps", "episodes", "bank_sha256",
                                           "checkpoint_sha256", "jsonl_sha256", "meta_sha256"])
            out = replay_dir / "outputs" / f"{check['name']}.jsonl"
            self.assertEqual((check["task"], check["episodes"], check["jsonl_sha256"], check["meta_sha256"]),
                             ("transport", 50, common.sha256_file(out), common.sha256_file(common.meta_path(out))))
        self.assertFalse((self.base.exp_dir / "calibration_receipt.json").exists())

        original = path.read_text()  # tampered receipt hash or edited replay output -> stale
        edit_json(path, lambda r: r["checks"][0].update(jsonl_sha256="0" * 64))
        with self.assertRaisesRegex(common.BlockedError, "stale"):
            self.execute("main")
        path.write_text(original)
        out = replay_dir / "outputs" / f"{receipt['checks'][0]['name']}.jsonl"
        kept = out.read_text()
        out.write_text(kept.replace("0.02,", "0.03,", 1))
        with self.assertRaisesRegex(common.BlockedError, "stale"):
            self.execute("main")
        out.write_text(kept)

        self.calls.clear()
        self.assertEqual(self.execute("main"), 0)
        self.assertEqual(len(self.calls), 18)
        self.assertTrue(all(cmd[cmd.index("--action-horizon") + 1] == "2" and cmd[cmd.index("--bank") + 1] == bank
                            for cmd, *_ in self.calls))
        outs = sorted((self.base.exp_dir / "main" / "outputs").glob("*.jsonl"))
        self.assertEqual((len(outs), sum(len(p.read_text().splitlines()) for p in outs)), (18, 900))
        self.assertEqual(quiet(run.status, self.plan_path, "main"), 0)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class TestRolloutReplansEveryH(unittest.TestCase):
    def test_h2_executes_two_actions_per_fresh_observation(self):
        import numpy as np
        from test_evaluation import FakeAdapter, run as run_episode
        adapter = FakeAdapter(H=2)
        with tempfile.TemporaryDirectory() as d:
            rec = run_episode(adapter, horizon=7, artifact_path=os.path.join(d, "ep.npz"))
            art = np.load(os.path.join(d, "ep.npz"))
            np.testing.assert_array_equal(art["call_index"], [0, 0, 1, 1, 2, 2, 3])
            np.testing.assert_array_equal(art["chunk_index"], [0, 1, 0, 1, 0, 1, 0])
        self.assertEqual((rec["n_calls"], rec["control_steps"]), (4, 7))
        # history holds the two most recent per-step observations at every call
        np.testing.assert_array_equal(np.stack(adapter.histories), [[0, 0], [1, 2], [3, 4], [5, 6]])


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestHandoffHOnlyChangesSlice(unittest.TestCase):
    def test_h2_is_prefix_of_h8_with_same_grid(self):
        import numpy as np
        import torch
        from collections import OrderedDict
        from test_handoff import FakeMethod, OFFSET, OBS_DIMS, SCALE, base_config, history, make_nets
        from policy_study import handoff
        with tempfile.TemporaryDirectory() as d:
            for method in ("diffusion", "flow"):
                torch.manual_seed(0)
                ckpt = {"algo_name": handoff.ALGO_NAMES[method],
                        "model": {"nets": make_nets().state_dict(), "ema": make_nets().state_dict()},
                        "shape_metadata": {"ac_dim": 7, "all_shapes": OrderedDict((k, [v]) for k, v in OBS_DIMS.items()),
                                           "all_obs_keys": list(OBS_DIMS), "use_images": False},
                        "env_metadata": {"env_name": "PickPlaceCan"}, "obs_normalization_stats": None,
                        "action_normalization_stats": {"actions": {"scale": SCALE.copy(), "offset": OFFSET.copy()}},
                        "config": json.dumps(base_config(method))}
                path = os.path.join(d, f"{method}.pth")
                torch.save(ckpt, path)
                for k in (1, 16):
                    out = {}
                    for h in (2, 8):
                        a = handoff.HandoffAdapter(method, path, "cpu", handoff.SAMPLERS[method], k, h,
                                                   module=FakeMethod(method))
                        a.reset(3)
                        out[h] = (a.predict(history()), a.metadata)
                    (p2, m2), (p8, m8) = out[2], out[8]
                    np.testing.assert_array_equal(p2.actions, p8.actions[:2])
                    self.assertEqual((p2.nfe, m2["prediction_slice"], m8["prediction_slice"]), (k, [1, 3], [1, 9]))
                    self.assertEqual(m2["sampler_grid"], m8["sampler_grid"])
                    diff = {key for key in m2 if m2[key] != m8[key]}
                    self.assertEqual(diff, {"action_horizon", "prediction_slice"})


if __name__ == "__main__":
    unittest.main()
