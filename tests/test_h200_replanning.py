"""H200 launch boundaries tested with synthetic checkpoints and fake GPU processes."""
import copy
import json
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
from experiment_tools import common, design, evaluation
from experiment_tools.baseline import check_baseline
from experiment_tools.h200 import cli, launch, plan as h200_plan, report as h200_report, stages
from experiment_tools.aga import launch as aga_launch, plan as aga_plan
from experiment_tools.h200.profile import PROFILE_PROBE, VERSIONS
from test_replanning import Baseline, edit_json, quiet, snapshot, write_condition


class H200Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Baseline(tmp.name)
        for path in self.base.dir.rglob("*.meta.json"):
            edit_json(path, lambda d: d["runtime"].update(h5py="3.16.0"))
            if getattr(self, "RICH_METADATA", False):
                from test_replanning_metrics import adapter_metadata
                meta = common.read_json(path)
                am = meta["adapter_metadata"]
                rich = adapter_metadata(am["task"], am["method"], am["train_seed"], am["steps"], 8)
                for key in ("checkpoint", "checkpoint_sha256", "env_metadata"):
                    rich[key] = am[key]
                meta["adapter_metadata"] = rich
                path.write_text(json.dumps(meta))
        self.root = (self.base.tmp / "experiments" / stages.EXPERIMENT_ID).resolve()
        self.profile = {
            "gpu_uuid": "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "gpu_name": "NVIDIA H200",
            "driver": "test-driver", "host": "h200-pod", "python": sys.executable,
            "runtime": {k: v for k, v in common.read_json(self.base.meta())["runtime"].items()
                        if k in VERSIONS},
            "cuda": "12.8", "cudnn": 91002, "cpu_affinity": [0, 1, 2, 3], "env": design.FIXED_ENV,
        }
        # New machine versions need not equal AGA; both H runs must match this profile.
        self.profile["runtime"].update(platform="Linux-H200-pod", torch="2.7.1+cu128")
        self.profile_path = self.base.tmp / "profile.json"
        common.dump_json(self.profile_path, self.profile)
        self.plan, self.files = h200_plan.build_plan(self.base.check(), self.profile, h200_plan.PathMap())
        common.write_plan(self.root, self.plan, self.files)
        self.plan_path = self.root / "plan.json"
        self.sha = common.sha256_file(self.plan_path)
        self.alloc = self.base.tmp / "allocation.json"
        self.write_allocation()
        self.calls = []

    def write_allocation(self, **changes):
        data = {"experiment_id": stages.EXPERIMENT_ID, "gpu_uuid": self.profile["gpu_uuid"],
                "host": self.profile["host"], "exclusive": True, "confirmed_by": "jyheo", "expires_at": "2999-01-01T00:00:00Z"}
        data.update(changes)
        self.alloc.write_text(json.dumps(data))

    def conditions(self, stage):
        return [c for c in self.plan["conditions"] if c["stage"] == stage]

    def fake_output(self, c, with_exit=False):
        base = common.read_json(c["baseline"]["meta"])
        rc = {k: c[k] for k in evaluation.RUN_KEYS}
        rc["bank"] = str(evaluation.resolve(self.root, c["bank"]))
        am = dict(base["adapter_metadata"], checkpoint=c["checkpoint"], action_horizon=c["action_horizon"],
                  prediction_slice=[1, 1 + c["action_horizon"]])
        runtime = dict(base["runtime"], **self.profile["runtime"])
        art = evaluation.resolve(self.root, c["artifact_dir"]) if c["artifact_dir"] else None
        write_condition(evaluation.resolve(self.root, c["out"]), rc, am, base["env_metadata"], runtime,
                        c["bank_ids"], artifact_dir=art)
        if getattr(self, "RICH_METADATA", False):
            from policy_study.rollout import summarize
            out = evaluation.resolve(self.root, c["out"])
            records = common.read_jsonl(out)
            for record in records:
                record.update(success=True, termination="success")
            out.write_text("".join(json.dumps(r) + "\n" for r in records))
            summary = summarize(records)
            edit_json(common.meta_path(out), lambda m: m.update(summary=summary))
        if with_exit:
            log, ext = evaluation.log_paths(c, self.root)
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("")
            common.dump_json(ext, {"returncode": 0, "profile": self.profile, "plan_sha256": self.sha,
                                   "command": evaluation.build_command(c, self.root, self.profile["python"]),
                                   "allocation": common.read_json(self.alloc), "started_at": common.now()})

    def runner(self, cmd, cwd, env, stdout, stderr):
        self.calls.append((cmd, cwd, env))
        out = cmd[cmd.index("--out") + 1]
        c = next(c for c in self.plan["conditions"] if str(evaluation.resolve(self.root, c["out"])) == out)
        self.fake_output(c)
        return subprocess.CompletedProcess(cmd, 0)

    def execute(self, stage, runner=None, probe=None):
        return quiet(launch.execute, self.plan_path, stage, self.alloc, runner=runner or self.runner,
                     probe=probe or (lambda python, source: copy.deepcopy(self.profile)))


class TestH200Plan(H200Case):
    def test_full_matrices_and_paired_sources(self):
        expected = {"validation": (60, 180), "reference": (90, 4500), "main": (90, 4500)}
        for stage, counts in expected.items():
            conds = self.conditions(stage)
            self.assertEqual((len(conds), sum(c["episodes"] for c in conds)), counts)
        self.assertEqual({c["action_horizon"] for c in self.conditions("validation")}, {2, 8})
        ref = {(c["task"], c["method"], c["train_seed"], c["steps"]): c for c in self.conditions("reference")}
        for c in self.conditions("main"):
            b = ref[c["task"], c["method"], c["train_seed"], c["steps"]]
            for key in ("checkpoint", "checkpoint_sha256", "bank", "bank_sha256", "bank_ids", "horizon",
                        "base_seed", "sampler", "warmup_calls", "plugin"):
                self.assertEqual(c[key], b[key], key)
            self.assertEqual((c["action_horizon"], b["action_horizon"]), (2, 8))
        launch.check_inputs(self.plan, self.root)

    def test_dry_run_reads_inputs_without_writes_or_gpu(self):
        before = snapshot(self.base.tmp)
        with mock.patch.object(launch, "capture_profile", side_effect=AssertionError("GPU probe")), \
                mock.patch.object(cli, "capture_profile", side_effect=AssertionError("GPU probe")):
            self.assertEqual(quiet(cli.main, ["run", "--plan", str(self.plan_path), "--stage", "main"]), 0)
        self.assertEqual(snapshot(self.base.tmp), before)

    def test_prepare_preserves_originals(self):
        before = snapshot(self.base.dir)
        plan, files = h200_plan.build_plan(self.base.check(), self.profile, h200_plan.PathMap())
        self.assertEqual(snapshot(self.base.dir), before)
        self.assertEqual(len(files), 5)
        for data in files.values():
            bank = json.loads(data)
            self.assertEqual(bank["derived_from"]["experiment_id"], stages.EXPERIMENT_ID)
            self.assertEqual(len(bank["entries"]), 3)
        self.assertEqual(plan["design"]["main"]["episodes"], 4500)

    def test_matrix_tampering_and_protected_output_block(self):
        changed = copy.deepcopy(self.plan)
        changed["conditions"][0]["action_horizon"] = 4
        with self.assertRaises(common.BlockedError):
            h200_plan.check_matrix(changed)
        with self.assertRaisesRegex(common.BlockedError, "overlaps"):
            launch.check_inputs(self.plan, self.base.dir)

    def test_relocated_inputs_use_hashes_and_keep_original_sidecars(self):
        copied = self.base.tmp / "copied"
        shutil.copytree(self.base.tmp / "checkpoints", copied / "checkpoints")
        shutil.copytree(self.base.dir / "banks", copied / "banks")
        mapper = h200_plan.PathMap([f"{self.base.tmp / 'checkpoints'}={copied / 'checkpoints'}",
                                    f"{self.base.dir / 'banks'}={copied / 'banks'}"])
        before = snapshot(self.base.dir)
        baseline = check_baseline([self.base.dir], self.base.inventory, self.base.manifest,
                                  self.base.vdir, self.base.src, mapper)
        plan, _ = h200_plan.build_plan(baseline, self.profile, mapper)
        for c in plan["conditions"]:
            self.assertTrue(Path(c["checkpoint"]).is_relative_to(copied))
            if c["stage"] != "validation":
                self.assertTrue(Path(c["bank"]).is_relative_to(copied))
        self.assertEqual(snapshot(self.base.dir), before)
        checkpoint = Path(plan["conditions"][0]["checkpoint"])
        checkpoint.write_bytes(b"different checkpoint")
        with self.assertRaisesRegex(common.BlockedError, "checkpoint.*sha256 changed"):
            check_baseline([self.base.dir], self.base.inventory, self.base.manifest,
                           self.base.vdir, self.base.src, mapper)

    def test_input_hash_change_blocks_before_gpu(self):
        c = self.conditions("main")[0]
        Path(c["checkpoint"]).write_bytes(b"changed")
        probe = mock.Mock(side_effect=AssertionError("should block before GPU probe"))
        with self.assertRaisesRegex(common.BlockedError, "hash changed"):
            self.execute("validation", probe=probe)
        probe.assert_not_called()

    def test_path_mapping_prefix_boundaries_and_validation(self):
        mapper = h200_plan.PathMap(["/old=/new", "/old/models=/checkpoint"])
        self.assertEqual(mapper("/old/models/a.pth"), "/checkpoint/a.pth")
        self.assertEqual(mapper("/older/a.pth"), "/older/a.pth")
        self.assertEqual(mapper("/old/bank.json"), "/new/bank.json")
        for specs in (["relative=/new"], ["/old=relative"], ["/old=/a", "/old=/b"]):
            with self.assertRaises(common.BlockedError):
                h200_plan.PathMap(specs)


class TestH200PlanEquivalence(H200Case):
    """The direct H200 plan equals the earlier construction (AGA plan, then transformed)."""

    def previous_plan(self, baseline, mapper):
        """Reference copy of the earlier H200 build_plan, which derived its plan from the AGA plan."""
        original, files = aga_plan.build_plan(baseline, {"host": "historical", "gpu_uuid": baseline["gpu_uuid"],
                                                         "gpu_name": "historical"})
        lookup = {(c["stage"], c["task"], c["method"], c["train_seed"], c["steps"]): c
                  for c in original["conditions"]}
        files = {p: data for p, data in files.items() if p.startswith("validation/")}
        for p, data in files.items():
            bank = json.loads(data)
            bank["derived_from"]["experiment_id"] = stages.EXPERIMENT_ID
            files[p] = (json.dumps(bank) + "\n").encode()
        conditions = []
        for stage in stages.STAGES:
            for task, method, seed, k, h, n in stages.matrix(stage):
                c = copy.deepcopy(lookup[("validation" if stage == "validation" else "main", task, method, seed, k)])
                name = design.condition_name(task, method, seed, k, h)
                prefix = "reference/main" if stage == "reference" else stage
                c.update(stage=stage, name=name, action_horizon=h, episodes=n,
                         checkpoint=mapper(c["checkpoint"]), out=f"{prefix}/outputs/{name}.jsonl",
                         artifact_dir=f"validation/artifacts/{name}" if stage == "validation" else None)
                if stage == "validation":
                    c["bank_sha256"] = common.sha256_bytes(files[c["bank"]])
                conditions.append(c)
        plan = {k: original[k] for k in ("source_root", "protected", "inputs", "code_sha256", "tasks", "fixed")}
        plan.update(experiment_id=stages.EXPERIMENT_ID, created_at=None, profile=self.profile,
                    conditions=conditions, path_maps=[[str(a), str(b)] for a, b in mapper.pairs],
                    design={s: {"conditions": len(stages.matrix(s)),
                                "episodes": sum(c[-1] for c in stages.matrix(s))} for s in stages.STAGES})
        return plan, files

    def test_direct_plan_matches_previous_construction(self):
        copied = self.base.tmp / "copied"
        shutil.copytree(self.base.tmp / "checkpoints", copied / "checkpoints")
        for mapper in (h200_plan.PathMap(), h200_plan.PathMap([f"{self.base.tmp / 'checkpoints'}={copied / 'checkpoints'}"])):
            with self.subTest(maps=mapper.pairs):
                baseline = check_baseline([self.base.dir], self.base.inventory, self.base.manifest,
                                          self.base.vdir, self.base.src, mapper)
                plan, files = h200_plan.build_plan(baseline, self.profile, mapper)
                expected, expected_files = self.previous_plan(baseline, mapper)
                self.assertEqual(files, expected_files)   # identical derived bank bytes
                plan["created_at"] = None
                self.assertEqual(json.dumps(plan), json.dumps(expected))   # same keys, order and values

    def test_profile_probe_matches_previous_source(self):
        previous = aga_launch.PROBE.replace(repr(evaluation.RUNTIME_KEYS[2:]), repr(VERSIONS[2:])) + '''
import torch
v.update(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
         visible_devices=torch.cuda.device_count())
v['device_name'] = torch.cuda.get_device_name(0) if torch.cuda.device_count() == 1 else None
print(json.dumps(v))
'''
        self.assertEqual(PROFILE_PROBE, previous)


class TestH200Execution(H200Case):
    def test_gpu_runtime_and_affinity_changes_block(self):
        for key, value in (("gpu_uuid", "GPU-different"), ("cpu_affinity", [4, 5, 6, 7]),
                           ("runtime", dict(self.profile["runtime"], torch="different"))):
            with self.subTest(key=key):
                changed = dict(self.profile, **{key: value})
                with self.assertRaisesRegex(common.BlockedError, "changed from profile"):
                    self.execute("validation", probe=lambda python, source: changed)
        self.assertEqual(self.calls, [])

    def test_allocation_identity_and_expiry(self):
        for changes in ({"expires_at": "2000-01-01T00:00:00Z"}, {"exclusive": False},
                        {"gpu_uuid": "GPU-other"}, {"host": "other-pod"},
                        {"expires_at": "2999-01-01T09:00:00+09:00"}, {"confirmed_by": ""}):
            self.write_allocation(**changes)
            with self.subTest(changes=changes), self.assertRaises(common.BlockedError):
                self.execute("validation")
        self.assertEqual(self.calls, [])

    def test_reference_and_main_require_prior_stages(self):
        for stage in ("reference", "main"):
            with self.subTest(stage=stage), self.assertRaisesRegex(common.BlockedError, "validation incomplete"):
                self.execute(stage)
        self.assertEqual(self.calls, [])
        self.assertFalse((self.root / evaluation.LOCK_NAME).exists())

    def test_complete_sequence_and_verified_resume(self):
        before = snapshot(self.base.dir)
        for stage, count in (("validation", 60), ("reference", 90), ("main", 90)):
            prior = len(self.calls)
            self.execute(stage)
            self.assertEqual(len(self.calls) - prior, count)
            self.assertEqual(len(launch.audit(self.plan, self.root, self.sha, stage)), count)
            self.execute(stage)
            self.assertEqual(len(self.calls) - prior, count)
        for cmd, cwd, env in self.calls:
            self.assertEqual(cwd, str(self.base.src.resolve()))
            self.assertEqual(cmd[0], self.profile["python"])
            self.assertEqual(cmd[cmd.index("--warmup-calls") + 1], "10")
            for key, value in design.FIXED_ENV.items():
                self.assertEqual(env[key], value)
        self.assertEqual(snapshot(self.base.dir), before)

    def test_partial_output_blocks_whole_stage_before_launch(self):
        c = self.conditions("validation")[-1]
        out = evaluation.resolve(self.root, c["out"])
        out.parent.mkdir(parents=True)
        out.write_text("")
        with self.assertRaisesRegex(common.BlockedError, "partial run"):
            self.execute("validation")
        self.assertEqual(self.calls, [])

    def test_unexpected_output_blocks_before_launch(self):
        out = self.root / "validation/outputs/unexpected.jsonl"
        out.parent.mkdir(parents=True)
        out.write_text("")
        with self.assertRaisesRegex(common.BlockedError, "unexpected"):
            self.execute("validation")
        self.assertEqual(self.calls, [])

    def test_failed_launch_is_not_retried(self):
        calls = []
        def failed(cmd, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 2)
        with self.assertRaisesRegex(common.BlockedError, "failed"):
            self.execute("validation", runner=failed)
        with self.assertRaises(common.BlockedError):
            self.execute("validation", runner=failed)
        self.assertEqual(len(calls), 1)

    def test_expiry_rechecked_between_conditions(self):
        def expiring(cmd, **kwargs):
            result = self.runner(cmd, **kwargs)
            self.write_allocation(expires_at="2000-01-01T00:00:00Z")
            return result
        with self.assertRaisesRegex(common.BlockedError, "future UTC expiry"):
            self.execute("validation", runner=expiring)
        self.assertEqual(len(self.calls), 1)

    def test_completed_output_with_wrong_runtime_is_rejected(self):
        c = self.conditions("validation")[0]
        self.fake_output(c, with_exit=True)
        edit_json(common.meta_path(evaluation.resolve(self.root, c["out"])),
                  lambda m: m["runtime"].update(torch="changed"))
        with self.assertRaisesRegex(common.BlockedError, "output runtime"):
            self.execute("validation")
        self.assertEqual(self.calls, [])

    def test_saved_launch_allocation_and_command_are_reaudited(self):
        c = self.conditions("validation")[0]
        self.fake_output(c, with_exit=True)
        ext = evaluation.log_paths(c, self.root)[1]
        original = common.read_json(ext)
        mutations = {
            "missing allocation": lambda d: d.pop("allocation"),
            "wrong GPU": lambda d: d["allocation"].update(gpu_uuid="GPU-other"),
            "wrong host": lambda d: d["allocation"].update(host="different-pod"),
            "shared GPU": lambda d: d["allocation"].update(exclusive=False),
            "expired at start": lambda d: d["allocation"].update(expires_at="2000-01-01T00:00:00Z"),
            "missing command": lambda d: d.pop("command"),
            "different command": lambda d: d["command"].extend(["--video-dir", "/tmp/video"]),
            "missing start": lambda d: d.pop("started_at"),
        }
        for label, mutate in mutations.items():
            doc = copy.deepcopy(original)
            mutate(doc)
            ext.write_text(json.dumps(doc))
            with self.subTest(label=label), self.assertRaises(common.BlockedError):
                launch.state(c, self.root, self.profile, self.sha)

    def test_past_valid_launch_audits_after_allocation_expiry(self):
        c = self.conditions("validation")[0]
        self.fake_output(c, with_exit=True)
        ext = evaluation.log_paths(c, self.root)[1]
        doc = common.read_json(ext)
        doc["started_at"] = "2000-01-01T00:00:00Z"
        doc["allocation"]["expires_at"] = "2000-01-02T00:00:00Z"
        ext.write_text(json.dumps(doc))
        self.assertIsNotNone(launch.state(c, self.root, self.profile, self.sha))

    def test_validation_cadence_is_checked_from_artifacts(self):
        import numpy as np
        c = self.conditions("validation")[0]
        self.fake_output(c, with_exit=True)
        art = next(evaluation.resolve(self.root, c["artifact_dir"]).glob("*.npz"))
        with np.load(art) as z:
            data = {key: z[key] for key in z.files}
        data["chunk_index"] = np.zeros_like(data["chunk_index"])
        np.savez_compressed(art, **data)
        with self.assertRaisesRegex(common.BlockedError, "cadence"):
            self.execute("validation")

    def test_failed_prerequisite_receipt_blocks(self):
        self.execute("validation")
        edit_json(self.root / "validation_receipt.json", lambda d: d.update(**{"pass": False, "error": "failed"}))
        n = len(self.calls)
        with self.assertRaisesRegex(common.BlockedError, "receipt"):
            self.execute("reference")
        self.assertEqual(len(self.calls), n)


class TestH200AnalysisIntegration(H200Case):
    RICH_METADATA = True

    def test_full_run_to_current_environment_report(self):
        for stage in stages.STAGES:
            self.execute(stage)
        report = h200_report.analyze_plan(self.plan_path, self.root / "analysis", n_boot=10)
        first_errors = [report["audit"][f"H{n}"]["invalid"][:1] for n in (2, 8)]
        self.assertEqual(report["status"], "complete", first_errors)
        self.assertTrue(report["official_success_rate_comparison"])
        self.assertTrue(report["official_latency_comparison"], report["latency_comparison_reasons"])
        receipt = common.read_json(self.root / "analysis/same_environment_receipt.json")
        self.assertEqual(len(receipt["checks"]), 180)
        self.assertEqual({c["action_horizon"] for c in receipt["checks"]}, {2, 8})


if __name__ == "__main__":
    unittest.main()
