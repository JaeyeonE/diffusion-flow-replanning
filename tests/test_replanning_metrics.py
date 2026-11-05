"""Offline H2 vs H8 replanning analysis: audit gates, pairing and train-seed aggregation.

All data here are small synthetic fixtures written to temporary directories; no
evaluation is run and no real H2 results are produced.
"""
import contextlib
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from policy_study import replanning_metrics as rm
from policy_study.rollout import summarize
from policy_study.tasks import TASKS

N = 2  # reduced expected episodes per condition


def default_success(task, method, seed, k, h, i):
    return (i + seed) % 2 == 0  # identical across H: every paired difference is zero


def run_config(task, method, seed, k, h):
    return {"method": method, "sampler": rm.SAMPLERS[method], "steps": k, "action_horizon": h,
            "train_seed": seed, "checkpoint": f"/ckpt/{task}/{method}{seed}.pth",
            "checkpoint_sha256": f"ckpt-{task}-{method}-{seed}",
            "plugin": f"policy_study.handoff:{method}_factory", "bank": f"/banks/{task}.json",
            "bank_sha256": f"bank-{task}", "horizon": TASKS[task].episode_horizon,
            "device": "cuda:0", "base_seed": 0}


def adapter_metadata(task, method, seed, k, h):
    spec = TASKS[task]
    am = {"task": task, "method": method, "algo_name": f"{method}_policy",
          "checkpoint": f"/ckpt/{task}/{method}{seed}.pth", "checkpoint_sha256": f"ckpt-{task}-{method}-{seed}",
          "train_seed": seed, "env_metadata": {"env_name": spec.env_name, "type": 1},
          "sampler": rm.SAMPLERS[method], "steps": k, "action_horizon": h, "prediction_slice": [1, 1 + h],
          "ema": True, "dtype": "float32", "device": "cuda:0", "obs_normalization": None,
          "action_normalization": {"mode": None},
          "initial_noise": f"torch.randn((1, 16, {spec.action_dim}), float32) from torch.Generator(device) "
                           "seeded by reset(seed)",
          "plugin": f"policy_study.handoff:{method}_factory"}
    if method == "flow":
        u = [i / k for i in range(k)]
        am.update(sampler_grid=u, u_edges=[i / k for i in range(k + 1)], time_scale=99.0,
                  time_inputs=[99.0 * x for x in u], start_timestep=0.0)
    else:
        edges = [int(x) - 1 for x in np.rint(np.linspace(100, 0, k + 1))]
        am.update(sampler_grid=edges[:-1], start_timestep=99, timestep_edges=edges,
                  noise_schedule={"num_train_timesteps": 100, "prediction_type": "epsilon"})
    return am


def runtime(h):
    impl = {name: f"sha-{name}" for name in rm.POLICY_PATH_FILES}
    impl.update({"cli.py": f"cli-for-h{h}", "experiments.py": f"experiments-for-h{h}"})  # orchestrator drift
    return {"python": "3.10.12", "numpy": "1.26.4", "torch": "2.2.0", "robomimic": "0.3.0",
            "robosuite": "1.4.1", "mujoco": "2.3.7", "diffusers": "0.11.1", "h5py": "3.10.0",
            "platform": "Linux", "git_commit": f"commit-h{h}", "git_diff": "", "implementation_sha256": impl}


def make_records(task, method, seed, k, h, n, success_fn):
    rc = run_config(task, method, seed, k, h)
    records = []
    for i in range(n):
        success = success_fn(task, method, seed, k, h, i)
        if success:
            calls, steps, term = 3, 3 * h - 1, "success"
        else:
            calls, steps, term = -(-rc["horizon"] // h), rc["horizon"], "horizon"
        records.append({"initial_state_id": f"test-s0-{i:04d}", "episode_seed": i, "status": "ok",
                        "success": success, "control_steps": steps, "termination": term, "n_calls": calls,
                        "nfe_per_call": [k] * calls, "latency_s_per_call": [0.001 * k] * calls,
                        "error": None, "artifact_errors": [], "nfe_total": k * calls,
                        "comparison_complete": True, **rc, "split": "test", "timing": "comparable"})
    return records


def write_condition(root, task="can", method="flow", seed=0, k=4, h=2, n=N, success_fn=default_success,
                    provenance=None, name=None, folder=None):
    folder = Path(folder) if folder is not None else Path(root) / task / "main"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name or f'{method}_s{seed}'}_seed{seed}_k{k}_h{h}.jsonl"
    records = make_records(task, method, seed, k, h, n, success_fn)
    meta = {"run_config": run_config(task, method, seed, k, h),
            "adapter_metadata": adapter_metadata(task, method, seed, k, h),
            "env_metadata": {"env_name": TASKS[task].env_name, "type": 1}, "runtime": runtime(h),
            "status": "complete", "summary": summarize(records)}
    if provenance is not None:
        meta["timing_provenance"] = provenance
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    Path(str(path) + ".meta.json").write_text(json.dumps(meta))
    return path


def build_matrix(new_root, base_root, hs=(2, 8), provenance=None, **kw):
    provenance = provenance or {}
    for task, method, seed, k in itertools.product(rm.TASK_NAMES, rm.METHODS, rm.TRAIN_SEEDS, rm.STEPS):
        for h, root in ((2, new_root), (8, base_root)):
            if h in hs:
                write_condition(root, task, method, seed, k, h, provenance=provenance.get(h), **kw)


def cond_path(root, task="can", method="flow", seed=0, k=4, h=2):
    return Path(root) / task / "main" / f"{method}_s{seed}_seed{seed}_k{k}_h{h}.jsonl"


def edit(path, meta_fn=None, records_fn=None):
    meta_path = Path(str(path) + ".meta.json")
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    meta = json.loads(meta_path.read_text())
    if records_fn:
        result = records_fn(records)  # mutate in place or return a new list
        records = result if isinstance(result, list) else records
    if meta_fn:
        meta_fn(meta)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in records))
    meta_path.write_text(json.dumps(meta))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibration_receipt():
    checks = []
    for method, k in itertools.product(rm.METHODS, rm.STEPS):
        new, old = 0.0105 * k, 0.01 * k
        checks.append({"name": f"can_{method}_k{k}", "task": "can", "method": method, "steps": k,
                       "n_scenes": 3, "episodes": 3, "latency_median_s": new,
                       "baseline_latency_median_s": old, "ratio": new / old})
    return {"experiment_id": "synthetic", "stage": "calibration", "pass": True, "plan_sha256": "plan",
            "created_at": "2026-01-01T00:00:00Z", "checks": checks, "latency_tolerance": 0.10,
            "note": "synthetic test fixture"}


def write_evidence(folder, mutate=None, receipt_mutate=None):
    """Synthetic schema_version 1 timing evidence with relative artifact paths (test fixture only)."""
    folder = Path(folder)
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    receipt = calibration_receipt()
    if receipt_mutate:
        receipt_mutate(receipt)
    (folder / "calibration.receipt.json").write_text(json.dumps(receipt))
    doc = {"schema_version": 1, "calibration": {"receipt": {
        "path": "calibration.receipt.json", "sha256": sha(folder / "calibration.receipt.json")}}}
    versions = {k: runtime(2)[k] for k in rm.RUNTIME_VERSION_KEYS}
    for side in ("baseline", "new"):
        log = folder / "logs" / f"{side}-gpu.log"
        log.write_text(f"synthetic {side} log\n")
        doc[side] = {"gpu_uuid": "GPU-abc", "runtime": dict(versions), "dtype": "float32", "cpu_threads": 8,
                     "exclusive": True, "evidence": [{"path": f"logs/{side}-gpu.log", "sha256": sha(log)}]}
    if mutate:
        mutate(doc, folder)
    path = folder / "timing-evidence.json"
    path.write_text(json.dumps(doc))
    return path


def set_condition(root, key, h, rc_fields=None, am_fields=None):
    task, method, seed, k = key
    rc_fields, am_fields = rc_fields or {}, am_fields or {}

    def meta_fn(m):
        m["run_config"].update(rc_fields)
        m["adapter_metadata"].update(am_fields)
    edit(cond_path(root, task, method, seed, k, h), meta_fn=meta_fn,
         records_fn=lambda rs: [dict(r, **rc_fields) for r in rs])


def rows(report, comparison, level="train_seed", **match):
    return [r for r in report["paired"] if r["comparison"] == comparison and r["level"] == level
            and all(r.get(k) == v for k, v in match.items())]


class ReplanningCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.count = 0

    def roots(self):
        self.count += 1
        base = Path(self.tmp.name) / f"case{self.count}"
        return base / "new", base / "baseline"

    def analyze(self, new, base, **kw):
        return rm.analyze(new, base, expected_episodes=N, n_boot=200, **kw)


class TestCompleteMatrix(ReplanningCase):
    def test_complete_matrix_pairs_every_k_and_seed(self):
        new, base = self.roots()
        build_matrix(new, base)
        r = self.analyze(new, base)
        self.assertEqual(r["status"], "complete", r["audit"]["pair_mismatches"])
        self.assertTrue(r["official_comparison"])
        for h in ("H2", "H8"):
            self.assertEqual((r["audit"][h]["valid_conditions"], r["audit"][h]["valid_episodes"]), (90, 90 * N))
        self.assertEqual(len(r["per_seed"]), 180)
        primary = rows(r, "H2-H8")
        self.assertEqual(len(primary), 90)
        self.assertEqual({p["steps_new"] for p in primary}, {1, 4, 16})
        self.assertEqual(r["audit"]["design_mismatches"], [])
        for key in ("total_nfe_diff", "total_policy_calls_new", "policy_calls_p95_diff", "nfe_total_median_baseline"):
            self.assertIn(key, primary[0])
        self.assertEqual(len(rows(r, "H2-H8", "across_train_seeds")), 30)
        secondary = rows(r, "K4H2-K16H8")
        self.assertEqual(len(secondary), 30)
        self.assertEqual(len(rows(r, "K4H2-K16H8", "across_train_seeds")), 10)
        s = secondary[0]
        self.assertEqual((s["steps_new"], s["steps_baseline"]), (4, 16))
        self.assertEqual(s["nominal_nfe_per_control_step_new"], s["nominal_nfe_per_control_step_baseline"])
        self.assertIn("not equal measured cost", s["cost_note"])

    def test_zero_variance_bootstrap_is_not_equivalence(self):
        new, base = self.roots()
        build_matrix(new, base)
        p = rows(self.analyze(new, base), "H2-H8", task="can", method="flow", steps_new=4, train_seed=0)[0]
        self.assertEqual(p["success_rate_diff"], 0.0)
        self.assertTrue(p["degenerate_bootstrap"])
        self.assertIsNone(p["bootstrap_ci_low"])
        self.assertFalse(p["equivalence_established"])

    def test_full_design_counts(self):
        new, base = self.roots()
        new.mkdir(parents=True)
        base.mkdir(parents=True)
        d = rm.analyze(new, base)["design"]
        self.assertEqual((d["conditions_total"], d["episodes_total"]), (180, 9000))
        self.assertEqual((d["conditions_per_h"], d["episodes_per_h"]), (90, 4500))

    def test_orchestrator_hash_drift_does_not_block_but_policy_path_does(self):
        new, base = self.roots()
        build_matrix(new, base)  # cli.py / experiments.py hashes already differ across H
        self.assertEqual(self.analyze(new, base)["status"], "complete")
        edit(cond_path(new), meta_fn=lambda m: m["runtime"]["implementation_sha256"].update(
            {"handoff.py": "other"}))
        r = self.analyze(new, base)
        self.assertEqual(r["status"], "invalid")
        self.assertIn("implementation hash handoff.py", r["audit"]["pair_mismatches"][0]["mismatches"])

    def test_smoke_videos_and_other_conditions_are_ignored(self):
        new, base = self.roots()
        build_matrix(new, base)
        junk = [base / "can" / "main" / "smoke" / "flow_s0_seed0_k4_h8.jsonl",
                base / "smoke" / "can" / "main" / "flow_s0_seed0_k4_h8.jsonl",
                base / "can" / "videos" / "main" / "flow_s0_seed0_k4_h8.jsonl",
                base / "can" / "main" / "flow_s0_seed0_k8_h8.jsonl",
                base / "can" / "main" / "flow_s3_seed3_k4_h8.jsonl"]
        for path in junk:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("not json\n")
        write_condition(new, h=8)  # H8 under the new root is outside the H2 subset
        self.assertEqual(self.analyze(new, base)["status"], "complete")

    def test_runner_main_outputs_layout_with_h8_baseline(self):
        """Real runner layout NEW/main/outputs/{task}_{method}_seed{s}_k{k}_h2.jsonl vs old H8 baseline."""
        new, base = self.roots()
        for task, method, seed, k in itertools.product(rm.TASK_NAMES, rm.METHODS, rm.TRAIN_SEEDS, rm.STEPS):
            write_condition(new, task, method, seed, k, 2, name=f"{task}_{method}", folder=new / "main" / "outputs")
            write_condition(base, task, method, seed, k, 8)
        runner = new / "main" / "outputs" / "tool_hang_flow_seed0_k4_h2.jsonl"
        self.assertTrue(runner.exists() and Path(str(runner) + ".meta.json").exists())
        # valid-looking decoys whose H matches the request: validation/calibration must never be read
        for stage in ("validation", "calibration"):
            for root, h in ((new, 2), (base, 8)):
                write_condition(root, "can", "flow", 0, 4, h, name="can_flow", folder=root / stage / "outputs")
        r = self.analyze(new, base)
        self.assertEqual(r["status"], "complete", (r["audit"]["H2"]["invalid"][:2], r["audit"]["unattributed_files"]))
        self.assertTrue(r["official_comparison"])
        for h in ("H2", "H8"):
            self.assertEqual((r["audit"][h]["valid_conditions"], r["audit"][h]["missing_conditions"],
                              r["audit"][h]["invalid_conditions"]), (90, 0, 0))
        self.assertEqual(r["audit"]["unattributed_files"], [])
        self.assertEqual(r["audit"]["design_mismatches"], [])
        self.assertEqual(len(rows(r, "H2-H8")), 90)
        self.assertEqual(len(rows(r, "K4H2-K16H8")), 30)
        p = rows(r, "H2-H8", task="tool_hang", method="flow", steps_new=4, train_seed=0)[0]
        self.assertEqual(p["new_path"], str(runner))
        self.assertEqual(p["baseline_path"], str(cond_path(base, "tool_hang", "flow", 0, 4, 8)))
        used = {Path(s["path"]).parent.parent.name for s in r["per_seed"]}
        self.assertEqual(used, {"main"} | set(rm.TASK_NAMES))  # new main/outputs + baseline <task>/main

        # task/method come from metadata; a runner file name that disagrees is invalid, never re-attributed
        target = new / "main" / "outputs" / "can_flow_seed0_k4_h2.jsonl"
        renamed = target.with_name("square_flow_seed0_k4_h2.jsonl")
        target.rename(renamed)
        Path(str(target) + ".meta.json").rename(str(renamed) + ".meta.json")
        r = self.analyze(new, base)
        self.assertEqual((r["status"], r["paired"]), ("invalid", []))
        self.assertTrue(any("file name 'square_flow' != metadata 'can_flow'" in e
                            for c in r["audit"]["H2"]["invalid"] for e in c["errors"]))


class TestIncompleteAndInvalid(ReplanningCase):
    def test_missing_h2_is_incomplete_without_paired_numbers(self):
        new, base = self.roots()
        build_matrix(new, base, hs=(8,))
        new.mkdir(parents=True)
        for root in (new, new.parent / "does-not-exist"):
            with self.subTest(root=root.name):
                r = self.analyze(root, base)
                self.assertEqual(r["status"], "incomplete")
                self.assertFalse(r["official_comparison"])
                self.assertEqual(r["paired"], [])
                self.assertTrue(r["paired_status"].startswith("not computed"))
                self.assertEqual(r["audit"]["H2"]["missing_conditions"], 90)
                self.assertEqual(r["audit"]["H8"]["valid_conditions"], 90)
                h2 = [a for a in r["aggregate"] if a["action_horizon"] == 2]
                self.assertTrue(all(a["status"] == "incomplete" and a["success_rate_mean"] is None for a in h2))

    def test_partial_h2_is_incomplete(self):
        new, base = self.roots()
        build_matrix(new, base)
        cond_path(new).unlink()
        r = self.analyze(new, base)
        self.assertEqual((r["status"], r["paired"]), ("incomplete", []))
        self.assertEqual(r["audit"]["H2"]["missing_conditions"], 1)

    def test_bad_paired_metadata(self):
        def set_both(field, value):
            def fn(m):
                m["run_config"][field] = value
                m["adapter_metadata"][field] = value
            return fn

        cases = {
            "runtime.torch": dict(meta_fn=lambda m: m["runtime"].update(torch="2.3.0")),
            "adapter_metadata.initial_noise": dict(meta_fn=lambda m: m["adapter_metadata"].update(
                initial_noise="torch.randn((1, 16, 7), float32) from a global generator")),
            "adapter_metadata.prediction_slice start": dict(
                meta_fn=lambda m: m["adapter_metadata"].update(prediction_slice=[2, 4])),
            "adapter_metadata.time_scale": dict(meta_fn=lambda m: m["adapter_metadata"].update(time_scale=1.0)),
            "env_metadata": dict(meta_fn=lambda m: m["env_metadata"].update(extra=1)),
            "run_config.checkpoint_sha256": dict(
                meta_fn=set_both("checkpoint_sha256", "other"),
                records_fn=lambda rs: [dict(r, checkpoint_sha256="other") for r in rs]),
            "scene ids / episode seeds differ": dict(
                records_fn=lambda rs: [dict(r, initial_state_id=r["initial_state_id"] + "x") for r in rs]),
        }
        for expected, change in cases.items():
            with self.subTest(expected=expected):
                new, base = self.roots()
                build_matrix(new, base)
                edit(cond_path(new), **change)
                r = self.analyze(new, base)
                self.assertEqual(r["status"], "invalid")
                self.assertEqual(r["paired"], [])
                mismatches = [m for p in r["audit"]["pair_mismatches"] for m in p["mismatches"]]
                self.assertIn(expected, mismatches)

    def test_change_on_both_h_sides_is_caught_by_design_audit(self):
        def design(r):
            return [m for p in r["audit"]["design_mismatches"] for m in p["mismatches"]]

        # checkpoint changed for K1 on both H sides: the H2-H8 K1 pair still matches
        new, base = self.roots()
        build_matrix(new, base)
        ckpt = {"checkpoint_sha256": "other-ckpt"}
        for root, h in ((new, 2), (base, 8)):
            set_condition(root, ("can", "flow", 0, 1), h, rc_fields=ckpt, am_fields=ckpt)
        r = self.analyze(new, base)
        self.assertFalse(any("K1vsK1" in p["pair"] and "can/flow/seed0" in p["pair"]
                             for p in r["audit"]["pair_mismatches"]))
        self.assertEqual((r["status"], r["paired"]), ("invalid", []))
        self.assertIn("run_config.checkpoint_sha256", design(r))

        # bank changed for one whole method (every seed, K and H): only the task-level check sees it
        new, base = self.roots()
        build_matrix(new, base)
        for seed, k in itertools.product(rm.TRAIN_SEEDS, rm.STEPS):
            for root, h in ((new, 2), (base, 8)):
                set_condition(root, ("can", "diffusion", seed, k), h, rc_fields={"bank_sha256": "other-bank"})
        r = self.analyze(new, base)
        self.assertEqual(r["audit"]["pair_mismatches"], [])
        self.assertEqual((r["status"], r["paired"]), ("invalid", []))
        self.assertIn("run_config.bank_sha256", design(r))

    def test_duplicate_scenes_and_condition_files(self):
        new, base = self.roots()
        build_matrix(new, base)
        edit(cond_path(new), records_fn=lambda rs: rs[1].update(initial_state_id=rs[0]["initial_state_id"]))
        r = self.analyze(new, base)
        self.assertEqual(r["status"], "invalid")
        self.assertTrue(any("duplicate scenes" in e for e in r["audit"]["H2"]["invalid"][0]["errors"]))

        new, base = self.roots()
        build_matrix(new, base)
        write_condition(new, name="flow_rerun")
        r = self.analyze(new, base)
        self.assertEqual((r["status"], r["paired"]), ("invalid", []))
        self.assertTrue(any("duplicate condition files" in e for e in r["audit"]["H2"]["invalid"][0]["errors"]))


class TestConditionAudit(ReplanningCase):
    def load_with(self, records_fn=None, meta_fn=None, expected=N, delete_meta=False):
        new, _ = self.roots()
        path = write_condition(new)
        edit(path, meta_fn=meta_fn, records_fn=records_fn)
        if delete_meta:
            Path(str(path) + ".meta.json").unlink()
        return rm.load_condition(path, expected)

    def test_valid_fixture(self):
        cond = self.load_with()
        self.assertTrue(cond["valid"], cond["errors"])
        self.assertEqual(cond["stats"]["nfe_per_control_step"],
                         sum(r["nfe_total"] for r in cond["records"]) / sum(r["control_steps"] for r in cond["records"]))

    def test_corrupt_lists_and_nfe(self):
        def first(**changes):
            return lambda rs: rs[0].update(changes)

        cases = {
            "nfe_per_call must be a list": first(nfe_per_call=4),
            "latency_s_per_call must be a list": first(latency_s_per_call=0.01),
            "len(nfe_per_call)": lambda rs: rs[0]["nfe_per_call"].pop(),
            "len(latency_s_per_call)": lambda rs: rs[0]["latency_s_per_call"].append(0.1),
            "nfe_total": lambda rs: rs[0].update(nfe_total=rs[0]["nfe_total"] + 1),
            "measured NFE per call": lambda rs: rs[0].update(
                nfe_per_call=[5] * rs[0]["n_calls"], nfe_total=5 * rs[0]["n_calls"]),
            "n_calls": first(n_calls=0),
            "control_steps": first(control_steps=1),
        }
        for message, fn in cases.items():
            with self.subTest(message=message):
                cond = self.load_with(records_fn=fn)
                self.assertFalse(cond["valid"])
                self.assertTrue(any(message in e for e in cond["errors"]), cond["errors"])
        for bad in (-0.1, float("nan"), True):
            with self.subTest(latency=bad):
                cond = self.load_with(records_fn=lambda rs: rs[0]["latency_s_per_call"].__setitem__(0, bad))
                self.assertTrue(any("finite and nonnegative" in e for e in cond["errors"]), cond["errors"])

    def test_error_and_artifact_episodes(self):
        for change in ({"status": "error"}, {"artifact_errors": ["video: disk full"]},
                       {"comparison_complete": False}, {"error": "RuntimeError"}):
            with self.subTest(change=change):
                self.assertFalse(self.load_with(records_fn=lambda rs: rs[0].update(change))["valid"])

    def test_meta_problems(self):
        self.assertTrue(any("missing" in e for e in self.load_with(delete_meta=True)["errors"]))
        cases = {
            "status": lambda m: m.update(status="incomplete"),
            "meta summary disagrees": lambda m: m["summary"].update(successes=m["summary"]["successes"] + 1),
            "initial_noise": lambda m: m["adapter_metadata"].update(initial_noise="randn"),
            "prediction_slice": lambda m: m["adapter_metadata"].update(prediction_slice=[1, 9]),
            "file name says": lambda m: m["run_config"].update(steps=16),
            "meta missing": lambda m: m.pop("runtime"),
            "runtime version keys": lambda m: m["runtime"].pop("diffusers"),
            "runtime version keys ": lambda m: m["runtime"].update(torch=None),
            "meta summary disagrees ": lambda m: m["summary"].update(scheduled=m["summary"]["scheduled"] + 1),
            "meta summary disagrees  ": lambda m: m["summary"].pop("completed"),
        }
        for message, fn in cases.items():
            with self.subTest(message=message):
                cond = self.load_with(meta_fn=fn)
                self.assertFalse(cond["valid"])
                self.assertTrue(any(message.strip() in e for e in cond["errors"]), cond["errors"])
        self.assertTrue(any("expected 3" in e for e in self.load_with(expected=3)["errors"]))

    def test_split_must_be_test(self):
        cond = self.load_with(records_fn=lambda rs: [dict(r, split="validation") for r in rs])
        self.assertFalse(cond["valid"])
        self.assertTrue(any("split must be 'test'" in e for e in cond["errors"]), cond["errors"])

    def test_malformed_metadata_does_not_crash(self):
        cases = {
            "task list": dict(meta_fn=lambda m: m["adapter_metadata"].update(task=["can"])),
            "env_name dict": dict(meta_fn=lambda m: m["env_metadata"].update(env_name={"a": 1})),
            "impl not dict": dict(meta_fn=lambda m: m["runtime"].update(implementation_sha256="x")),
            "summary list": dict(meta_fn=lambda m: m.update(summary=[1])),
            "split list": dict(records_fn=lambda rs: [dict(r, split=["test"]) for r in rs]),
            "nested nfe": dict(records_fn=lambda rs: rs[0].update(nfe_per_call=[[4]])),
            "noise list": dict(meta_fn=lambda m: m["adapter_metadata"].update(initial_noise=[1, 16, 7])),
            "record not dict": dict(records_fn=lambda rs: [1] + rs[1:]),
        }
        for name, change in cases.items():
            with self.subTest(case=name):
                cond = self.load_with(**change)
                self.assertFalse(cond["valid"])
                self.assertTrue(cond["errors"])

    def test_descriptive_cost_metrics(self):
        stats = self.load_with()["stats"]
        records = make_records("can", "flow", 0, 4, 2, N, default_success)
        calls = [r["n_calls"] for r in records]
        nfe = [r["nfe_total"] for r in records]
        self.assertEqual(stats["policy_calls_median"], float(np.median(calls)))
        self.assertEqual(stats["policy_calls_p95"], float(np.percentile(calls, 95)))
        self.assertEqual(stats["nfe_total_median"], float(np.median(nfe)))
        self.assertEqual(stats["nfe_total_p95"], float(np.percentile(nfe, 95)))
        self.assertEqual((stats["total_policy_calls"], stats["total_nfe"]), (sum(calls), sum(nfe)))
        self.assertAlmostEqual(stats["total_recorded_latency_s"],
                               sum(x for r in records for x in r["latency_s_per_call"]))

    def test_episode_seeds_must_be_exact(self):
        cond = self.load_with(records_fn=lambda rs: rs[1].update(episode_seed=7))
        self.assertTrue(any("episode seeds" in e for e in cond["errors"]), cond["errors"])


class TestTrainSeedAggregation(ReplanningCase):
    def test_success_rate_sample_sd_ddof1(self):
        new, base = self.roots()
        build_matrix(new, base, success_fn=lambda t, m, seed, k, h, i: i < 2 - seed)  # SR 1, 0.5, 0
        r = self.analyze(new, base)
        row = [a for a in r["aggregate"] if (a["task"], a["method"], a["steps"], a["action_horizon"])
               == ("can", "flow", 4, 8)][0]
        self.assertEqual(row["success_rate_per_seed"], [1.0, 0.5, 0.0])
        self.assertAlmostEqual(row["success_rate_mean"], 0.5)
        self.assertAlmostEqual(row["success_rate_sd_ddof1"], 0.5)
        self.assertNotAlmostEqual(row["success_rate_sd_ddof1"], float(np.std([1.0, 0.5, 0.0])))

    def test_paired_deltas_are_per_seed_then_aggregated(self):
        def success(task, method, seed, k, h, i):
            return True if h == 2 and seed != 1 else i < 1  # H8: [T, F]; H2 seeds 0, 2: [T, T]

        new, base = self.roots()
        build_matrix(new, base, success_fn=success)
        r = self.analyze(new, base)
        self.assertEqual(r["status"], "complete")
        per_seed = sorted(rows(r, "H2-H8", task="can", method="flow", steps_new=4), key=lambda p: p["train_seed"])
        self.assertEqual([p["success_rate_diff"] for p in per_seed], [0.5, 0.0, 0.5])
        self.assertTrue(all(p["n_pairs"] == N for p in per_seed))  # 2 scenes per seed, never pooled
        self.assertIsNotNone(per_seed[0]["bootstrap_ci_low"])
        self.assertIsNone(per_seed[1]["bootstrap_ci_low"])
        agg = rows(r, "H2-H8", "across_train_seeds", task="can", method="flow", steps_new=4)[0]
        self.assertEqual(agg["n_train_seeds"], 3)
        self.assertEqual(agg["success_rate_diff_per_seed"], [0.5, 0.0, 0.5])
        self.assertAlmostEqual(agg["success_rate_diff_mean"], 1 / 3)
        self.assertAlmostEqual(agg["success_rate_diff_sd_ddof1"], float(np.std([0.5, 0.0, 0.5], ddof=1)))
        self.assertFalse(agg["equivalence_established"])


class TestLatencyProvenance(ReplanningCase):
    GPU = {"physical_gpu_uuid": "GPU-abc", "no_shared_load": True}

    def assert_not_official(self, r, reason):
        self.assertFalse(r["official_latency_comparison"])
        self.assertFalse(r["timing_evidence"]["valid"])
        self.assertTrue(any(reason in x for x in r["latency_comparison_reasons"]), r["latency_comparison_reasons"])
        self.assertTrue(any(reason in x for x in r["timing_evidence"]["reasons"]), r["timing_evidence"]["reasons"])
        if r["status"] == "complete":
            p = rows(r, "H2-H8")[0]
            self.assertIsNone(p["latency_per_call_median_s_diff"])
            self.assertIsNone(p["total_recorded_latency_s_diff"])
            self.assertIsNotNone(p["descriptive_latency_per_call_median_s_baseline"])
            agg = rows(r, "H2-H8", "across_train_seeds")[0]
            self.assertIsNone(agg["latency_per_call_median_s_diff_mean"])

    def test_matching_evidence_allows_official_latency(self):
        new, base = self.roots()
        build_matrix(new, base, provenance={2: self.GPU, 8: self.GPU})
        evidence = write_evidence(new.parent / "evidence")  # artifact paths are relative to this JSON
        r = self.analyze(new, base, timing_evidence=evidence)
        self.assertTrue(r["official_latency_comparison"], r["latency_comparison_reasons"])
        self.assertTrue(r["timing_evidence"]["valid"])
        cal = r["timing_evidence"]["calibration"]
        self.assertTrue(cal["passed"])
        self.assertEqual(len(cal["checks"]), 6)
        self.assertIn("NOT a statistical equivalence test", cal["kind"])
        self.assertIn("artifact identity only", r["timing_evidence"]["limitation"])
        p = rows(r, "H2-H8")[0]
        self.assertIsNotNone(p["latency_per_call_median_s_diff"])
        self.assertIsNotNone(p["total_recorded_latency_s_diff"])

    def test_bare_provenance_booleans_and_same_device_are_refused(self):
        new, base = self.roots()
        build_matrix(new, base, provenance={2: self.GPU, 8: self.GPU})  # both cuda:0, no_shared_load: true
        r = self.analyze(new, base)
        self.assertEqual(r["status"], "complete")
        self.assert_not_official(r, "no --timing-evidence supplied")
        self.assertFalse(r["timing_evidence"]["supplied"])
        self.assert_not_official(self.analyze(new, base, timing_evidence=new.parent / "absent.json"), "missing")

    def test_bad_evidence_is_refused(self):
        def doc_change(fn):
            return dict(mutate=lambda doc, folder: fn(doc))

        def receipt_change(fn):
            return dict(receipt_mutate=fn)

        def check0(**changes):
            return receipt_change(lambda rc: rc["checks"][0].update(changes))

        def unlink(doc, folder):
            (folder / "logs" / "new-gpu.log").unlink()

        cases = {
            "logs/new-gpu.log does not exist": dict(mutate=unlink),
            "baseline.evidence[0]: sha256 mismatch": doc_change(
                lambda d: d["baseline"]["evidence"][0].update(sha256="0" * 64)),
            "calibration.receipt: sha256 mismatch": doc_change(
                lambda d: d["calibration"]["receipt"].update(sha256="0" * 64)),
            "new: evidence runtime differs from sidecar runtime on ['torch']": doc_change(
                lambda d: d["new"]["runtime"].update(torch="2.3.0")),
            "baseline: evidence dtype": doc_change(lambda d: d["baseline"].update(dtype="float16")),
            "baseline: exclusive is None": doc_change(lambda d: d["baseline"].update(exclusive=None)),
            "new: exclusive is None": doc_change(lambda d: d["new"].pop("exclusive")),
            "gpu_uuid differ": doc_change(lambda d: d["new"].update(gpu_uuid="GPU-x")),
            "cpu_threads differ": doc_change(lambda d: d["new"].update(cpu_threads=4)),
            "schema_version 1": doc_change(lambda d: d.update(schema_version=2)),
            "outside +/-10%": check0(latency_median_s=0.002, ratio=0.2),
            "recorded ratio": check0(ratio=1.0),
            "n_scenes 2 != 3": check0(n_scenes=2),
            "finite and positive": check0(baseline_latency_median_s=0.0),
            "not a can": check0(task="square"),
            "exactly the 6 unique": receipt_change(lambda rc: rc["checks"].pop()),
            "exactly the 6 unique ": receipt_change(lambda rc: rc["checks"].__setitem__(1, dict(rc["checks"][0]))),
            "stage 'validation'": receipt_change(lambda rc: rc.update(stage="validation")),
            "pass is not true": receipt_change(lambda rc: rc.update(**{"pass": False})),
            "latency_tolerance": receipt_change(lambda rc: rc.update(latency_tolerance=0.2)),
        }
        new, base = self.roots()
        build_matrix(new, base, provenance={2: self.GPU, 8: self.GPU})
        for i, (reason, kw) in enumerate(cases.items()):
            with self.subTest(reason=reason):
                evidence = write_evidence(new.parent / f"evidence{i}", **kw)
                r = self.analyze(new, base, timing_evidence=evidence)
                self.assertEqual(r["status"], "complete")
                self.assert_not_official(r, reason.strip())

    def test_sidecar_gpu_declaration_conflict(self):
        new, base = self.roots()
        build_matrix(new, base, provenance={2: self.GPU, 8: dict(self.GPU, physical_gpu_uuid="GPU-x")})
        r = self.analyze(new, base, timing_evidence=write_evidence(new.parent / "evidence"))
        self.assert_not_official(r, "baseline: sidecar timing_provenance GPU UUID conflicts")

    def test_evidence_reasons_reported_when_incomplete(self):
        new, base = self.roots()
        build_matrix(new, base, hs=(8,))
        evidence = write_evidence(new.parent / "evidence",
                                  mutate=lambda d, f: d["baseline"]["evidence"][0].update(sha256="0" * 64))
        r = self.analyze(new, base, timing_evidence=evidence)
        self.assertEqual((r["status"], r["paired"]), ("incomplete", []))
        self.assertIn("audit status is incomplete", r["latency_comparison_reasons"])
        self.assert_not_official(r, "baseline.evidence[0]: sha256 mismatch")
        self.assert_not_official(r, "new: no valid conditions")

    def test_timing_flag_mismatch(self):
        new, base = self.roots()
        build_matrix(new, base, provenance={2: self.GPU, 8: self.GPU})
        edit(cond_path(new), records_fn=lambda rs: [dict(r, timing="not_comparable_video_or_no_warmup") for r in rs])
        r = self.analyze(new, base, timing_evidence=write_evidence(new.parent / "evidence"))
        self.assertTrue(r["timing_evidence"]["valid"], r["timing_evidence"]["reasons"])
        self.assertFalse(r["official_latency_comparison"])
        self.assertIn("new: records not marked timing comparable", r["latency_comparison_reasons"])
        flags = [s for s in r["per_seed"] if s["path"] == str(cond_path(new))][0]
        self.assertFalse(flags["timing_comparable"])
        self.assertIsNotNone(flags["latency_per_call_p95_s"])


class TestOutputs(ReplanningCase):
    def test_writer_and_cli(self):
        new, base = self.roots()
        build_matrix(new, base)
        out = new.parent / "analysis"
        evidence = write_evidence(new.parent / "evidence")
        code = rm.main(["--new-results", str(new), "--baseline-results", str(base), "--output-dir", str(out),
                        "--expected-episodes", str(N), "--n-boot", "100", "--timing-evidence", str(evidence)])
        self.assertEqual(code, 0)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["status"], "complete")
        self.assertTrue(summary["official_latency_comparison"], summary["latency_comparison_reasons"])
        self.assertEqual(summary["inputs"]["timing_evidence"], str(evidence))
        with open(out / "per-seed.csv") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 180)
        with open(out / "paired.csv") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 90 + 30 + 30 + 10)
        with self.assertRaises(FileExistsError):
            rm.write_outputs(rm.analyze(new, base, expected_episodes=N, n_boot=100), out)

    def test_cli_incomplete_exit_code(self):
        new, base = self.roots()
        build_matrix(new, base, hs=(8,))
        out = new.parent / "analysis"
        code = rm.main(["--new-results", str(new), "--baseline-results", str(base), "--output-dir", str(out),
                        "--expected-episodes", str(N)])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads((out / "summary.json").read_text())["paired"], [])


# ---------------------------------------------------------------- task subsets, several roots, timing replay

REPLAY_N = rm.TIMING_REPLAY_EPISODES  # the timing_replay receipt contract fixes 50 episodes
FOUR_TASKS = ["can", "square", "lift", "tool_hang"]


def all_success(*args):
    return True  # 3 policy calls per episode keeps the 50-episode replay fixture small


def write_runner(root, tasks, h=2, n=N, folder=None, **kw):
    """Runner layout <root>/main/outputs/<task>_<method>_seed<s>_k<K>_h<H>.jsonl (or a given folder)."""
    folder = Path(folder) if folder is not None else Path(root) / "main" / "outputs"
    for task, method, seed, k in itertools.product(tasks, rm.METHODS, rm.TRAIN_SEEDS, rm.STEPS):
        write_condition(root, task, method, seed, k, h, n=n, name=f"{task}_{method}", folder=folder, **kw)
    return folder


def write_historical(root, tasks, n=N):
    for task, method, seed, k in itertools.product(tasks, rm.METHODS, rm.TRAIN_SEEDS, rm.STEPS):
        write_condition(root, task, method, seed, k, 8, n=n)


def replay_receipt(replay_dir):
    """Prepare-agent timing_replay receipt built from the actual replay files (synthetic fixture)."""
    checks = []
    for method, seed, k in itertools.product(rm.METHODS, rm.TRAIN_SEEDS, rm.STEPS):
        path = Path(replay_dir) / f"transport_{method}_seed{seed}_k{k}_h8.jsonl"
        rc = run_config("transport", method, seed, k, 8)
        checks.append({"name": path.stem, "task": "transport", "method": method, "train_seed": seed, "steps": k,
                       "episodes": REPLAY_N, "bank_sha256": rc["bank_sha256"],
                       "checkpoint_sha256": rc["checkpoint_sha256"], "jsonl_sha256": sha(path),
                       "meta_sha256": sha(str(path) + ".meta.json")})
    return {"experiment_id": "synthetic", "worker": "gpu0_transport", "stage": "timing_replay", "pass": True,
            "plan_sha256": "plan", "created_at": "2026-01-01T00:00:00Z", "checks": checks}


def write_replay_evidence(folder, replay_dir, receipt_mutate=None, mutate=None, affinity=("0-3", "0-3")):
    def swap(doc, folder):
        receipt = replay_receipt(replay_dir)
        if receipt_mutate:
            receipt_mutate(receipt)
        path = folder / "timing_replay.receipt.json"
        path.write_text(json.dumps(receipt))
        doc["calibration"]["receipt"] = {"path": path.name, "sha256": sha(path)}
        for side, value in zip(("baseline", "new"), affinity):
            if value is not None:
                doc[side]["cpu_affinity"] = value
        if mutate:
            mutate(doc, folder)
    return write_evidence(folder, mutate=swap)


def with_affinity(baseline, new):
    def fn(doc, folder):
        for side, value in (("baseline", baseline), ("new", new)):
            if value is not None:
                doc[side]["cpu_affinity"] = value
    return fn


class TestTaskSelection(ReplanningCase):
    def test_invalid_task_subsets_and_purpose_are_rejected(self):
        new, base = self.roots()
        build_matrix(new, base)
        for bad in ([], ["can", "can"], ["bogus"], "can", ("can", 1)):
            with self.subTest(tasks=bad), self.assertRaises(ValueError):
                self.analyze(new, base, tasks=bad)
        with self.assertRaises(ValueError):
            self.analyze(new, base, analysis_purpose="latency")
        for args in (["--tasks", "can", "can"], ["--tasks", "bogus"], ["--analysis-purpose", "x"]):
            with self.subTest(args=args), self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()):
                rm.main(["--new-results", str(new), "--baseline-results", str(base),
                         "--output-dir", str(new.parent / "never"), "--expected-episodes", str(N)] + args)
        self.assertFalse((new.parent / "never").exists())

    def test_subset_uses_only_selected_tasks(self):
        new, base = self.roots()
        build_matrix(new, base)
        cond_path(new, "square").unlink()  # outside the subset: not missing
        r = self.analyze(new, base, tasks=["lift", "can"])
        self.assertEqual(r["status"], "complete")
        self.assertEqual(r["design"]["tasks"], ["can", "lift"])
        self.assertEqual((r["design"]["conditions_per_h"], r["audit"]["H2"]["valid_conditions"]), (36, 36))
        self.assertEqual(len(rows(r, "H2-H8")), 36)
        self.assertEqual({a["task"] for a in r["aggregate"]}, {"can", "lift"})
        self.assertEqual(r["analysis_purpose"], "primary")
        self.assertEqual(r["success_rate_role"], "primary")


class TestMultipleNewRoots(ReplanningCase):
    def test_full_five_tasks_from_two_roots_complete_but_latency_refused(self):
        case = Path(self.tmp.name) / "multi"
        gpu0, gpu1, base = case / "gpu0", case / "gpu1", case / "baseline"
        write_runner(gpu0, ["transport"])
        write_runner(gpu1, FOUR_TASKS)
        write_historical(base, rm.TASK_NAMES)
        evidence = write_evidence(case / "evidence")
        r = self.analyze([gpu0, gpu1], base, timing_evidence=evidence)
        self.assertEqual(r["status"], "complete", r["audit"]["H2"]["invalid"][:2])
        self.assertTrue(r["official_comparison"])
        self.assertEqual((r["success_rate_role"], r["baseline_h8"]["role"]),
                         ("primary", "historical H8 primary success-rate reference"))
        self.assertEqual(r["audit"]["H2"]["valid_conditions"], 90)
        self.assertEqual(len(rows(r, "H2-H8")), 90)
        self.assertTrue(r["timing_evidence"]["valid"], r["timing_evidence"]["reasons"])  # evidence alone is fine
        self.assertFalse(r["official_latency_comparison"])  # ... but one file cannot cover two GPU workers
        self.assertIsNone(r["latency_gate"])
        self.assertIn(rm.MULTI_ROOT_LATENCY_REASON, r["latency_comparison_reasons"])
        self.assertIn("separate per-GPU timing reports required", rm.MULTI_ROOT_LATENCY_REASON)
        p = rows(r, "H2-H8", task="transport")[0]
        self.assertIsNone(p["latency_per_call_median_s_diff"])
        self.assertIsNotNone(p["descriptive_latency_per_call_median_s_new"])
        self.assertEqual(r["inputs"]["new_results"], [str(gpu0), str(gpu1)])
        roots = {s["task"]: s["source_root"] for s in r["per_seed"] if s["role"] == "new"}
        self.assertEqual((roots["transport"], roots["can"]), (str(gpu0), str(gpu1)))

        out = case / "analysis"
        with contextlib.redirect_stdout(io.StringIO()):
            code = rm.main(["--new-results", str(gpu0), "--new-results", str(gpu1), "--baseline-results", str(base),
                            "--output-dir", str(out), "--expected-episodes", str(N), "--n-boot", "100",
                            "--timing-evidence", str(evidence)])
        self.assertEqual(code, 0)
        summary = json.loads((out / "summary.json").read_text())
        self.assertFalse(summary["official_latency_comparison"])
        self.assertEqual(summary["inputs"]["new_results_roots"], [str(gpu0), str(gpu1)])

    def test_gpu1_four_task_timing_report_with_historical_h8(self):
        case = Path(self.tmp.name) / "gpu1"
        gpu1, base = case / "gpu1", case / "baseline"
        write_runner(gpu1, FOUR_TASKS)
        write_historical(base, rm.TASK_NAMES)  # transport is outside the selection
        evidence = write_evidence(case / "evidence", mutate=with_affinity(None, "4-7"))
        r = self.analyze(gpu1, base, tasks=FOUR_TASKS, analysis_purpose="timing", timing_evidence=evidence)
        self.assertEqual(r["status"], "complete")
        self.assertTrue(r["official_latency_comparison"], r["latency_comparison_reasons"])
        self.assertEqual(r["latency_gate"], rm.CAN6_GATE)
        self.assertFalse(r["official_comparison"])
        self.assertEqual(r["success_rate_role"], "timing_reference_descriptive_only")
        self.assertEqual(r["design"]["conditions_per_h"], 72)
        self.assertEqual(r["timing_evidence"]["cpu_affinity"]["baseline"], "unknown")
        self.assertIn("timing evidence: cpu_affinity unknown for ['baseline']", r["warnings"])
        self.assertIn(f"timing evidence: {rm.CPU_LOAD_WARNING}", r["warnings"])

        evidence = write_evidence(case / "evidence2", mutate=with_affinity("0-3", "4-7"))
        r = self.analyze(gpu1, base, tasks=FOUR_TASKS, analysis_purpose="timing", timing_evidence=evidence)
        self.assertTrue(r["official_latency_comparison"])  # affinity mismatch warns, never fails
        self.assertTrue(any("cpu_affinity differs" in w for w in r["warnings"]))

    def test_cross_root_duplicate_is_rejected_even_with_same_content(self):
        case = Path(self.tmp.name) / "dup"
        a, b, base = case / "a", case / "b", case / "baseline"
        write_runner(a, rm.TASK_NAMES)
        write_historical(base, rm.TASK_NAMES)
        copy = write_condition(b, "can", "flow", 0, 4, 2, name="can_flow", folder=b / "main" / "outputs")
        original = a / "main" / "outputs" / copy.name
        self.assertEqual(sha(copy), sha(original))
        r = self.analyze([a, b], base)
        self.assertEqual((r["status"], r["paired"]), ("invalid", []))
        self.assertEqual(r["audit"]["cross_root_duplicates"][0]["paths"], [str(original), str(copy)])
        self.assertTrue(any("duplicate condition across --new-results roots" in e
                            for c in r["audit"]["H2"]["invalid"] for e in c["errors"]))
        for bad in ([a, a], [a, a / "main"], []):
            with self.subTest(roots=bad), self.assertRaises(ValueError):
                self.analyze(bad, base)


class TestTimingReplayLayout(ReplanningCase):
    def test_primary_excludes_timing_replay_and_timing_rejects_duplicate_h8(self):
        new, base = self.roots()
        build_matrix(new, base)
        decoy = write_condition(base, "can", "flow", 0, 4, 8, name="can_flow", folder=base / "timing_replay" / "outputs")
        h2_decoy = write_condition(new, "can", "flow", 0, 4, 2, name="can_flow",
                                   folder=new / "timing_replay" / "outputs")
        r = self.analyze(new, base)
        self.assertEqual(r["status"], "complete")
        self.assertEqual(r["audit"]["excluded_timing_replay_files"], {"H2": [str(h2_decoy)], "H8": [str(decoy)]})
        self.assertFalse(any("timing_replay" in (s["path"] or "") for s in r["per_seed"]))
        self.assertEqual(r["baseline_h8"]["timing_replay_outputs"], "excluded")
        self.assertEqual(r["baseline_h8"]["valid_conditions_by_source"], {"main": 90, "timing_replay": 0})

        # timing purpose reads the replay layout; the same condition also in <task>/main is never overwritten
        r = self.analyze(new, base, analysis_purpose="timing")
        self.assertEqual((r["status"], r["paired"]), ("invalid", []))
        self.assertTrue(any("duplicate condition files" in e for c in r["audit"]["H8"]["invalid"] for e in c["errors"]))
        self.assertEqual(r["audit"]["excluded_timing_replay_files"]["H2"], [str(h2_decoy)])  # new: main only


class TestTransportTimingReplay(ReplanningCase):
    """Transport GPU0 timing report: H2 vs a full same-GPU H8 replay (50-episode receipt fixture)."""

    def setUp(self):
        super().setUp()
        case = Path(self.tmp.name) / "transport"
        self.case, self.new, self.dvkim = case, case / "new", case / "dvkim"
        write_runner(self.new, ["transport"], n=REPLAY_N, success_fn=all_success)
        self.replay = write_runner(self.dvkim, ["transport"], h=8, n=REPLAY_N, success_fn=all_success,
                                   folder=self.dvkim / "timing_replay" / "outputs")
        for path in self.replay.glob("*.jsonl"):  # replay latency 40x the new run: far outside +/-10%
            edit(path, records_fn=lambda rs: [dict(r, latency_s_per_call=[40 * x for x in r["latency_s_per_call"]])
                                              for r in rs])
        write_historical(self.dvkim, ["can"])  # unselected task under the same root
        self.n_evidence = 0

    def run_timing(self, base, evidence, purpose="timing"):
        return rm.analyze(self.new, base, expected_episodes=REPLAY_N, n_boot=100, tasks=["transport"],
                          analysis_purpose=purpose, timing_evidence=evidence)

    def evidence(self, **kw):
        self.n_evidence += 1
        return write_replay_evidence(self.case / f"evidence{self.n_evidence}", self.replay, **kw)

    def test_full_replay_is_official_labelled_timing_reference(self):
        evidence = self.evidence()
        for base in (self.dvkim, self.dvkim / "timing_replay"):
            with self.subTest(base=base.name):
                r = self.run_timing(base, evidence)
                self.assertEqual(r["status"], "complete", (r["audit"]["H8"]["invalid"][:1], r["audit"]["H8"]["missing"][:1]))
                self.assertTrue(r["official_latency_comparison"], r["latency_comparison_reasons"])
                self.assertEqual((r["analysis_purpose"], r["success_rate_role"]),
                                 ("timing", "timing_reference_descriptive_only"))
                self.assertFalse(r["official_comparison"])
                self.assertFalse(r["official_success_rate_comparison"])
                self.assertIn("do not replace", r["success_rate_note"])
                self.assertEqual(r["latency_gate"], rm.TIMING_REPLAY_GATE)
                cal = r["timing_evidence"]["calibration"]
                self.assertEqual((cal["gate"], cal["passed"], len(cal["checks"])), (rm.TIMING_REPLAY_GATE, True, 18))
                self.assertFalse(cal["equivalence_established"])
                self.assertFalse(cal["historical_latency_match_required"])
                self.assertIn("NOT a statistical equivalence test", cal["kind"])
                self.assertEqual(r["baseline_h8"]["valid_conditions_by_source"], {"main": 0, "timing_replay": 18})
                self.assertEqual(r["timing_evidence"]["cpu_affinity"]["new"], "0-3")
                primary = rows(r, "H2-H8")
                self.assertEqual((len(primary), len(rows(r, "K4H2-K16H8"))), (18, 6))
                self.assertTrue(all(p["success_rate_role"] == "timing_reference_descriptive_only" for p in primary))
                p = primary[0]
                self.assertIsNotNone(p["latency_per_call_median_s_diff"])
                ratio = p["descriptive_latency_per_call_median_s_baseline"] / p["descriptive_latency_per_call_median_s_new"]
                self.assertAlmostEqual(ratio, 40.0)  # no cross-GPU +/-10% gate for a full same-GPU replay

    def test_primary_excludes_replay_and_rejects_replay_receipt(self):
        r = self.run_timing(self.dvkim, self.evidence(), purpose="primary")
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(r["audit"]["H8"]["missing_conditions"], 18)
        self.assertEqual(len(r["audit"]["excluded_timing_replay_files"]["H8"]), 18)
        self.assertFalse(r["official_latency_comparison"])
        self.assertTrue(any("valid only with --analysis-purpose timing" in x for x in r["timing_evidence"]["reasons"]))
        reasons, _ = rm.validate_timing_replay_receipt(replay_receipt(self.replay), {}, tasks=("can", "transport"))
        self.assertTrue(any("requires --tasks exactly transport" in x for x in reasons))

    def test_bad_replay_receipts_are_refused(self):
        def check0(**changes):
            return dict(receipt_mutate=lambda rc: rc["checks"][0].update(changes))

        def unlink(doc, folder):
            (folder / "timing_replay.receipt.json").unlink()

        cases = [
            ("calibration.receipt: timing_replay.receipt.json does not exist", dict(mutate=unlink)),
            ("calibration.receipt: sha256 mismatch", dict(
                mutate=lambda d, f: d["calibration"]["receipt"].update(sha256="0" * 64))),
            ("jsonl_sha256 mismatch", check0(jsonl_sha256="0" * 64)),
            ("meta_sha256 mismatch", check0(meta_sha256="0" * 64)),
            ("checkpoint_sha256 differs from loaded run_config", check0(checkpoint_sha256="other")),
            ("bank_sha256 differs from loaded run_config", check0(bank_sha256="other")),
            ("episodes 49 != 50", check0(episodes=49)),
            ("['meta_sha256'] missing", dict(receipt_mutate=lambda rc: rc["checks"][0].pop("meta_sha256"))),
            ("not a transport", check0(train_seed=5)),
            ("exactly the 18 unique", dict(receipt_mutate=lambda rc: rc["checks"].__setitem__(1, dict(rc["checks"][0])))),
            ("exactly the 18 unique", dict(receipt_mutate=lambda rc: rc["checks"].pop())),
            ("exactly the 18 unique", dict(receipt_mutate=lambda rc: rc.update(checks=[]))),  # pass flag alone
            ("timing_replay receipt checks must be a list", dict(receipt_mutate=lambda rc: rc.pop("checks"))),
            ("worker 'gpu1_four_task'", dict(receipt_mutate=lambda rc: rc.update(worker="gpu1_four_task"))),
            ("timing_replay receipt pass is not true", dict(receipt_mutate=lambda rc: rc.update(**{"pass": False}))),
            ("gpu_uuid differ", dict(mutate=lambda d, f: d["new"].update(gpu_uuid="GPU-other"))),
            ("new: exclusive is None", dict(mutate=lambda d, f: d["new"].pop("exclusive"))),
        ]
        for reason, kw in cases:
            with self.subTest(reason=reason):
                r = self.run_timing(self.dvkim, self.evidence(**kw))
                self.assertEqual(r["status"], "complete")
                self.assertFalse(r["official_latency_comparison"])
                self.assertFalse(r["timing_evidence"]["valid"])
                self.assertTrue(any(reason in x for x in r["timing_evidence"]["reasons"]), r["timing_evidence"]["reasons"])
                self.assertIsNone(rows(r, "H2-H8")[0]["latency_per_call_median_s_diff"])

        # the Can6 calibration receipt cannot stand in for the replay of timing_replay outputs
        r = self.run_timing(self.dvkim, write_evidence(self.case / "can6"))
        self.assertFalse(r["official_latency_comparison"])
        self.assertTrue(any("only a timing_replay receipt can validate them" in x
                            for x in r["timing_evidence"]["reasons"]))


if __name__ == "__main__":
    unittest.main()
