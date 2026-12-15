"""Hawk Slurm migration (1106_replanning-hawk): synthetic inputs, fake Slurm, GPU and evaluator.

Two workers in one job: worker0 can/square/lift/tool_hang, worker1 transport. No scheduler,
GPU, simulator or real checkpoint is used.
"""
import copy
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from experiment_tools import common, design, evaluation  # noqa: E402
from experiment_tools.analysis import evidence  # noqa: E402
from experiment_tools.h200 import stages as h200_stages  # noqa: E402
from experiment_tools.hawk import (cli as hawk_cli, config as hawk_config, profile as hawk_profile,  # noqa: E402
                                   report as hawk_report, slurm, stages, worker as hawk_worker)
from experiment_tools.paired import launch as engine, plan as paired_plan  # noqa: E402
from experiment_tools.paired.spec import PairedDesign, VERSIONS  # noqa: E402
from test_replanning import Baseline, edit_json, quiet, snapshot, write_condition  # noqa: E402

HOST = "hawk-gpu01"
JOB = "4242"
UUIDS = {"worker0": "GPU-0a0a0a0a-1111-2222-3333-444444444444",
         "worker1": "GPU-1b1b1b1b-5555-6666-7777-888888888888"}
CPUS = {"worker0": [0, 1, 2, 3], "worker1": [4, 5, 6, 7]}
LIMIT = "1-12:00:00"
# neutral stand-ins for site scheduler values; nothing in the code fixes them
JOB_NAME, PARTITION, ACCOUNT, QOS = "replanning-test", "gpu-test", "acct-test", "qos-test"
H100 = {"family": "H100", "memory_mib": [79000, 82000]}


def scontrol_line(start, job=JOB, **changes):
    fields = {"JobId": job, "JobName": JOB_NAME, "UserId": "user(1000)", "JobState": "RUNNING",
              "Requeue": "0", "Restarts": "0", "TimeLimit": LIMIT, "SubmitTime": str(start - 600),
              "StartTime": str(start), "EndTime": str(start + 36 * 3600), "Partition": PARTITION,
              "Account": ACCOUNT, "QOS": QOS, "NodeList": HOST, "NumNodes": "1",
              "NumCPUs": "8", "NumTasks": "2", "CPUs/Task": "4", "OverSubscribe": "OK",
              "AllocTRES": "cpu=8,mem=64G,node=1,billing=8,gres/gpu=2"}
    fields.update(changes)
    return " ".join(f"{k}={v}" for k, v in fields.items() if v is not None) + "\n"


def slurm_env(procid, **changes):
    env = {"SLURM_JOB_ID": JOB, "SLURM_STEP_ID": "0", "SLURM_PROCID": str(procid), "SLURM_LOCALID": str(procid),
           "SLURM_NTASKS": "2", "SLURM_CPUS_PER_TASK": "4", "SLURM_JOB_NAME": JOB_NAME,
           "SLURMD_NODENAME": HOST, "CUDA_VISIBLE_DEVICES": str(procid), "SLURM_STEP_GPUS": str(procid),
           "PATH": "/usr/bin"}
    env.update(changes)
    return {k: v for k, v in env.items() if v is not None}


class TestHawkDesign(unittest.TestCase):
    def test_worker_counts_cover_the_full_matrix(self):
        counts = {w: stages.DESIGNS[w].counts() for w in stages.WORKER_ORDER}
        self.assertEqual(counts["worker0"], {"validation": {"conditions": 48, "episodes": 144},
                                             "reference": {"conditions": 72, "episodes": 3600},
                                             "main": {"conditions": 72, "episodes": 3600}})
        self.assertEqual(counts["worker1"], {"validation": {"conditions": 12, "episodes": 36},
                                             "reference": {"conditions": 18, "episodes": 900},
                                             "main": {"conditions": 18, "episodes": 900}})
        self.assertEqual(stages.TOTALS, {"validation": {"conditions": 60, "episodes": 180},
                                         "reference": {"conditions": 90, "episodes": 4500},
                                         "main": {"conditions": 90, "episodes": 4500}})
        for stage in ("validation", "reference", "main"):
            rows = [r for w in stages.WORKER_ORDER for r in stages.DESIGNS[w].matrix(stage)]
            self.assertEqual(len(rows), len(set(rows)))
            self.assertEqual(sorted(rows), sorted(h200_stages.matrix(stage)))
            self.assertEqual({r[3] for r in rows}, {1, 4, 16})
            self.assertEqual({r[5] for r in rows}, {3} if stage == "validation" else {50})
        self.assertEqual([stages.WORKER_ORDER[i] for i in (0, 1)], ["worker0", "worker1"])

    def test_coverage_rejects_overlap_missing_unknown_and_empty(self):
        cases = {
            "overlap": {"a": ("can", "square", "lift", "tool_hang"), "b": ("transport", "can")},
            "missing": {"a": ("can", "square", "lift"), "b": ("transport",)},
            "unknown": {"a": ("can", "square", "lift", "tool_hang"), "b": ("transport", "door")},
            "empty": {"a": tuple(design.TASKS), "b": ()},
            "duplicate": {"a": ("can", "can", "square", "lift", "tool_hang", "transport")},
        }
        for label, workers in cases.items():
            with self.subTest(label), self.assertRaises(common.BlockedError):
                stages.check_coverage(workers)

    def test_design_parameters_are_explicit(self):
        for tasks in ((), ("square", "can"), ("can", "can"), ("door",), ["can"]):
            with self.subTest(tasks=tasks), self.assertRaises(common.BlockedError):
                PairedDesign(stages.EXPERIMENT_ID, "A100", tasks=tasks)
        with self.assertRaises(common.BlockedError):
            stages.worker_design("worker2")
        w1 = stages.DESIGNS["worker1"]
        self.assertEqual(w1.root_parts, (stages.EXPERIMENT_ID, "worker1"))
        self.assertEqual(w1.identity(), {"experiment_id": stages.EXPERIMENT_ID, "worker": "worker1",
                                         "tasks": ["transport"]})
        h200 = h200_stages.DESIGN
        self.assertEqual((h200.tasks, h200.worker, h200.identity()),
                         (design.TASKS, None, {"experiment_id": h200_stages.EXPERIMENT_ID}))
        self.assertEqual(h200.allocation_exact, (("exclusive", True),))

    def test_sbatch_template_matches_request(self):
        text = (ROOT / "configs" / "replanning-slurm.sbatch").read_text()
        directives = dict(re.findall(r"^#SBATCH --([a-z-]+)(?:=(\S+))?$", text, re.M))
        s = stages.SLURM
        # An explicit --gres GPU request is kept for sites whose submit filter requires one.
        self.assertEqual(s["gres"], f"gpu:{s['ntasks'] * s['gpus_per_task']}")
        # Partition, account and QOS come from the caller's sbatch flags or site defaults.
        self.assertEqual(directives, {
            "job-name": "replanning",
            "nodes": "1", "ntasks": "2", "gpus-per-task": "1", "gres": s["gres"], "cpus-per-task": "4",
            "mem": s["mem"],
            "time": s["time"], "no-requeue": "", "output": "%x-%j.out"})
        for key in ("job_name", "partition", "account", "qos"):
            self.assertNotIn(key, s)
        self.assertEqual(stages.MAX_WALL_S, slurm.time_limit_seconds(s["time"]))
        sruns = [line for line in text.splitlines() if line.strip().startswith("srun")]
        self.assertEqual(len(sruns), 1)
        launch = text[text.index("\nsrun"):]
        for flag in ("--ntasks=2", "--gpus-per-task=1", "--gpu-bind=single:1", "--cpus-per-task=4",
                     "--cpu-bind=cores", "--kill-on-bad-exit=1", "scripts/hawk_replanning.py\" worker --config"):
            self.assertIn(flag, launch)
        for forbidden in ("--exclusive", "/Users/", "scancel", "--requeue\n", "CUDA_VISIBLE_DEVICES="):
            self.assertNotIn(forbidden, text)
        for doc in ("docs/hawk.md", "configs/replanning-slurm.sbatch", "scripts/hawk_replanning.py"):
            self.assertNotIn("/Users/", (ROOT / doc).read_text())


class TestSlurm(unittest.TestCase):
    def setUp(self):
        self.start = int(time.time()) - 60

    def test_task_environment_selects_worker(self):
        for procid, worker in ((0, "worker0"), (1, "worker1")):
            env = slurm.read_slurm_env(slurm_env(procid))
            self.assertEqual((env["worker"], env["cuda_visible_devices"], env["job_id"], env["job_name"]),
                             (worker, str(procid), JOB, JOB_NAME))
        self.assertEqual(slurm.read_slurm_env(slurm_env(0, SLURM_JOB_NAME="any-name"))["job_name"], "any-name")
        cases = {"no step": {"SLURM_STEP_ID": None}, "batch step": {"SLURM_STEP_ID": "4294967291"},
                 "extern step": {"SLURM_STEP_ID": "4294967292"}, "third task": {"SLURM_PROCID": "2"},
                 "one task": {"SLURM_NTASKS": "1"}, "cpus": {"SLURM_CPUS_PER_TASK": "8"},
                 "no job name": {"SLURM_JOB_NAME": None}, "blank job name": {"SLURM_JOB_NAME": ""},
                 "two GPUs": {"CUDA_VISIBLE_DEVICES": "0,1"},
                 "no GPU": {"CUDA_VISIBLE_DEVICES": ""}, "no node": {"SLURMD_NODENAME": None},
                 "no job": {"SLURM_JOB_ID": None}}
        for label, change in cases.items():
            with self.subTest(label), self.assertRaises(common.BlockedError):
                slurm.read_slurm_env(slurm_env(0, **change))

    def test_expiry_is_scheduler_end_time_in_utc(self):
        env = slurm.read_slurm_env(slurm_env(1))
        job = slurm.scheduler_state(scontrol_line(self.start), env)
        self.assertEqual(job["time_limit_s"], 36 * 3600)
        self.assertEqual(job["expires_at"], slurm.utc(self.start + 36 * 3600))
        self.assertTrue(job["expires_at"].endswith("+00:00"))
        self.assertEqual(job["fields"]["EndTime"], str(self.start + 36 * 3600))
        self.assertIn("JobId=4242", job["raw"])
        self.assertEqual(job["observed"], {"job_name": JOB_NAME, "partition": PARTITION, "account": ACCOUNT,
                                           "qos": QOS})

    def test_site_without_account_or_qos(self):
        env = slurm.read_slurm_env(slurm_env(0))
        for changes in ({"Account": "(null)", "QOS": None}, {"Account": None, "QOS": "(null)"}):
            job = slurm.scheduler_state(scontrol_line(self.start, **changes), env)
            self.assertEqual(job["observed"], {"job_name": JOB_NAME, "partition": PARTITION, "account": None,
                                               "qos": None})

    def test_scheduler_record_failures(self):
        env = slurm.read_slurm_env(slurm_env(0))
        old = int(time.time()) - 40 * 3600
        cases = {
            "pending": {"JobState": "PENDING"}, "no partition": {"Partition": None},
            "null partition": {"Partition": "(null)"}, "other job name": {"JobName": "other"},
            "requeue allowed": {"Requeue": "1"},
            "requeued": {"Restarts": "1"}, "local time": {"EndTime": "2026-11-07T12:00:00"},
            "inconsistent end": {"EndTime": str(self.start + 3600)},
            "over 36h": {"TimeLimit": "2-00:00:00", "EndTime": str(self.start + 48 * 3600)},
            "one gpu": {"AllocTRES": "cpu=8,mem=64G,node=1,gres/gpu=1"}, "other node": {"NodeList": "hawk-gpu02"},
            "other job": {"JobId": "1"}, "expired": {"StartTime": str(old), "EndTime": str(old + 36 * 3600)},
        }
        for label, change in cases.items():
            with self.subTest(label), self.assertRaises(common.BlockedError):
                slurm.scheduler_state(scontrol_line(self.start, **change), env)
        with self.assertRaisesRegex(common.BlockedError, "2 job records"):
            slurm.scheduler_state(scontrol_line(self.start) * 2, env)

    def test_time_limit_formats(self):
        for value, seconds in (("1-12:00:00", 129600), ("36:00:00", 129600), ("90", 5400), ("10:30", 630),
                               ("1-02", 93600), ("1-02:03", 93780)):
            self.assertEqual(slurm.time_limit_seconds(value), seconds, value)
        for value in ("UNLIMITED", "", "1-x"):
            with self.assertRaises(common.BlockedError):
                slurm.time_limit_seconds(value)

    def test_allocation_record_and_live_recheck(self):
        design_ = stages.DESIGNS["worker1"]
        env = slurm.read_slurm_env(slurm_env(1))
        profile = {"gpu_uuid": UUIDS["worker1"], "host": HOST, "cpu_affinity": CPUS["worker1"]}
        job = slurm.scheduler_state(scontrol_line(self.start), env)
        doc = slurm.allocation_doc(design_, env, profile, job)
        self.assertEqual((doc["slurm_cuda_visible_devices"], doc["slurm_job_id"], doc["slurm_step_id"],
                          doc["expires_source"], doc["worker"]), ("1", JOB, "0", "scontrol EndTime", "worker1"))
        self.assertEqual({k: doc[k] for k in ("job_name", "partition", "account", "qos")},
                         {"job_name": JOB_NAME, "partition": PARTITION, "account": ACCOUNT, "qos": QOS})
        self.assertEqual(slurm.check_scheduler_evidence(doc), doc)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "allocation.json"
            common.dump_json(path, doc)
            self.assertEqual(slurm.live_allocation(path, profile, design_, env,
                                                   lambda j: scontrol_line(self.start)), doc)
            with self.assertRaisesRegex(common.BlockedError, "EndTime changed"):
                slurm.live_allocation(path, profile, design_, env,
                                      lambda j: scontrol_line(self.start + 60, EndTime=str(self.start + 60 + 129600)))
            for change in ({"Partition": "gpu-other"}, {"Account": "(null)"}, {"QOS": "qos-other"}):
                with self.subTest(live=change), self.assertRaisesRegex(common.BlockedError, "QOS changed"):
                    slurm.live_allocation(path, profile, design_, env, lambda j: scontrol_line(self.start, **change))
            other = slurm.read_slurm_env(slurm_env(1, SLURM_STEP_ID="1"))
            with self.assertRaisesRegex(common.BlockedError, "different Slurm job step"):
                slurm.live_allocation(path, profile, design_, other, lambda j: scontrol_line(self.start))
            for change in ({"partition": "gpu-other"}, {"account": None}, {"qos": "qos-other"},
                           {"job_name": "other"}):
                altered_path = Path(tmp) / f"allocation-{next(iter(change))}.json"
                common.dump_json(altered_path, dict(doc, **change))
                with self.subTest(recorded=change), self.assertRaisesRegex(common.BlockedError, "scheduler evidence"):
                    slurm.live_allocation(altered_path, profile, design_, env, lambda j: scontrol_line(self.start))
            tampered = copy.deepcopy(doc)
            tampered["scheduler_evidence"]["output"] = tampered["scheduler_evidence"]["output"].replace(
                f"Partition={PARTITION}", "Partition=gpu-other")
            with self.assertRaisesRegex(common.BlockedError, "stored scontrol fields"):
                slurm.check_scheduler_evidence(tampered)
            for change in ({"exclusive": False}, {"worker": "worker0"}, {"partition": ""}, {"job_name": None},
                           {"expires_source": "submission"}, {"slurm_job_id": ""}, {"gpu_uuid": UUIDS["worker0"]},
                           {"expires_at": "2000-01-01T00:00:00+00:00"}):
                with self.subTest(change=change), self.assertRaises(common.BlockedError):
                    engine.check_allocation_doc(dict(doc, **change), profile, slurm.datetime.now(slurm.timezone.utc),
                                                design_)
            with self.assertRaises(common.BlockedError):   # a worker record is not an H200 record
                engine.check_allocation_doc(doc, profile, slurm.datetime.now(slurm.timezone.utc),
                                            h200_stages.DESIGN)

    def test_records_of_other_sites_and_archives_use_their_own_values(self):
        design_ = stages.DESIGNS["worker0"]
        profile = {"gpu_uuid": UUIDS["worker0"], "host": HOST, "cpu_affinity": CPUS["worker0"]}
        now = slurm.datetime.now(slurm.timezone.utc)
        sites = {   # an ordinary site without account/QOS, and stand-ins for an archived Hawk record
            "plain": ("job", {"JobName": "job", "Partition": "batch", "Account": "(null)", "QOS": None}),
            "archived": ("archived-job", {"JobName": "archived-job", "Partition": "archived-partition",
                                          "Account": "archived-account", "QOS": "archived-qos"}),
        }
        for label, (name, changes) in sites.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                env = slurm.read_slurm_env(slurm_env(0, SLURM_JOB_NAME=name))
                line = scontrol_line(self.start, **changes)
                doc = slurm.allocation_doc(design_, env, profile, slurm.scheduler_state(line, env))
                expected = {k: slurm.observed(changes)[k] for k in ("job_name", "partition", "account", "qos")}
                self.assertEqual(slurm.recorded(doc), expected)
                self.assertEqual(engine.check_allocation_doc(doc, profile, now, design_), doc)
                self.assertEqual(slurm.check_scheduler_evidence(doc), doc)
                path = Path(tmp) / "allocation.json"
                common.dump_json(path, doc)
                self.assertEqual(slurm.live_allocation(path, profile, design_, env, lambda j: line), doc)
                with self.assertRaisesRegex(common.BlockedError, "differs from the expected running job"):
                    slurm.live_allocation(path, profile, design_, slurm.read_slurm_env(slurm_env(0)),
                                          lambda j: line)   # a task of a differently named job


class TestProfile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "source"
        (self.src / "policy_study").mkdir(parents=True)
        self.uuid = UUIDS["worker0"]
        self.probe = {"python": "3.11.15", "platform": "Linux", "numpy": "1.26.4", "torch": "2.5.1+cu121",
                      "robomimic": "0.5.0", "robosuite": "1.5.1", "mujoco": "3.2.7", "diffusers": "0.11.1",
                      "h5py": "3.16.0", "policy_study": str(self.src / "policy_study" / "__init__.py"),
                      "cpu_affinity": [0, 1, 2, 3], "cuda": "12.1", "cudnn": 90100, "visible_devices": 1,
                      "device_name": "NVIDIA A100-SXM4-40GB", "device_uuid": self.uuid}
        self.smi = f"{self.uuid}, NVIDIA A100-SXM4-40GB, 550.54, 40960\n"

    def run_fake(self, probe=None, smi=None):
        probe = dict(self.probe, **(probe or {}))
        smi = self.smi if smi is None else smi

        def run(cmd, **kwargs):
            if cmd[0] == "nvidia-smi":
                self.assertEqual(cmd[2], self.uuid)
                return subprocess.CompletedProcess(cmd, 0, stdout=smi)
            self.assertNotIn("torch", kwargs["env"].get("PYTHONPATH", ""))
            return subprocess.CompletedProcess(cmd, 0, stdout="{}\n" + json.dumps(probe) + "\n")
        return run

    def test_resolve_then_capture(self):
        environ = {"CUDA_VISIBLE_DEVICES": "0"}   # Slurm value, never mapped to a physical index
        uuid = hawk_profile.resolve_device(sys.executable, str(self.src), environ, run=self.run_fake())
        self.assertEqual(uuid, self.uuid)
        hawk_profile.freeze_device(environ, uuid)
        profile = hawk_profile.capture_profile(sys.executable, str(self.src), "worker0", environ,
                                               run=self.run_fake())
        self.assertEqual((profile["gpu_uuid"], profile["gpu_family"], profile["cpu_affinity"], profile["worker"]),
                         (self.uuid, "A100", [0, 1, 2, 3], "worker0"))
        self.assertEqual(set(profile["runtime"]), set(VERSIONS))

    def test_family_device_and_affinity_mismatches_block(self):
        frozen = {"CUDA_VISIBLE_DEVICES": self.uuid}
        capture = {
            "H200 in torch": ({"device_name": "NVIDIA H200"}, None),
            "H200 in nvidia-smi": (None, f"{self.uuid}, NVIDIA H200, 550.54, 143771\n"),
            "A100 80GB": (None, f"{self.uuid}, NVIDIA A100-SXM4-80GB, 550.54, 81920\n"),
            "two visible": ({"visible_devices": 2}, None),
            "other uuid": ({"device_uuid": UUIDS["worker1"]}, None),
            "no uuid": ({"device_uuid": None}, None),
            "eight CPUs": ({"cpu_affinity": list(range(8))}, None),
            "python 3.12": ({"python": "3.12.1"}, None),
            "source outside": ({"policy_study": "/elsewhere/policy_study/__init__.py"}, None),
            "smi other gpu": (None, f"{UUIDS['worker1']}, NVIDIA A100-SXM4-40GB, 550.54, 40960\n"),
        }
        for label, (probe, smi) in capture.items():
            with self.subTest(label), self.assertRaises(common.BlockedError):
                hawk_profile.capture_profile(sys.executable, str(self.src), "worker0", frozen,
                                             run=self.run_fake(probe, smi))
        for cvd in ("0,1", ""):
            with self.subTest(cvd=cvd), self.assertRaises(common.BlockedError):
                hawk_profile.resolve_device(sys.executable, str(self.src), {"CUDA_VISIBLE_DEVICES": cvd},
                                            run=self.run_fake())
        with self.assertRaisesRegex(common.BlockedError, "freeze"):
            hawk_profile.capture_profile(sys.executable, str(self.src), "worker0", {"CUDA_VISIBLE_DEVICES": "0"},
                                         run=self.run_fake())

    def test_configured_non_a100_family_and_memory(self):
        gpu = hawk_config.gpu_spec(H100)
        h100 = ({"device_name": "NVIDIA H100 80GB HBM3"}, f"{self.uuid}, NVIDIA H100 80GB HBM3, 550.54, 81559\n")
        frozen = {"CUDA_VISIBLE_DEVICES": self.uuid}
        profile = hawk_profile.capture_profile(sys.executable, str(self.src), "worker0", frozen,
                                               run=self.run_fake(*h100), gpu=gpu)
        self.assertEqual((profile["gpu_family"], profile["gpu_memory_mib"]), ("H100", 81559))
        self.assertEqual(hawk_profile.check_profile_gpu(profile, gpu), profile)
        with self.assertRaises(common.BlockedError):   # the A100 defaults reject it
            hawk_profile.check_profile_gpu(profile)
        with self.assertRaises(common.BlockedError):
            hawk_profile.capture_profile(sys.executable, str(self.src), "worker0", frozen, run=self.run_fake(*h100))
        cases = {"A100 under H100 rules": (None, None),
                 "H100 PCIe memory": (h100[0], f"{self.uuid}, NVIDIA H100 PCIe, 550.54, 40960\n")}
        for label, (probe, smi) in cases.items():
            with self.subTest(label), self.assertRaises(common.BlockedError):
                hawk_profile.capture_profile(sys.executable, str(self.src), "worker0", frozen,
                                             run=self.run_fake(probe, smi), gpu=gpu)


class HawkCase(unittest.TestCase):
    RICH_METADATA = False

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Baseline(tmp.name)
        for path in self.base.dir.rglob("*.meta.json"):
            edit_json(path, lambda d: d["runtime"].update(h5py="3.16.0"))
            if self.RICH_METADATA:
                from test_replanning_metrics import adapter_metadata
                meta = common.read_json(path)
                am = meta["adapter_metadata"]
                rich = adapter_metadata(am["task"], am["method"], am["train_seed"], am["steps"], 8)
                for key in ("checkpoint", "checkpoint_sha256", "env_metadata"):
                    rich[key] = am[key]
                meta["adapter_metadata"] = rich
                path.write_text(json.dumps(meta))
        self.tmp = self.base.tmp
        (self.tmp / "experiments").mkdir()
        self.campaign = (self.tmp / "experiments" / stages.EXPERIMENT_ID).resolve()
        runtime = {k: v for k, v in common.read_json(self.base.meta())["runtime"].items() if k in VERSIONS}
        runtime.update(platform="Linux-hawk", torch="2.5.1+cu121")
        self.profiles = {w: {"gpu_uuid": UUIDS[w], "gpu_name": "NVIDIA A100-SXM4-40GB", "driver": "test-driver",
                             "host": HOST, "python": sys.executable, "runtime": dict(runtime), "cuda": "12.1",
                             "cudnn": 90100, "cpu_affinity": CPUS[w], "env": design.FIXED_ENV,
                             "gpu_family": "A100", "gpu_memory_mib": 40960, "worker": w}
                         for w in stages.WORKER_ORDER}
        self.cfg = {"experiment_id": stages.EXPERIMENT_ID, "experiment_dir": str(self.campaign),
                    "python": sys.executable, "source_root": str(self.base.src), "orchestration_root": str(ROOT),
                    "baseline_dir": str(self.base.dir), "checkpoint_inventory": str(self.base.inventory),
                    "source_manifest": str(self.base.manifest), "validation_bank_dir": str(self.base.vdir),
                    "maps": []}
        self.config = self.tmp / "hawk-config.json"
        self.write_config()
        self.start = int(time.time()) - 60
        self.calls = []

    def write_config(self, **changes):
        self.config.write_text(json.dumps(dict(self.cfg, **changes)))

    # fakes of the GPU probe, scheduler and evaluator
    def resolve(self, python, source, environ):
        self.assertFalse(environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-"))
        return UUIDS[stages.WORKER_ORDER[int(environ["SLURM_PROCID"])]]

    def capture(self, python, source, worker, environ):
        self.assertEqual(environ["CUDA_VISIBLE_DEVICES"], UUIDS[worker])
        return copy.deepcopy(self.profiles[worker])

    def scontrol(self, job_id):
        return scontrol_line(self.start, job=job_id)

    def plan(self, worker):
        return json.loads((self.campaign / worker / "plan.json").read_text())

    def fake_output(self, worker, c):
        root = self.campaign / worker
        base = common.read_json(c["baseline"]["meta"])
        rc = {k: c[k] for k in evaluation.RUN_KEYS}
        rc["bank"] = str(evaluation.resolve(root, c["bank"]))
        h = c["action_horizon"]
        am = dict(base["adapter_metadata"], checkpoint=c["checkpoint"], action_horizon=h, prediction_slice=[1, 1 + h])
        runtime = dict(base["runtime"], **self.profiles[worker]["runtime"])
        art = evaluation.resolve(root, c["artifact_dir"]) if c["artifact_dir"] else None
        out = evaluation.resolve(root, c["out"])
        write_condition(out, rc, am, base["env_metadata"], runtime, c["bank_ids"], artifact_dir=art)
        if self.RICH_METADATA:
            from policy_study.rollout import summarize
            records = common.read_jsonl(out)
            for record in records:
                record.update(success=True, termination="success")
            out.write_text("".join(json.dumps(r) + "\n" for r in records))
            summary = summarize(records)
            edit_json(common.meta_path(out), lambda m: m.update(summary=summary))

    def runner(self, cmd, cwd, env, stdout, stderr):
        out = Path(cmd[cmd.index("--out") + 1])
        worker = out.relative_to(self.campaign).parts[0]
        root = self.campaign / worker
        c = next(c for c in self.plan(worker)["conditions"] if evaluation.resolve(root, c["out"]) == out)
        self.calls.append((worker, cmd, cwd, env))
        self.fake_output(worker, c)
        return subprocess.CompletedProcess(cmd, 0)

    def run_worker(self, procid, runner=None, **hooks):
        return quiet(hawk_worker.run_worker, self.config, slurm_env(procid), runner=runner or self.runner,
                     resolve=hooks.get("resolve", self.resolve), capture=hooks.get("capture", self.capture),
                     scontrol=hooks.get("scontrol", self.scontrol))


class TestHawkConfig(HawkCase):
    def test_config_syntax(self):
        cases = {
            "missing key": lambda d: d.pop("python"), "unknown key": lambda d: d.update(gpu="0"),
            "relative path": lambda d: d.update(source_root="baseline/source"),
            "dotdot": lambda d: d.update(baseline_dir=str(self.base.dir) + "/../x"),
            "experiment id": lambda d: d.update(experiment_id=h200_stages.EXPERIMENT_ID),
            "dir name": lambda d: d.update(experiment_dir=str(self.tmp / "experiments" / "other")),
            "maps": lambda d: d.update(maps=["relative=/abs"]), "maps type": lambda d: d.update(maps="a=b"),
            "gpu type": lambda d: d.update(gpu="H100"),
            "gpu keys": lambda d: d.update(gpu={"family": "H100"}),
            "gpu extra": lambda d: d.update(gpu=dict(H100, uuid="x")),
            "gpu family": lambda d: d.update(gpu=dict(H100, family=" ")),
            "gpu range": lambda d: d.update(gpu=dict(H100, memory_mib=[82000, 79000])),
            "gpu memory type": lambda d: d.update(gpu=dict(H100, memory_mib=[79000.5, 82000])),
            "gpu memory zero": lambda d: d.update(gpu=dict(H100, memory_mib=[0, 82000])),
        }
        for label, change in cases.items():
            doc = copy.deepcopy(self.cfg)
            change(doc)
            self.config.write_text(json.dumps(doc))
            with self.subTest(label), self.assertRaises(common.BlockedError):
                hawk_config.load_config(self.config)

    def test_gpu_setting_defaults_to_a100_40gb(self):
        self.assertEqual(hawk_config.load_config(self.config)["gpu"], {"family": "A100", "memory_mib": (38000, 42000)})
        self.write_config(gpu=H100)
        cfg = hawk_config.load_config(self.config)
        self.assertEqual(cfg["gpu"], {"family": "H100", "memory_mib": (79000, 82000)})
        self.assertEqual({d.gpu_family for d in hawk_config.designs_for(cfg).values()}, {"H100"})

    def test_unsafe_roots_and_sources_block(self):
        hawk_config.check_paths(hawk_config.load_config(self.config))
        link = self.tmp / "elsewhere"
        link.mkdir()
        (self.tmp / "links").mkdir()
        (self.tmp / "links" / stages.EXPERIMENT_ID).symlink_to(link, target_is_directory=True)
        not_exec = self.tmp / "python"
        not_exec.write_text("")
        cases = {
            "inside source": {"experiment_dir": str(self.base.src / stages.EXPERIMENT_ID)},
            "inside baseline": {"experiment_dir": str(self.base.dir / stages.EXPERIMENT_ID)},
            "inside banks": {"experiment_dir": str(self.base.vdir / stages.EXPERIMENT_ID)},
            "inside checkout": {"experiment_dir": str(ROOT / stages.EXPERIMENT_ID)},
            "symlinked root": {"experiment_dir": str(self.tmp / "links" / stages.EXPERIMENT_ID)},
            "missing parent": {"experiment_dir": str(self.tmp / "nowhere" / stages.EXPERIMENT_ID)},
            "shallow": {"experiment_dir": "/" + stages.EXPERIMENT_ID},
            "source is checkout": {"source_root": str(ROOT)},
            "other checkout": {"orchestration_root": str(self.base.src)},
            "python not executable": {"python": str(not_exec)},
            "no policy_study": {"source_root": str(self.base.dir)},
        }
        for label, change in cases.items():
            with self.subTest(label), self.assertRaises(common.BlockedError):
                hawk_config.check_paths(dict(self.cfg, **change))
        self.assertFalse((ROOT / stages.EXPERIMENT_ID).exists())
        self.assertFalse(self.campaign.exists())

    def cpu_run(self, cmd, **kwargs):
        self.assertNotIn("CUDA_VISIBLE_DEVICES", kwargs["env"])
        self.assertNotIn("import torch", cmd[-1])
        got = dict(self.profiles["worker0"]["runtime"], policy_study=str(self.base.src / "policy_study/__init__.py"),
                   cpu_affinity=[0])
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(got) + "\n")

    def test_cpu_preflight_writes_nothing(self):
        before = snapshot(self.tmp)
        summary = hawk_config.preflight(hawk_config.load_config(self.config), run=self.cpu_run)
        self.assertEqual(snapshot(self.tmp), before)
        self.assertFalse(self.campaign.exists())
        self.assertEqual(summary["totals"], stages.TOTALS)
        self.assertEqual({w: info["tasks"] for w, info in summary["workers"].items()},
                         {w: list(t) for w, t in stages.WORKERS.items()})
        self.assertTrue(all(info["plan"].startswith("absent") for info in summary["workers"].values()))
        fake = lambda cfg, run=None: json.loads(self.cpu_run([cfg["python"], "-B", "-c", ""], env={}).stdout)
        with mock.patch.object(hawk_config, "cpu_runtime", fake):
            self.assertEqual(quiet(hawk_cli.main, ["prepare", "--config", str(self.config)]), 0)
        self.assertEqual(snapshot(self.tmp), before)

    def test_preflight_blocks_pins_and_locks(self):
        def pinned(cmd, **kwargs):
            r = self.cpu_run(cmd, **kwargs)
            return subprocess.CompletedProcess(cmd, 0, stdout=r.stdout.replace('"1.26.4"', '"1.26.3"'))
        with self.assertRaisesRegex(common.BlockedError, "numpy"):
            hawk_config.preflight(hawk_config.load_config(self.config), run=pinned)
        self.campaign.mkdir()
        (self.campaign / "worker1.lock").write_text("{}")
        with self.assertRaisesRegex(common.BlockedError, "lock"):
            hawk_config.preflight(hawk_config.load_config(self.config), run=self.cpu_run)


class TestHawkWorker(HawkCase):
    def test_worker1_runs_only_transport_and_resumes_without_rewriting(self):
        self.run_worker(1)
        self.assertEqual(len(self.calls), 12 + 18 + 18)
        self.assertEqual({w for w, *_ in self.calls}, {"worker1"})
        for worker, cmd, cwd, env in self.calls:
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], UUIDS["worker1"])
            self.assertEqual({k: env[k] for k in design.FIXED_ENV}, design.FIXED_ENV)
            self.assertEqual(cwd, str(self.base.src.resolve()))
            self.assertIn("transport_", cmd[cmd.index("--out") + 1])
        root = self.campaign / "worker1"
        plan = self.plan("worker1")
        self.assertEqual((plan["worker"], plan["worker_tasks"], plan["gpu_family"], sorted(plan["tasks"])),
                         ("worker1", ["transport"], "A100", ["transport"]))
        sha = common.sha256_file(root / "plan.json")
        for stage in ("validation", "reference", "main"):
            receipt = common.read_json(root / f"{stage}_receipt.json")
            self.assertEqual((receipt["worker"], receipt["tasks"], receipt["plan_sha256"]),
                             ("worker1", ["transport"], sha))
        c = next(c for c in plan["conditions"] if c["stage"] == "main")
        alloc = common.read_json(evaluation.log_paths(c, root)[1])["allocation"]
        self.assertEqual((alloc["slurm_job_id"], alloc["slurm_step_id"], alloc["slurm_cuda_visible_devices"],
                          alloc["gpu_uuid"], alloc["expires_at"], alloc["expires_source"]),
                         (JOB, "0", "1", UUIDS["worker1"], slurm.utc(self.start + 36 * 3600), "scontrol EndTime"))
        self.assertIn(f"StartTime={self.start}", alloc["scheduler_evidence"]["output"])
        self.assertTrue((root / "allocations" / f"slurm-{JOB}.0.json").is_file())
        self.assertFalse((self.campaign / "worker1.lock").exists())
        self.assertFalse((self.campaign / "worker0").exists())

        # a later step of the same job loads and verifies the plan, skips verified outputs
        self.calls.clear()
        quiet(hawk_worker.run_worker, self.config, slurm_env(1, SLURM_STEP_ID="1"), runner=self.runner,
              resolve=self.resolve, capture=self.capture, scontrol=self.scontrol)
        self.assertEqual(self.calls, [])
        self.assertEqual(common.sha256_file(root / "plan.json"), sha)

    def test_duplicate_worker_fails_lock_before_gpu(self):
        self.campaign.mkdir()
        (self.campaign / "worker1.lock").write_text("{}")
        resolve = mock.Mock(side_effect=AssertionError("GPU probe"))
        with self.assertRaisesRegex(common.BlockedError, "worker1.lock exists"):
            self.run_worker(1, resolve=resolve)
        resolve.assert_not_called()
        self.assertEqual(self.calls, [])
        self.assertTrue((self.campaign / "worker1.lock").exists())

    def test_slurm_and_scheduler_failures_block_before_plan(self):
        resolve = mock.Mock(side_effect=AssertionError("GPU probe"))
        for change in ({"SLURM_STEP_ID": "4294967291"}, {"SLURM_PROCID": "2"}, {"CUDA_VISIBLE_DEVICES": "0,1"}):
            with self.subTest(change=change), self.assertRaises(common.BlockedError):
                quiet(hawk_worker.run_worker, self.config, slurm_env(1, **change), runner=self.runner,
                      resolve=resolve, capture=self.capture, scontrol=self.scontrol)
        resolve.assert_not_called()
        old = int(time.time()) - 40 * 3600
        with self.assertRaisesRegex(common.BlockedError, "allocation window"):
            self.run_worker(1, scontrol=lambda job: scontrol_line(old, job=job))
        with self.assertRaisesRegex(common.BlockedError, "differs from the expected running job"):
            self.run_worker(1, scontrol=lambda job: scontrol_line(self.start, job=job, JobName="other"))
        self.assertFalse((self.campaign / "worker1" / "plan.json").exists())
        self.assertFalse((self.campaign / "worker1.lock").exists())
        self.assertEqual(self.calls, [])

    def test_family_mismatch_blocks_before_plan(self):
        def h200(python, source, worker, environ):
            raise common.BlockedError("PyTorch device 0 is 'NVIDIA H200', not an A100")
        with self.assertRaisesRegex(common.BlockedError, "not an A100"):
            self.run_worker(0, capture=h200)
        self.profiles["worker0"].update(gpu_name="NVIDIA H100 80GB HBM3", gpu_family="H100", gpu_memory_mib=81559)
        with self.assertRaisesRegex(common.BlockedError, "GPU family"):   # default A100 config
            self.run_worker(0)
        self.assertFalse((self.campaign / "worker0" / "plan.json").exists())

    def test_non_a100_config_binds_plan_family(self):
        for w in stages.WORKER_ORDER:
            self.profiles[w].update(gpu_name="NVIDIA H100 80GB HBM3", gpu_family="H100", gpu_memory_mib=81559)
        self.write_config(gpu=H100)
        self.run_worker(1)
        self.assertEqual(self.plan("worker1")["gpu_family"], "H100")
        status = hawk_cli.status(hawk_config.load_config(self.config))
        self.assertEqual(status["worker1"]["main"], "18/18")
        self.calls.clear()
        quiet(hawk_worker.run_worker, self.config, slurm_env(1, SLURM_STEP_ID="1"), runner=self.runner,
              resolve=self.resolve, capture=self.capture, scontrol=self.scontrol)
        self.assertEqual(self.calls, [])
        self.write_config()   # the A100 default cannot resume or read an H100 plan
        with self.assertRaises(common.BlockedError):
            hawk_cli.status(hawk_config.load_config(self.config))
        with self.assertRaises(common.BlockedError):
            quiet(hawk_worker.run_worker, self.config, slurm_env(1, SLURM_STEP_ID="2"), runner=self.runner,
                  resolve=self.resolve, capture=self.capture, scontrol=self.scontrol)
        self.write_config(gpu=dict(H100, memory_mib=[90000, 100000]))   # same family, other memory range
        with self.assertRaisesRegex(common.BlockedError, "MiB"):
            hawk_cli.status(hawk_config.load_config(self.config))
        self.assertEqual(self.calls, [])

    def test_changed_profile_or_tampered_plan_blocks_resume(self):
        self.run_worker(1)
        n = len(self.calls)
        self.profiles["worker1"]["cpu_affinity"] = [8, 9, 10, 11]
        with self.assertRaisesRegex(common.BlockedError, "existing plan profile"):
            quiet(hawk_worker.run_worker, self.config, slurm_env(1, SLURM_STEP_ID="1"), runner=self.runner,
                  resolve=self.resolve, capture=self.capture, scontrol=self.scontrol)
        self.profiles["worker1"]["cpu_affinity"] = CPUS["worker1"]
        path = self.campaign / "worker1" / "plan.json"
        original = path.read_text()
        for label, mutate in {"worker": lambda p: p.update(worker="worker0"),
                              "tasks": lambda p: p.update(worker_tasks=["transport", "can"]),
                              "family": lambda p: p.update(gpu_family="H200"),
                              "identity": lambda p: p.update(experiment_id=h200_stages.EXPERIMENT_ID)}.items():
            edit_json(path, mutate)
            with self.subTest(label), self.assertRaises(common.BlockedError):
                paired_plan.load_plan(path, stages.DESIGNS["worker1"])
            path.write_text(original)
        (self.campaign / "worker0").mkdir()
        (self.campaign / "worker0" / "plan.json").write_text(original)   # a worker1 plan under worker0
        with self.assertRaisesRegex(common.BlockedError, "worker identity"):
            paired_plan.load_plan(self.campaign / "worker0" / "plan.json", stages.DESIGNS["worker0"])
        self.assertEqual(len(self.calls), n)

    def test_failed_condition_is_not_retried(self):
        calls = []

        def failed(cmd, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 2)
        with self.assertRaisesRegex(common.BlockedError, "failed"):
            self.run_worker(1, runner=failed)
        with self.assertRaisesRegex(common.BlockedError, "partial run"):   # left for a person to inspect
            quiet(hawk_worker.run_worker, self.config, slurm_env(1, SLURM_STEP_ID="1"), runner=failed,
                  resolve=self.resolve, capture=self.capture, scontrol=self.scontrol)
        self.assertEqual(len(calls), 1)
        self.assertFalse((self.campaign / "worker1.lock").exists())
        self.assertFalse((self.campaign / "worker1" / evaluation.LOCK_NAME).exists())

    def test_status_is_read_only(self):
        self.run_worker(1)
        before = snapshot(self.campaign)
        status = hawk_cli.status(hawk_config.load_config(self.config))
        self.assertEqual(status["worker0"], "no plan yet")
        self.assertEqual({k: status["worker1"][k] for k in ("validation", "reference", "main")},
                         {"validation": "12/12", "reference": "18/18", "main": "18/18"})
        self.assertEqual(snapshot(self.campaign), before)


class TestSameEnvironmentIdentity(unittest.TestCase):
    def test_worker_receipts_bind_exact_task_subsets(self):
        hawk, h200 = stages.EXPERIMENT_ID, h200_stages.EXPERIMENT_ID
        ok = lambda doc, tasks: evidence.same_environment_identity_errors(doc, tasks)
        self.assertEqual(ok({"experiment_id": h200}, design.TASKS), [])
        self.assertEqual(ok({"experiment_id": h200}, ("can",)), [])   # unchanged H200 subset behavior
        self.assertEqual(ok({"experiment_id": hawk, "worker": "worker1", "tasks": ["transport"]}, ("transport",)), [])
        self.assertEqual(ok({"experiment_id": hawk, "worker": "worker0",
                             "tasks": ["can", "square", "lift", "tool_hang"]},
                            ("can", "square", "lift", "tool_hang")), [])
        bad = {
            "h200 with worker": ({"experiment_id": h200, "worker": "worker1", "tasks": ["transport"]}, ("transport",)),
            "hawk without worker": ({"experiment_id": hawk}, design.TASKS),
            "unknown worker": ({"experiment_id": hawk, "worker": "worker2", "tasks": ["transport"]}, ("transport",)),
            "worker type": ({"experiment_id": hawk, "worker": ["worker1"], "tasks": ["transport"]}, ("transport",)),
            "claimed tasks": ({"experiment_id": hawk, "worker": "worker0", "tasks": ["transport"]}, ("transport",)),
            "analysis tasks": ({"experiment_id": hawk, "worker": "worker1", "tasks": ["transport"]}, design.TASKS),
            "other id": ({"experiment_id": "1106_replanning-other"}, design.TASKS),
        }
        for label, (doc, tasks) in bad.items():
            with self.subTest(label):
                self.assertTrue(ok(doc, tasks))


class TestHawkAnalysis(HawkCase):
    RICH_METADATA = True

    def test_worker_reports_then_overall_success_aggregate(self):
        self.run_worker(1)
        out = self.tmp / "analysis"
        with self.assertRaises(common.BlockedError):   # no overall before worker0 has a plan
            hawk_report.analyze(self.config, out, n_boot=10)
        self.assertFalse(out.exists())
        self.run_worker(0)
        self.assertEqual(len(self.calls), 60 + 90 + 90)
        reports, overall = hawk_report.analyze(self.config, out, n_boot=10)
        for w, report in reports.items():
            first = [report["audit"][f"H{n}"]["invalid"][:1] for n in (2, 8)]
            self.assertEqual(report["status"], "complete", (w, first))
            self.assertEqual(report["design"]["tasks"], list(stages.WORKERS[w]))
            self.assertTrue(report["official_success_rate_comparison"])
            self.assertTrue(report["official_latency_comparison"], report["latency_comparison_reasons"])
            receipt = common.read_json(out / w / "same_environment_receipt.json")
            self.assertEqual((receipt["worker"], receipt["tasks"]), (w, list(stages.WORKERS[w])))
            self.assertEqual(len(receipt["checks"]), 36 * len(stages.WORKERS[w]))
            self.assertEqual({c["task"] for c in receipt["checks"]}, set(stages.WORKERS[w]))
        self.assertEqual(overall["status"], "complete")
        self.assertTrue(overall["official_success_rate_comparison"])
        self.assertFalse(overall["official_latency_comparison"])
        self.assertNotIn("single", overall["latency_scope"].replace("one physical", ""))
        self.assertEqual({r["task"] for r in overall["aggregate"]}, set(design.TASKS))
        self.assertEqual(len(overall["per_seed"]), 2 * 90)
        for row in overall["paired"]:
            self.assertFalse(row["official_latency_comparison"])
            self.assertIsNone(row.get("latency_per_call_mean_s_diff", row.get("latency_per_call_mean_s_diff_mean")))
            self.assertEqual(row["gpu_uuid"], UUIDS[row["worker"]])
        summary = common.read_json(out / "overall" / "summary.json")
        self.assertEqual(summary["coverage"]["workers"], {w: list(t) for w, t in stages.WORKERS.items()})
        for w in stages.WORKER_ORDER:
            ref = summary["workers"][w]["report"]
            self.assertEqual(common.sha256_file(ref["path"]), ref["sha256"])
        with self.assertRaisesRegex(common.BlockedError, "new analysis directory"):
            hawk_report.analyze(self.config, out, n_boot=10)

        # a receipt relabelled to the other worker or task set no longer validates timing
        receipt = common.read_json(out / "worker1" / "same_environment_receipt.json")
        relabelled = dict(receipt, worker="worker0")
        self.assertTrue(evidence.same_environment_identity_errors(relabelled, ("transport",)))

    def test_single_worker_report_has_no_overall(self):
        self.run_worker(1)
        out = self.tmp / "analysis"
        reports, overall = hawk_report.analyze(self.config, out, worker="worker1", n_boot=10)
        self.assertIsNone(overall)
        self.assertEqual(reports["worker1"]["status"], "complete")
        self.assertEqual(reports["worker1"]["inputs"]["tasks"], ["transport"])
        self.assertFalse((out / "overall").exists())
        with self.assertRaises(common.BlockedError):
            hawk_report.analyze(self.config, self.campaign / "worker1" / "analysis", worker="worker1", n_boot=10)
        # a launch allocation whose partition disagrees with its own scontrol evidence is rejected
        root = self.campaign / "worker1"
        c = next(c for c in self.plan("worker1")["conditions"] if c["stage"] == "main")
        edit_json(evaluation.log_paths(c, root)[1], lambda d: d["allocation"].update(partition="gpu-other"))
        with self.assertRaisesRegex(common.BlockedError, "scheduler evidence"):
            hawk_report.analyze(self.config, self.tmp / "analysis2", worker="worker1", n_boot=10)


class TestCampaignCoverage(HawkCase):
    def write_worker0_plan(self, **profile_changes):
        plan, files = paired_plan.build_plan(self.base.check(), dict(self.profiles["worker0"], **profile_changes),
                                             paired_plan.PathMap(), stages.DESIGNS["worker0"])
        common.write_plan(self.campaign / "worker0", plan, files)

    def test_overall_requires_distinct_gpus_and_cpus(self):
        self.run_worker(1)
        self.write_worker0_plan()
        plans, totals = hawk_report.check_campaign(self.campaign)
        self.assertEqual((set(plans), totals), (set(stages.WORKER_ORDER), stages.TOTALS))
        for changes, pattern in (({"gpu_uuid": UUIDS["worker1"]}, "different GPUs"),
                                 ({"cpu_affinity": [3, 4, 5, 6]}, "share CPUs")):
            shutil.rmtree(self.campaign / "worker0")
            self.write_worker0_plan(**changes)
            with self.subTest(pattern), self.assertRaisesRegex(common.BlockedError, pattern):
                hawk_report.check_campaign(self.campaign)
        self.assertFalse((self.tmp / "analysis").exists())


if __name__ == "__main__":
    unittest.main()
