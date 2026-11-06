"""Prepare and run paired H8/H2 evaluations on one allocated H200.

The original evaluator is used from a hash-checked source snapshot. This launcher
records the new machine independently of the historical AGA measurements.
"""
import sys
sys.dont_write_bytecode = True

import argparse
import copy
from datetime import datetime, timezone
import itertools
import json
import math
import os
from pathlib import Path
import socket
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import prepare_replanning as prep
from scripts import run_replanning as old

ID = "1106_replanning-h200"
STAGES = ("validation", "reference", "main")
VERSIONS = old.RUNTIME_KEYS + ("h5py",)
PROFILE_PROBE = old.PROBE.replace(repr(old.RUNTIME_KEYS[2:]), repr(VERSIONS[2:])) + '''
import torch
v.update(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
         visible_devices=torch.cuda.device_count())
v['device_name'] = torch.cuda.get_device_name(0) if torch.cuda.device_count() == 1 else None
print(json.dumps(v))
'''


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


class PathMap:
    """Explicit directory-prefix relocation; original sidecars remain unchanged."""
    def __init__(self, specs=()):
        self.pairs = []
        for spec in specs:
            a, sep, b = spec.partition("=")
            if not sep or not Path(a).is_absolute() or not Path(b).is_absolute():
                raise prep.BlockedError("--map requires absolute OLD=NEW prefixes")
            self.pairs.append((Path(a), Path(b)))
        if len({a for a, _ in self.pairs}) != len(self.pairs):
            raise prep.BlockedError("duplicate source prefix in --map")
        self.pairs.sort(key=lambda pair: len(pair[0].parts), reverse=True)

    def __call__(self, value):
        path = Path(value)
        for src, dst in self.pairs:
            if path.is_relative_to(src):
                return str(dst / path.relative_to(src))
        return str(path)


def capture_profile(python, source):
    """Probe the interpreter and actual UUID selected for this pod, not its image tag."""
    env = dict(os.environ, **prep.FIXED_ENV)
    uuid = env.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid:
        raise prep.BlockedError("set CUDA_VISIBLE_DEVICES to the allocated H200 UUID")
    r = subprocess.run(["nvidia-smi", "-i", uuid,
                        "--query-gpu=uuid,name,driver_version", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True, timeout=30)
    rows = [line.split(", ") for line in r.stdout.strip().splitlines()]
    if len(rows) != 1 or len(rows[0]) != 3 or rows[0][0] != uuid or "H200" not in rows[0][1]:
        raise prep.BlockedError("expected exactly the allocated H200 GPU")
    r = subprocess.run([python, "-B", "-c", PROFILE_PROBE], cwd=source, env=env,
                       capture_output=True, text=True, check=True, timeout=300)
    got = json.loads(r.stdout.strip().splitlines()[-1])
    if got.get("visible_devices") != 1 or "H200" not in (got.get("device_name") or ""):
        raise prep.BlockedError("PyTorch must see exactly one H200")
    if Path(got.get("policy_study") or "").resolve().parent != Path(source).resolve() / "policy_study":
        raise prep.BlockedError("interpreter imports policy_study outside the source snapshot")
    if any(not got.get(k) for k in VERSIONS) or not got.get("cpu_affinity"):
        raise prep.BlockedError("runtime versions or CPU affinity missing")
    return {"gpu_uuid": uuid, "gpu_name": rows[0][1], "driver": rows[0][2],
            "host": socket.gethostname(), "python": str(Path(python).absolute()),
            "runtime": {k: got[k] for k in VERSIONS}, "cuda": got["cuda"], "cudnn": got["cudnn"],
            "cpu_affinity": got["cpu_affinity"], "env": prep.FIXED_ENV}


def matrix(stage):
    hs, seeds, n = ((2, 8), (0,), 3) if stage == "validation" else (
        ((8,) if stage == "reference" else (2,)), prep.TRAIN_SEEDS, 50)
    return [(t, m, s, k, h, n) for t, m, s, k, h in
            itertools.product(prep.TASKS, prep.METHODS, seeds, prep.KS, hs)]


def build_plan(baseline, profile, mapper):
    original, files = prep.build_plan(baseline, {"host": "historical", "gpu_uuid": baseline["gpu_uuid"],
                                               "gpu_name": "historical"})
    lookup = {(c["stage"], c["task"], c["method"], c["train_seed"], c["steps"]): c
              for c in original["conditions"]}
    files = {p: data for p, data in files.items() if p.startswith("validation/")}
    for p, data in files.items():
        bank = json.loads(data)
        bank["derived_from"]["experiment_id"] = ID
        files[p] = (json.dumps(bank) + "\n").encode()
    conditions = []
    for stage in STAGES:
        for task, method, seed, k, h, n in matrix(stage):
            src_stage = "validation" if stage == "validation" else "main"
            c = copy.deepcopy(lookup[(src_stage, task, method, seed, k)])
            name = prep.condition_name(task, method, seed, k, h)
            prefix = "reference/main" if stage == "reference" else stage
            c.update(stage=stage, name=name, action_horizon=h, episodes=n,
                     checkpoint=mapper(c["checkpoint"]), out=f"{prefix}/outputs/{name}.jsonl",
                     artifact_dir=f"validation/artifacts/{name}" if stage == "validation" else None)
            if stage == "validation":
                c["bank_sha256"] = prep.sha256_bytes(files[c["bank"]])
            conditions.append(c)
    # Keep original model/simulator packages. Platform, Python, torch/CUDA may change,
    # and are frozen by the new profile for both H values.
    for _, _, meta in baseline["chosen"].values():
        for key in ("numpy", "robomimic", "robosuite", "mujoco", "diffusers", "h5py"):
            if profile["runtime"].get(key) != meta["runtime"].get(key):
                raise prep.BlockedError(f"target {key} differs from the original evaluator runtime")
    plan = {k: original[k] for k in ("source_root", "protected", "inputs", "code_sha256", "tasks", "fixed")}
    plan.update(experiment_id=ID, created_at=old.now(), profile=profile, conditions=conditions,
                path_maps=[[str(a), str(b)] for a, b in mapper.pairs],
                design={s: {"conditions": len(matrix(s)), "episodes": sum(c[-1] for c in matrix(s))}
                        for s in STAGES})
    check_matrix(plan)
    return plan, files


def check_matrix(plan):
    if plan.get("experiment_id") != ID or plan.get("fixed") != {
            "env": prep.FIXED_ENV, "warmup_calls": prep.WARMUP_CALLS, "video": False}:
        raise prep.BlockedError("experiment identity or fixed settings changed")
    for stage in STAGES:
        conds = [c for c in plan["conditions"] if c["stage"] == stage]
        if [(c["task"], c["method"], c["train_seed"], c["steps"], c["action_horizon"], c["episodes"])
                for c in conds] != matrix(stage):
            raise prep.BlockedError(f"{stage} matrix changed")
        for c in conds:
            name = prep.condition_name(c["task"], c["method"], c["train_seed"], c["steps"], c["action_horizon"])
            prefix = "reference/main" if stage == "reference" else stage
            if (c["name"] != name or c["out"] != f"{prefix}/outputs/{name}.jsonl"
                    or c["artifact_dir"] != (f"validation/artifacts/{name}" if stage == "validation" else None)
                    or c["sampler"] != prep.METHODS[c["method"]] or c["warmup_calls"] != 10
                    or len(c["bank_ids"]) != c["episodes"] or len(set(c["bank_ids"])) != c["episodes"]):
                raise prep.BlockedError(f"invalid condition layout: {name}")
    if len(plan["conditions"]) != sum(len(matrix(s)) for s in STAGES):
        raise prep.BlockedError("unexpected stages")


def load(path):
    path = Path(path).resolve()
    plan = prep.read_json(path)
    check_matrix(plan)
    if path.parent.name != ID:
        raise prep.BlockedError(f"experiment directory must be named {ID}")
    return plan, path.parent, prep.sha256_file(path)


def check_inputs(plan, root):
    for protected in plan["protected"]:
        if prep.overlaps(root, protected):
            raise prep.BlockedError(f"output overlaps input: {protected}")
    for name in (".gpu_run.lock", *(f"{s}_receipt.json" for s in STAGES)):
        if not (root / name).resolve().is_relative_to(root):
            raise prep.BlockedError(f"experiment file escapes root: {name}")
    files = [(str(Path(plan["source_root"]) / rel), sha) for rel, sha in plan["code_sha256"].items()]
    files += [(x["path"], x["sha256"]) for x in plan["inputs"].values()]
    for c in plan["conditions"]:
        for p in old.condition_paths(c, root):
            if not p.resolve().is_relative_to(root / c["stage"]):
                raise prep.BlockedError(f"output escapes stage: {p}")
        files += [(c["checkpoint"], c["checkpoint_sha256"]),
                  (str(old.resolve(root, c["bank"])), c["bank_sha256"])]
        files += [(c["baseline"][k], c["baseline"][k + "_sha256"]) for k in ("meta", "jsonl")]
        base = prep.read_json(c["baseline"]["meta"])["run_config"]
        keys = [k for k in old.RUN_KEYS if k not in ("checkpoint", "bank_sha256", "action_horizon")]
        if any(c[k] != base[k] for k in keys):
            raise prep.BlockedError(f"{c['name']}: source config differs")
        if c["stage"] != "validation" and c["bank_sha256"] != base["bank_sha256"]:
            raise prep.BlockedError("test bank differs from original")
        bank = prep.read_json(old.resolve(root, c["bank"]))
        if [e["id"] for e in bank["entries"]] != c["bank_ids"]:
            raise prep.BlockedError("bank IDs differ from plan")
    for path, sha in set(files):
        if not Path(path).is_file() or prep.sha256_file(path) != sha:
            raise prep.BlockedError(f"input missing or hash changed: {path}")


def verify(c, root, profile):
    out = old.resolve(root, c["out"])
    meta, records = prep.verify_output(out, {k: c[k] for k in old.RUN_KEYS}, c["bank_ids"])
    if Path(meta["run_config"]["bank"]).resolve() != old.resolve(root, c["bank"]).resolve():
        raise prep.BlockedError("output bank path differs from plan")
    base = prep.read_json(c["baseline"]["meta"])
    am, bm = meta.get("adapter_metadata", {}), base.get("adapter_metadata", {})
    allowed = {"checkpoint", "action_horizon", "prediction_slice"}
    if {k: v for k, v in am.items() if k not in allowed} != {k: v for k, v in bm.items() if k not in allowed}:
        raise prep.BlockedError(f"{c['name']}: adapter changed beyond path/H")
    h = c["action_horizon"]
    if am.get("action_horizon") != h or am.get("prediction_slice") != [1, 1 + h]:
        raise prep.BlockedError("wrong action slice")
    if meta["env_metadata"] != base["env_metadata"]:
        raise prep.BlockedError("simulator configuration changed")
    if any(meta["runtime"].get(k) != profile["runtime"][k] for k in VERSIONS):
        raise prep.BlockedError("output runtime differs from H200 profile")
    if meta["runtime"].get("implementation_sha256") != base["runtime"].get("implementation_sha256"):
        raise prep.BlockedError("evaluation implementation changed")
    for rec in records:
        if rec["n_calls"] != math.ceil(rec["control_steps"] / h):
            raise prep.BlockedError("policy call count differs from H")
        if c["stage"] == "validation":
            import numpy as np
            art = Path(rec.get("artifact") or "")
            if art.resolve().parent != old.resolve(root, c["artifact_dir"]).resolve() or not art.is_file():
                raise prep.BlockedError("validation artifact missing")
            with np.load(art) as z:
                idx = np.arange(rec["control_steps"])
                if not (np.array_equal(z["call_index"], idx // h) and np.array_equal(z["chunk_index"], idx % h)
                        and len(z["actions"]) == len(idx) and len(z["states"]) == len(idx) + 1):
                    raise prep.BlockedError("validation action cadence differs from H")
    return {**{k: c[k] for k in ("task", "method", "train_seed", "steps", "action_horizon", "episodes",
                               "bank_sha256", "checkpoint_sha256")},
            "jsonl_sha256": prep.sha256_file(out), "meta_sha256": prep.sha256_file(prep.meta_path(out))}


def state(c, root, profile, plan_sha):
    paths = old.condition_paths(c, root)
    if not any(p.exists() for p in paths):
        return None
    if not all(p.exists() for p in paths):
        raise prep.BlockedError(f"{c['name']}: partial run; inspect its log")
    receipt = prep.read_json(paths[-1])
    if receipt.get("returncode") != 0 or receipt.get("profile") != profile or receipt.get("plan_sha256") != plan_sha:
        raise prep.BlockedError(f"{c['name']}: failed run or different profile/plan")
    if receipt.get("command") != old.build_command(c, root, profile["python"]):
        raise prep.BlockedError(f"{c['name']}: recorded command differs from plan")
    try:
        started = datetime.fromisoformat(receipt["started_at"].replace("Z", "+00:00"))
        if started.utcoffset().total_seconds() != 0:
            raise ValueError("start time must be UTC")
        check_allocation_doc(receipt["allocation"], profile, started)
    except (KeyError, TypeError, ValueError, AttributeError):
        raise prep.BlockedError(f"{c['name']}: launch allocation or start time missing") from None
    return verify(c, root, profile)


def audit(plan, root, sha, stage):
    checks = []
    for c in plan["conditions"]:
        if c["stage"] == stage:
            check = state(c, root, plan["profile"], sha)
            if check is None:
                raise prep.BlockedError(f"{stage} incomplete: {c['name']}")
            checks.append(check)
    return checks


def check_stray_files(conds, root, stage):
    expected = {p.resolve() for c in conds for p in old.condition_paths(c, root)}
    prefix = root / ("reference/main" if stage == "reference" else stage)
    for directory in (prefix / "outputs", root / stage / "logs", root / stage / "artifacts"):
        if directory.exists():
            for path in directory.iterdir():
                if path.resolve() not in expected:
                    raise prep.BlockedError(f"unexpected stage file: {path}")


def check_receipt(receipt, stage, sha, profile, checks):
    expected = {"experiment_id": ID, "stage": stage, "pass": True, "error": None,
                "plan_sha256": sha, "profile": profile, "checks": checks}
    if any(receipt.get(k) != v for k, v in expected.items()) or not receipt.get("created_at"):
        raise prep.BlockedError(f"{stage} receipt failed or differs from current audit")


def check_allocation_doc(d, profile, at):
    try:
        expires = datetime.fromisoformat(d["expires_at"].replace("Z", "+00:00"))
        valid_time = expires.utcoffset().total_seconds() == 0 and expires > at
    except (KeyError, ValueError, AttributeError):
        valid_time = False
    if (d.get("experiment_id") != ID or d.get("exclusive") is not True or not d.get("confirmed_by")
            or d.get("gpu_uuid") != profile["gpu_uuid"] or d.get("host") != profile["host"] or not valid_time):
        raise prep.BlockedError("GPU allocation must match this profile and have a future UTC expiry")
    return d


def allocation(path, profile):
    return check_allocation_doc(prep.read_json(path), profile, datetime.now(timezone.utc))


def execute(path, stage, allocation_path, runner=subprocess.run, probe=capture_profile):
    plan, root, sha = load(path)
    check_inputs(plan, root)
    profile = plan["profile"]
    allocation(allocation_path, profile)
    if probe(profile["python"], plan["source_root"]) != profile:
        raise prep.BlockedError("actual GPU/runtime/CPU affinity changed from profile")
    lock = old.acquire_lock(root, stage, socket.gethostname())
    try:
        for prior in STAGES[:STAGES.index(stage)]:
            checks = audit(plan, root, sha, prior)
            receipt = prep.read_json(root / f"{prior}_receipt.json")
            check_receipt(receipt, prior, sha, profile, checks)
        conds = [c for c in plan["conditions"] if c["stage"] == stage]
        check_stray_files(conds, root, stage)
        states = [state(c, root, profile, sha) for c in conds]
        for c, completed in zip(conds, states):
            if completed is not None:
                continue
            allocation_doc = allocation(allocation_path, profile)
            if probe(profile["python"], plan["source_root"]) != profile:
                raise prep.BlockedError("runtime changed between conditions")
            for rel, digest in plan["code_sha256"].items():
                if prep.sha256_file(Path(plan["source_root"]) / rel) != digest:
                    raise prep.BlockedError(f"source changed between conditions: {rel}")
            allocation_doc = allocation(allocation_path, profile)
            out = old.resolve(root, c["out"])
            out.parent.mkdir(parents=True, exist_ok=True)
            log, exit_path = old.log_paths(c, root)
            log.parent.mkdir(parents=True, exist_ok=True)
            cmd = old.build_command(c, root, profile["python"])
            record = {"command": cmd, "plan_sha256": sha, "profile": profile,
                      "allocation": allocation_doc, "started_at": old.now(), "returncode": None}
            print(f"{stage}: {c['name']}", flush=True)
            try:
                with log.open("x") as f:
                    r = runner(cmd, cwd=plan["source_root"], env=dict(os.environ, **prep.FIXED_ENV),
                               stdout=f, stderr=subprocess.STDOUT)
                record["returncode"] = r.returncode
            finally:
                record["finished_at"] = old.now()
                dump(exit_path, record)
            if record["returncode"] != 0:
                raise prep.BlockedError(f"{c['name']} failed; see {log}")
            verify(c, root, profile)
        receipt = {"experiment_id": ID, "stage": stage, "pass": True, "error": None,
                   "created_at": old.now(), "plan_sha256": sha, "profile": profile,
                   "checks": audit(plan, root, sha, stage)}
        target = root / f"{stage}_receipt.json"
        if not target.exists():
            dump(target, receipt)
        else:
            check_receipt(prep.read_json(target), stage, sha, profile, receipt["checks"])
    finally:
        lock.unlink()


def analyze_plan(path, output, n_boot=10000):
    """Re-audit launch records and write evidence before offline statistical analysis."""
    from policy_study import replanning_metrics as metrics
    plan, root, sha = load(path)
    check_inputs(plan, root)
    if (root / old.LOCK_NAME).exists():
        raise prep.BlockedError("evaluation is still locked")
    checks = []
    evidence_files = {"baseline": [], "new": []}
    for stage in STAGES:
        stage_checks = audit(plan, root, sha, stage)
        check_receipt(prep.read_json(root / f"{stage}_receipt.json"), stage, sha, plan["profile"], stage_checks)
        if stage != "validation":
            checks += stage_checks
    output = Path(output).resolve()
    if any(prep.overlaps(output, p) for p in plan["protected"]) or output == root:
        raise prep.BlockedError("analysis directory overlaps protected inputs or experiment root")
    if output.exists():
        raise prep.BlockedError("use a new analysis directory")
    for c in plan["conditions"]:
        if c["stage"] in ("reference", "main"):
            exit_path = old.log_paths(c, root)[1]
            label = "baseline" if c["stage"] == "reference" else "new"
            evidence_files[label].append({"path": str(exit_path), "sha256": prep.sha256_file(exit_path)})
    receipt = output / "same_environment_receipt.json"
    dump(receipt, {"experiment_id": ID, "stage": "same_environment", "pass": True, "error": None,
                   "created_at": old.now(), "plan_sha256": sha, "profile": plan["profile"], "checks": checks})
    evidence = {"schema_version": 1, "calibration": {"receipt": {
        "path": str(receipt), "sha256": prep.sha256_file(receipt)}}}
    for label in ("baseline", "new"):
        evidence[label] = {k: plan["profile"][k] for k in ("gpu_uuid", "runtime", "cpu_affinity")}
        evidence[label].update(dtype="float32", cpu_threads=4, exclusive=True, evidence=evidence_files[label])
    evidence_path = output / "timing-evidence.json"
    dump(evidence_path, evidence)
    report = metrics.analyze(root, root / "reference", timing_evidence=evidence_path,
                             baseline_role="current_environment", n_boot=n_boot)
    metrics.write_outputs(report, output / "report")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--python", required=True)
    p.add_argument("--source-root", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("prepare")
    for key in ("baseline-dir", "checkpoint-inventory", "source-manifest", "validation-bank-dir",
                "source-root", "profile", "experiment-dir"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--map", action="append", default=[])
    p.add_argument("--write-plan", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("--plan", required=True)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--gpu-allocation")
    p = sub.add_parser("analyze")
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            dump(args.out, capture_profile(args.python, args.source_root))
        elif args.command == "prepare":
            mapper = PathMap(args.map)
            baseline = prep.check_baseline([args.baseline_dir], args.checkpoint_inventory, args.source_manifest,
                                          args.validation_bank_dir, args.source_root, mapper)
            plan, files = build_plan(baseline, prep.read_json(args.profile), mapper)
            root = Path(args.experiment_dir).resolve()
            if root.name != ID or any(prep.overlaps(root, p) for p in plan["protected"]):
                raise prep.BlockedError(f"use a separate directory named {ID}")
            print(json.dumps(plan["design"], indent=2))
            if args.write_plan:
                prep.write_plan(root, plan, files)
        elif args.command == "analyze":
            report = analyze_plan(args.plan, args.out)
            print(json.dumps({k: report[k] for k in ("status", "official_success_rate_comparison",
                                                     "official_latency_comparison")}))
            return 0 if report["official_latency_comparison"] else 2
        else:
            plan, root, sha = load(args.plan)
            check_inputs(plan, root)
            conds = [c for c in plan["conditions"] if c["stage"] == args.stage]
            complete = sum(state(c, root, plan["profile"], sha) is not None for c in conds)
            print(f"{args.stage}: {complete}/{len(conds)} complete")
            if args.execute:
                if not args.gpu_allocation:
                    raise prep.BlockedError("--gpu-allocation required")
                execute(args.plan, args.stage, args.gpu_allocation)
        return 0
    except (prep.BlockedError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
