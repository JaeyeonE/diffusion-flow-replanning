"""Gates, condition audit and stage execution of a paired H8/H2 plan.

Every stage re-checks input hashes, the GPU allocation, the actual GPU/runtime/CPU profile and
the receipts of all prior stages (re-audited from the outputs) before launching. Completed
conditions are verified and skipped; partial or failed conditions block; nothing is overwritten
and nothing is retried.

The allocation source is a callable ``get_allocation(profile) -> record`` supplied by the
platform (H200: a confirmed JSON file; Hawk: the Slurm record re-checked against scontrol).
Every record is checked by ``check_allocation_doc`` against the design.
"""
from datetime import datetime
import math
import os
from pathlib import Path
import socket
import subprocess

from ..common import BlockedError, dump_json, meta_path, now, overlaps, read_json, sha256_file
from ..design import FIXED_ENV
from ..evaluation import (LOCK_NAME, RUN_KEYS, acquire_lock, build_command, condition_paths, log_paths, resolve,
                          verify_output)
from .plan import load_plan
from .spec import STAGES, VERSIONS, output_prefix


def check_inputs(plan, root):
    for protected in plan["protected"]:
        if overlaps(root, protected):
            raise BlockedError(f"output overlaps input: {protected}")
    for name in (LOCK_NAME, *(f"{s}_receipt.json" for s in STAGES)):
        if not (root / name).resolve().is_relative_to(root):
            raise BlockedError(f"experiment file escapes root: {name}")
    files = [(str(Path(plan["source_root"]) / rel), sha) for rel, sha in plan["code_sha256"].items()]
    files += [(x["path"], x["sha256"]) for x in plan["inputs"].values()]
    for c in plan["conditions"]:
        for p in condition_paths(c, root):
            if not p.resolve().is_relative_to(root / c["stage"]):
                raise BlockedError(f"output escapes stage: {p}")
        files += [(c["checkpoint"], c["checkpoint_sha256"]),
                  (str(resolve(root, c["bank"])), c["bank_sha256"])]
        files += [(c["baseline"][k], c["baseline"][k + "_sha256"]) for k in ("meta", "jsonl")]
        base = read_json(c["baseline"]["meta"])["run_config"]
        keys = [k for k in RUN_KEYS if k not in ("checkpoint", "bank_sha256", "action_horizon")]
        if any(c[k] != base[k] for k in keys):
            raise BlockedError(f"{c['name']}: source config differs")
        if c["stage"] != "validation" and c["bank_sha256"] != base["bank_sha256"]:
            raise BlockedError("test bank differs from original")
        bank = read_json(resolve(root, c["bank"]))
        if [e["id"] for e in bank["entries"]] != c["bank_ids"]:
            raise BlockedError("bank IDs differ from plan")
    for path, sha in set(files):
        if not Path(path).is_file() or sha256_file(path) != sha:
            raise BlockedError(f"input missing or hash changed: {path}")


def verify(c, root, profile, design):
    out = resolve(root, c["out"])
    meta, records = verify_output(out, {k: c[k] for k in RUN_KEYS}, c["bank_ids"])
    if Path(meta["run_config"]["bank"]).resolve() != resolve(root, c["bank"]).resolve():
        raise BlockedError("output bank path differs from plan")
    base = read_json(c["baseline"]["meta"])
    am, bm = meta.get("adapter_metadata", {}), base.get("adapter_metadata", {})
    allowed = {"checkpoint", "action_horizon", "prediction_slice"}
    if {k: v for k, v in am.items() if k not in allowed} != {k: v for k, v in bm.items() if k not in allowed}:
        raise BlockedError(f"{c['name']}: adapter changed beyond path/H")
    h = c["action_horizon"]
    if am.get("action_horizon") != h or am.get("prediction_slice") != [1, 1 + h]:
        raise BlockedError("wrong action slice")
    if meta["env_metadata"] != base["env_metadata"]:
        raise BlockedError("simulator configuration changed")
    if any(meta["runtime"].get(k) != profile["runtime"][k] for k in VERSIONS):
        raise BlockedError(f"output runtime differs from {design.gpu_family} profile")
    if meta["runtime"].get("implementation_sha256") != base["runtime"].get("implementation_sha256"):
        raise BlockedError("evaluation implementation changed")
    for rec in records:
        if rec["n_calls"] != math.ceil(rec["control_steps"] / h):
            raise BlockedError("policy call count differs from H")
        if c["stage"] == "validation":
            import numpy as np
            art = Path(rec.get("artifact") or "")
            if art.resolve().parent != resolve(root, c["artifact_dir"]).resolve() or not art.is_file():
                raise BlockedError("validation artifact missing")
            with np.load(art) as z:
                idx = np.arange(rec["control_steps"])
                if not (np.array_equal(z["call_index"], idx // h) and np.array_equal(z["chunk_index"], idx % h)
                        and len(z["actions"]) == len(idx) and len(z["states"]) == len(idx) + 1):
                    raise BlockedError("validation action cadence differs from H")
    return {**{k: c[k] for k in ("task", "method", "train_seed", "steps", "action_horizon", "episodes",
                               "bank_sha256", "checkpoint_sha256")},
            "jsonl_sha256": sha256_file(out), "meta_sha256": sha256_file(meta_path(out))}


def state(c, root, profile, plan_sha, design):
    """None if nothing exists yet, else the verified check of a completed condition (or BlockedError)."""
    paths = condition_paths(c, root)
    if not any(p.exists() for p in paths):
        return None
    if not all(p.exists() for p in paths):
        raise BlockedError(f"{c['name']}: partial run; inspect its log")
    receipt = read_json(paths[-1])
    if receipt.get("returncode") != 0 or receipt.get("profile") != profile or receipt.get("plan_sha256") != plan_sha:
        raise BlockedError(f"{c['name']}: failed run or different profile/plan")
    if receipt.get("command") != build_command(c, root, profile["python"]):
        raise BlockedError(f"{c['name']}: recorded command differs from plan")
    try:
        started = datetime.fromisoformat(receipt["started_at"].replace("Z", "+00:00"))
        if started.utcoffset().total_seconds() != 0:
            raise ValueError("start time must be UTC")
        check_allocation_doc(receipt["allocation"], profile, started, design)
    except (KeyError, TypeError, ValueError, AttributeError):
        raise BlockedError(f"{c['name']}: launch allocation or start time missing") from None
    return verify(c, root, profile, design)


def audit(plan, root, sha, stage, design):
    checks = []
    for c in plan["conditions"]:
        if c["stage"] == stage:
            check = state(c, root, plan["profile"], sha, design)
            if check is None:
                raise BlockedError(f"{stage} incomplete: {c['name']}")
            checks.append(check)
    return checks


def check_stray_files(conds, root, stage):
    expected = {p.resolve() for c in conds for p in condition_paths(c, root)}
    prefix = root / output_prefix(stage)
    for directory in (prefix / "outputs", root / stage / "logs", root / stage / "artifacts"):
        if directory.exists():
            for path in directory.iterdir():
                if path.resolve() not in expected:
                    raise BlockedError(f"unexpected stage file: {path}")


def stage_receipt(design, stage, sha, profile, checks):
    return {**design.identity(), "stage": stage, "pass": True, "error": None, "created_at": now(),
            "plan_sha256": sha, "profile": profile, "checks": checks}


def check_receipt(receipt, stage, sha, profile, checks, design):
    expected = {**design.identity(), "stage": stage, "pass": True, "error": None,
                "plan_sha256": sha, "profile": profile, "checks": checks}
    if any(receipt.get(k) != v for k, v in expected.items()) or not receipt.get("created_at"):
        raise BlockedError(f"{stage} receipt failed or differs from current audit")


def _same(a, b):
    return a == b and type(a) is type(b)


def check_allocation_doc(d, profile, at, design):
    try:
        expires = datetime.fromisoformat(d["expires_at"].replace("Z", "+00:00"))
        valid_time = expires.utcoffset().total_seconds() == 0 and expires > at
    except (KeyError, ValueError, AttributeError, TypeError):
        valid_time = False
    if (d.get("experiment_id") != design.experiment_id
            or not all(_same(d.get(k), v) for k, v in design.allocation_exact)
            or not all(d.get(k) for k in design.allocation_nonempty)
            or d.get("gpu_uuid") != profile["gpu_uuid"] or d.get("host") != profile["host"] or not valid_time):
        raise BlockedError("GPU allocation must match this profile and have a future UTC expiry")
    return d


def execute(path, stage, get_allocation, design, runner=subprocess.run, probe=None, environ=None):
    """Run the missing conditions of one stage, then write (or re-check) its receipt.

    get_allocation(profile) returns the checked allocation record (raises BlockedError otherwise).
    probe(python, source_root) returns the actual profile. environ (default os.environ) is the
    environment the evaluation children inherit, with FIXED_ENV on top.
    """
    if probe is None:
        raise BlockedError("a GPU/runtime profile probe is required")
    environ = os.environ if environ is None else environ
    plan, root, sha = load_plan(path, design)
    check_inputs(plan, root)
    profile = plan["profile"]
    get_allocation(profile)
    if probe(profile["python"], plan["source_root"]) != profile:
        raise BlockedError("actual GPU/runtime/CPU affinity changed from profile")
    lock = acquire_lock(root, stage, socket.gethostname())
    try:
        for prior in STAGES[:STAGES.index(stage)]:
            checks = audit(plan, root, sha, prior, design)
            receipt = read_json(root / f"{prior}_receipt.json")
            check_receipt(receipt, prior, sha, profile, checks, design)
        conds = [c for c in plan["conditions"] if c["stage"] == stage]
        check_stray_files(conds, root, stage)
        states = [state(c, root, profile, sha, design) for c in conds]
        for c, completed in zip(conds, states):
            if completed is not None:
                continue
            allocation_doc = get_allocation(profile)
            if probe(profile["python"], plan["source_root"]) != profile:
                raise BlockedError("runtime changed between conditions")
            for rel, digest in plan["code_sha256"].items():
                if sha256_file(Path(plan["source_root"]) / rel) != digest:
                    raise BlockedError(f"source changed between conditions: {rel}")
            allocation_doc = get_allocation(profile)
            out = resolve(root, c["out"])
            out.parent.mkdir(parents=True, exist_ok=True)
            log, exit_path = log_paths(c, root)
            log.parent.mkdir(parents=True, exist_ok=True)
            cmd = build_command(c, root, profile["python"])
            record = {"command": cmd, "plan_sha256": sha, "profile": profile,
                      "allocation": allocation_doc, "started_at": now(), "returncode": None}
            print(f"{stage}: {c['name']}", flush=True)
            try:
                with log.open("x") as f:
                    r = runner(cmd, cwd=plan["source_root"], env=dict(environ, **FIXED_ENV),
                               stdout=f, stderr=subprocess.STDOUT)
                record["returncode"] = r.returncode
            finally:
                record["finished_at"] = now()
                dump_json(exit_path, record)
            if record["returncode"] != 0:
                raise BlockedError(f"{c['name']} failed; see {log}")
            verify(c, root, profile, design)
        receipt = stage_receipt(design, stage, sha, profile, audit(plan, root, sha, stage, design))
        target = root / f"{stage}_receipt.json"
        if not target.exists():
            dump_json(target, receipt)
        else:
            check_receipt(read_json(target), stage, sha, profile, receipt["checks"], design)
    finally:
        lock.unlink()


def stage_status(plan, root, sha, stage, design):
    """(complete, total) of a stage; every existing condition is fully verified. No GPU, no writes."""
    conds = [c for c in plan["conditions"] if c["stage"] == stage]
    return sum(state(c, root, plan["profile"], sha, design) is not None for c in conds), len(conds)
