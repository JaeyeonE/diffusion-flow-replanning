"""Slurm task environment, scontrol job record and the per-step allocation record.

Expiry comes from the scheduler's EndTime of the running job (actual start + time limit), read
with SLURM_TIME_FORMAT=%s so the value is epoch seconds and needs no local-time guess. The raw
scontrol line is kept as scheduler evidence. Nothing here submits, signals or modifies jobs.

Job name, partition, account and QOS are not configured: the job name must equal SLURM_JOB_NAME
of the task, and all four are recorded as observed facts of the scontrol record. Account and QOS
may be absent on sites without them (recorded as null). The recorded values must agree with the
stored scheduler evidence and with every later scontrol query of the same job.
"""
from datetime import datetime, timezone
import os
import re
import subprocess

from ..common import BlockedError, now, read_json
from ..paired.launch import check_allocation_doc
from .stages import EXCLUSIVE_BASIS, MAX_WALL_S, SLURM, WORKER_ORDER

SPECIAL_STEP_MIN = 0xFFFFFFF0   # batch, extern, interactive and pending step ids are not srun task steps
SCONTROL_ENV = {"SLURM_TIME_FORMAT": "%s"}
# allocation record key -> scontrol field; observed from the running job, never configured
OBSERVED = (("job_name", "JobName"), ("partition", "Partition"), ("account", "Account"), ("qos", "QOS"))
ABSENT = ("", "(null)")


def read_slurm_env(environ):
    """Identity of this srun task. Blocks outside a two-task step of the expected job."""
    def need(key, pattern):
        value = environ.get(key)
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            raise BlockedError(f"{key}={value!r}: run this worker only through the batch script's srun step")
        return value
    job_id = need("SLURM_JOB_ID", r"[0-9]+")
    step_id = need("SLURM_STEP_ID", r"[0-9]+")
    if int(step_id) >= SPECIAL_STEP_MIN:
        raise BlockedError(f"SLURM_STEP_ID={step_id} is not an srun task step")
    procid = int(need("SLURM_PROCID", r"[0-9]+"))
    if procid >= len(WORKER_ORDER):
        raise BlockedError(f"SLURM_PROCID={procid}: only {len(WORKER_ORDER)} workers exist")
    for key, value in (("SLURM_NTASKS", str(SLURM["ntasks"])), ("SLURM_CPUS_PER_TASK", str(SLURM["cpus_per_task"]))):
        if environ.get(key) != value:
            raise BlockedError(f"{key}={environ.get(key)!r}, expected {value!r}")
    job_name = need("SLURM_JOB_NAME", r"\S+")
    cvd = environ.get("CUDA_VISIBLE_DEVICES", "")
    if not cvd or "," in cvd or cvd.strip() != cvd:
        raise BlockedError(f"Slurm must expose exactly one GPU to this task (CUDA_VISIBLE_DEVICES={cvd!r})")
    node = need("SLURMD_NODENAME", r"[A-Za-z0-9._-]+")
    return {"job_id": job_id, "step_id": step_id, "job_name": job_name, "procid": procid, "worker": WORKER_ORDER[procid],
            "localid": environ.get("SLURM_LOCALID"), "node": node, "cuda_visible_devices": cvd,
            "step_gpus": environ.get("SLURM_STEP_GPUS"), "job_gpus": environ.get("SLURM_JOB_GPUS"),
            "gpu_device_ordinal": environ.get("GPU_DEVICE_ORDINAL")}


def query_job(job_id, run=subprocess.run):
    """Raw one-line scontrol record of this job (epoch-second times)."""
    r = run(["scontrol", "show", "job", "--oneliner", str(job_id)], env=dict(os.environ, **SCONTROL_ENV),
            capture_output=True, text=True, check=True, timeout=60)
    return r.stdout


def parse_scontrol(text):
    lines = [line for line in str(text).splitlines() if line.strip()]
    if len(lines) != 1:
        raise BlockedError(f"scontrol returned {len(lines)} job records, expected 1")
    fields = {}
    for token in lines[0].split():
        key, sep, value = token.partition("=")
        if sep and key and key not in fields:
            fields[key] = value
    return fields


def time_limit_seconds(value):
    """Slurm TimeLimit (MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS) in seconds."""
    m = re.fullmatch(r"(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?", value or "")
    if not m:
        raise BlockedError(f"unsupported TimeLimit {value!r}")
    days, a, b, c = m.groups()
    if days is not None:
        h, mi, s = int(a), int(b or 0), int(c or 0)
    elif c is not None:
        h, mi, s = int(a), int(b), int(c)
    elif b is not None:
        h, mi, s = 0, int(a), int(b)
    else:
        h, mi, s = 0, int(a), 0
    return int(days or 0) * 86400 + h * 3600 + mi * 60 + s


def utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="seconds")


def observed(fields):
    """{job_name, partition, account, qos} of an scontrol record; absent account/QOS are None."""
    return {key: None if fields.get(name) in (None, *ABSENT) else fields.get(name) for key, name in OBSERVED}


def recorded(doc):
    return {key: doc.get(key) for key, _ in OBSERVED}


def check_scheduler_evidence(doc):
    """Job name/partition/account/QOS of an allocation record must equal both its stored scontrol
    fields and its raw scontrol line (old archives are checked against their own recorded values)."""
    evidence = doc.get("scheduler_evidence")
    fields = evidence.get("fields") if isinstance(evidence, dict) else None
    raw = evidence.get("output") if isinstance(evidence, dict) else None
    if not isinstance(fields, dict) or not isinstance(raw, str):
        raise BlockedError("allocation record lacks scontrol fields and output")
    parsed = parse_scontrol(raw)
    if parsed.get("JobId") != doc.get("slurm_job_id") or any(parsed.get(k) != v for k, v in fields.items()):
        raise BlockedError("stored scontrol fields differ from the recorded scontrol output")
    if not doc.get("job_name") or not doc.get("partition") or observed(parsed) != recorded(doc):
        raise BlockedError(f"allocation job name/partition/account/QOS {recorded(doc)} differ from the "
                           f"scheduler evidence {observed(parsed)}")
    return doc


def scheduler_state(text, env, at=None):
    """Validated running-job facts from one scontrol record; expiry = EndTime of the running job."""
    at = datetime.now(timezone.utc) if at is None else at
    f = parse_scontrol(text)
    expect = {"JobId": env["job_id"], "JobName": env["job_name"], "JobState": "RUNNING",
              "NumNodes": str(SLURM["nodes"]), "NumTasks": str(SLURM["ntasks"]),
              "CPUs/Task": str(SLURM["cpus_per_task"]), "Requeue": "0", "Restarts": "0", "NodeList": env["node"]}
    bad = {k: f.get(k) for k, v in expect.items() if f.get(k) != v}
    if bad:
        raise BlockedError(f"scontrol job record differs from the expected running job: {bad}")
    facts = observed(f)
    if not facts["partition"]:
        raise BlockedError("scontrol job record names no partition")
    tres = (f.get("AllocTRES") or "").split(",")
    gpus = SLURM["ntasks"] * SLURM["gpus_per_task"]
    if f"gres/gpu={gpus}" not in tres or f"cpu={SLURM['ntasks'] * SLURM['cpus_per_task']}" not in tres:
        raise BlockedError(f"AllocTRES {f.get('AllocTRES')!r} lacks gres/gpu={gpus} and the requested CPUs")
    if not all(re.fullmatch(r"[0-9]+", f.get(k) or "") for k in ("StartTime", "EndTime")):
        raise BlockedError("scontrol StartTime/EndTime are not epoch seconds (SLURM_TIME_FORMAT=%s not honored)")
    start, end, limit = int(f["StartTime"]), int(f["EndTime"]), time_limit_seconds(f.get("TimeLimit"))
    if limit > MAX_WALL_S or end - start != limit:
        raise BlockedError(f"EndTime - StartTime = {end - start}s must equal TimeLimit {limit}s <= {MAX_WALL_S}s")
    if not start <= at.timestamp() < end:
        raise BlockedError(f"job is not inside its allocation window ({utc(start)} .. {utc(end)})")
    return {"start": utc(start), "expires_at": utc(end), "time_limit_s": limit, "observed": facts,
            "fields": {k: f.get(k) for k in (*expect, "Partition", "Account", "QOS", "AllocTRES", "OverSubscribe",
                                             "StartTime", "EndTime", "TimeLimit", "SubmitTime")},
            "raw": "\n".join(line for line in str(text).splitlines() if line.strip())}


def allocation_doc(design, env, profile, job):
    """Allocation record of this worker step, built only from the actual task environment,
    the probed profile and the scontrol record."""
    return {"experiment_id": design.experiment_id, "worker": design.worker, "scheduler": "slurm",
            "exclusive": True, "exclusive_basis": EXCLUSIVE_BASIS,
            **job["observed"], "slurm_job_id": env["job_id"], "slurm_step_id": env["step_id"],
            "slurm_procid": env["procid"], "slurm_localid": env["localid"], "slurm_node": env["node"],
            "slurm_cuda_visible_devices": env["cuda_visible_devices"], "slurm_step_gpus": env["step_gpus"],
            "slurm_job_gpus": env["job_gpus"], "gpu_device_ordinal": env["gpu_device_ordinal"],
            "gpu_uuid": profile["gpu_uuid"], "host": profile["host"], "cpu_affinity": profile["cpu_affinity"],
            "scheduler_start": job["start"], "time_limit_s": job["time_limit_s"], "expires_at": job["expires_at"],
            "expires_source": "scontrol EndTime",
            "scheduler_evidence": {"command": ["scontrol", "show", "job", "--oneliner", env["job_id"]],
                                   "env": SCONTROL_ENV, "fields": job["fields"], "output": job["raw"],
                                   "captured_at": now()}}


def live_allocation(path, profile, design, env, scontrol):
    """Re-read the record and re-query the scheduler; EndTime must be unchanged and still ahead, and
    the job name/partition/account/QOS must equal the recorded and stored evidence values."""
    at = datetime.now(timezone.utc)
    doc = check_scheduler_evidence(check_allocation_doc(read_json(path), profile, at, design))
    if (doc.get("slurm_job_id"), doc.get("slurm_step_id")) != (env["job_id"], env["step_id"]):
        raise BlockedError("allocation record belongs to a different Slurm job step")
    job = scheduler_state(scontrol(env["job_id"]), env, at)
    if job["observed"] != recorded(doc):
        raise BlockedError(f"Slurm job name/partition/account/QOS changed from {recorded(doc)} to {job['observed']}")
    if job["expires_at"] != doc["expires_at"]:
        raise BlockedError(f"Slurm EndTime changed from {doc['expires_at']} to {job['expires_at']}")
    return doc
