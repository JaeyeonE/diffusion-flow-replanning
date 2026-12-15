"""Errors, hashing and file helpers shared by the experiment plans and launchers.

Standard library only; no GPU, torch or simulator.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re


NVIDIA_GPU_UUID_RE = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


class BlockedError(RuntimeError):
    """A condition, input or gate that must be resolved by a person; never retried."""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        raise BlockedError(f"{path}: unreadable JSON ({exc})") from exc


def read_jsonl(path):
    records = []
    try:
        with open(path) as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    raise BlockedError(f"{path}:{n}: blank line")
                records.append(json.loads(line))
    except ValueError as exc:
        raise BlockedError(f"{path}: malformed JSONL ({exc})") from exc
    return records


def dump_json(path, value):
    """Indented JSON in a new file (parent directories created); an existing file is never replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


def positive_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def overlaps(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def meta_path(jsonl):
    return Path(str(jsonl) + ".meta.json")


def write_plan(exp_dir, plan, files):
    """plan.json and the derived banks into a new or empty experiment directory; nothing is overwritten."""
    if exp_dir.exists() and any(exp_dir.iterdir()):
        raise BlockedError(f"{exp_dir} exists and is not empty; refusing to overwrite a plan")
    exp_dir.mkdir(parents=True, exist_ok=True)
    for rel, data in files.items():
        path = exp_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "xb") as f:
            f.write(data)
    with open(exp_dir / "plan.json", "x") as f:
        json.dump(plan, f, indent=2)
        f.write("\n")
