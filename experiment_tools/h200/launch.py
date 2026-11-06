"""Gates, condition audit and stage execution of 1106_replanning-h200.

The engine is ``experiment_tools.paired.launch``; this module binds the H200 design and its
confirmed allocation file ({experiment_id, host, gpu_uuid, exclusive, confirmed_by, expires_at}).
"""
from datetime import datetime, timezone
import subprocess

from ..common import read_json
from ..paired import launch as engine
from .profile import capture_profile
from .stages import DESIGN

check_inputs = engine.check_inputs
check_stray_files = engine.check_stray_files


def verify(c, root, profile):
    return engine.verify(c, root, profile, DESIGN)


def state(c, root, profile, plan_sha):
    """None if nothing exists yet, else the verified check of a completed condition (or BlockedError)."""
    return engine.state(c, root, profile, plan_sha, DESIGN)


def audit(plan, root, sha, stage):
    return engine.audit(plan, root, sha, stage, DESIGN)


def check_receipt(receipt, stage, sha, profile, checks):
    engine.check_receipt(receipt, stage, sha, profile, checks, DESIGN)


def check_allocation_doc(d, profile, at):
    return engine.check_allocation_doc(d, profile, at, DESIGN)


def allocation(path, profile):
    return check_allocation_doc(read_json(path), profile, datetime.now(timezone.utc))


def execute(path, stage, allocation_path, runner=subprocess.run, probe=None):
    """Run the missing conditions of one stage, then write (or re-check) its receipt.

    probe(python, source_root) returns the actual profile; default capture_profile (GPU query).
    """
    probe = capture_profile if probe is None else probe
    engine.execute(path, stage, lambda profile: allocation(allocation_path, profile), DESIGN,
                   runner=runner, probe=probe)
