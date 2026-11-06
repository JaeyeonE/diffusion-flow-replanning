"""Re-audit a finished H200 run and write same-environment timing evidence, then the offline report.

    <out>/same_environment_receipt.json   reference + main checks against the shared profile
    <out>/timing-evidence.json            schema_version 1, both sides on the profile GPU/runtime
    <out>/report/                         experiment_tools.analysis outputs (current_environment)

The engine is ``experiment_tools.paired.report``.
"""
from ..paired import report as engine
from .stages import DESIGN


def analyze_plan(path, output, n_boot=10000):
    """Re-audit launch records and write evidence before offline statistical analysis."""
    return engine.analyze_plan(path, output, DESIGN, n_boot=n_boot)
