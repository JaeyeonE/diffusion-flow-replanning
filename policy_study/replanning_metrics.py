"""Compatibility import path for the offline H=2 vs H=8 replanning analysis.

The implementation lives in ``experiment_tools.analysis`` (see its package docstring for the
module layout). This module only re-exports the public analysis interface under the names it
had before the split; it contains no logic of its own.
"""
from experiment_tools.analysis.cli import main
from experiment_tools.analysis.collect import load_condition, normalize_new_roots, normalize_tasks
from experiment_tools.analysis.consistency import design_mismatches, latency_comparability, pair_mismatches
from experiment_tools.analysis.evidence import (
    CALIBRATION_KIND, CALIBRATION_TOLERANCE, CAN6_GATE, CPU_LOAD_WARNING, EVIDENCE_LIMITATION,
    SAME_ENVIRONMENT_GATE, TIMING_REPLAY_EPISODES, TIMING_REPLAY_GATE, TIMING_REPLAY_KIND,
    validate_calibration_receipt, validate_same_environment_receipt, validate_timing_evidence,
    validate_timing_replay_receipt)
from experiment_tools.analysis.report import (
    ANALYSIS_PURPOSES, BASELINE_ROLES, LIMITATIONS, MULTI_ROOT_LATENCY_REASON, OUTPUT_FILES, analyze,
    write_outputs)
from experiment_tools.analysis.schema import POLICY_PATH_FILES, RUNTIME_VERSION_KEYS, noise_shape, timing_flags
from experiment_tools.analysis.stats import COST_METRICS, LATENCY_METRICS, condition_stats
from experiment_tools.design import (H_BASE as BASE_H, H_NEW as NEW_H, KS as STEPS, METHODS, SAMPLERS,
                                     TASKS as TASK_NAMES, TRAIN_SEEDS)
