"""Offline H=2 vs H=8 replanning analysis over existing evaluation results (CPU only).

    python scripts/analyze_replanning.py --new-results NEW_ROOT [--new-results NEW_ROOT2 ...] \\
        --baseline-results BASE_ROOT --output-dir OUT [--expected-episodes 50] \\
        [--tasks can square lift tool_hang transport] [--analysis-purpose primary|timing] \\
        [--timing-evidence EVIDENCE.json]

Reads only <task>/main/<method>_s<s>_seed<s>_k<K>_h<H>.jsonl (baseline layout) or
main/outputs/<task>_<method>_seed<s>_k<K>_h<H>.jsonl (replanning runner layout), each
with .meta.json: H=2 from --new-results, H=8 from --baseline-results, K in {1, 4, 16}.
validation/ and calibration/ outputs, smoke and video directories are skipped. Writes summary.json, per-seed.csv, aggregate.csv and
paired.csv; never overwrites them. Exit 0 only when the audit is complete.

--new-results may repeat: roots are merged and a condition present in two roots is invalid.
Several roots never give an official latency comparison (separate per-GPU timing reports).
--analysis-purpose primary (default) never reads timing_replay outputs; timing labels success
rates as descriptive timing references and also accepts H=8
<root>/timing_replay/outputs/<task>_<method>_seed<s>_k<K>_h8.jsonl (or <root>/outputs/... when
the baseline root is itself timing_replay). New H=2 results are always read from main only.
Runs no evaluation, training, GPU work or external commands.

Implementation: experiment_tools.analysis.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiment_tools.analysis.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
