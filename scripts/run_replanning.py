"""Stage-gated launcher for 1105_replanning-budget (AGA; plan from scripts/prepare_replanning.py).

Read-only status by default; --execute launches one stage, --write-receipt checks a finished
stage. Implementation and full gate description: experiment_tools/aga/launch.py.

    python scripts/run_replanning.py --plan .../1105_replanning-budget/plan.json \\
        --stage validation|calibration|timing_replay|main [--execute --gpu-allocation ALLOC.json] \\
        [--write-receipt] [--python /abs/path/to/python]
"""
import sys

sys.dont_write_bytecode = True  # before importing project modules: no __pycache__ in the source tree

from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_tools.aga.launch import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
