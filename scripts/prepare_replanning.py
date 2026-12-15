"""Plan 1105_replanning-budget (AGA): H=2 replanning against the reused H=8 baseline.

Read-only unless --write-plan. Implementation and full usage: experiment_tools/aga/plan.py.

    python scripts/prepare_replanning.py --baseline-dir BASE [--baseline-dir BASE2] \\
        --checkpoint-inventory .../checkpoint_inventory.json \\
        --source-manifest .../source_manifest.json \\
        --validation-bank-dir DIR --baseline-host HOST --baseline-gpu-name "GPU NAME" \\
        [--source-root REPO] [--worker single_gpu|gpu0_transport|gpu1_other] \\
        [--transport-gpu-uuid GPU-...  (required for gpu0_transport only)] \\
        [--write-plan EXPERIMENTS/1105_replanning-budget]
"""
import sys

sys.dont_write_bytecode = True  # never leave __pycache__ in the evaluated source tree

from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_tools.aga.plan import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
