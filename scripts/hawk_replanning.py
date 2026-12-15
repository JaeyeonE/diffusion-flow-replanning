"""Two single-GPU workers of 1106_replanning-hawk in one Slurm job (paired H8/H2 evaluation).

Commands: prepare, worker, status, analyze. Implementation: experiment_tools/hawk/ (cli.py).
Batch template: configs/replanning-slurm.sbatch. Usage: docs/hawk.md.
"""
import sys

sys.dont_write_bytecode = True

from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_tools.hawk.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
