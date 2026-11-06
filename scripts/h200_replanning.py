"""Prepare and run paired H8/H2 evaluations on one allocated H200 (1106_replanning-h200).

Commands: probe, prepare, run, analyze. Implementation: experiment_tools/h200/ (cli.py).
Usage: docs/h200.md.
"""
import sys

sys.dont_write_bytecode = True

from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_tools.h200.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
