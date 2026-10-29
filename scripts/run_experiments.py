"""Run from a checkout without requiring an editable installation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy_study.experiments import main


if __name__ == "__main__":
    sys.exit(main())
