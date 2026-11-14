"""Compatibility CLI; training implementation is isolated in training/."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.scripts.sensitivity_ai import main
if __name__ == "__main__":
    raise SystemExit(main())
