"""Command-line entry point for the standard-library MCTS trainer."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemulator.ai.training.mcts import main

if __name__ == "__main__":
    raise SystemExit(main())
