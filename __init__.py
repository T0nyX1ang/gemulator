"""Expose the game package when launching `gemulator.main` from the parent directory."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
__path__.append(str(_ROOT / "gemulator"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
