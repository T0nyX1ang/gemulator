"""Entrypoints also work when invoked from outside the project."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


class RootLayoutTests(unittest.TestCase):
    def test_entrypoints_are_relative_to_their_source(self):
        with TemporaryDirectory() as directory:
            for path in ("main.py", "build_static.py", "scripts/train_mcts.py"):
                with self.subTest(path=path):
                    process = subprocess.run(
                        [sys.executable, "-S", str(ROOT / path), "--help"],
                        cwd=directory,
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    self.assertEqual(process.returncode, 0, process.stderr)
                    self.assertIn("usage:", process.stdout)
