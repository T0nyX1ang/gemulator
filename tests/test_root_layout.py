"""Public entrypoints, independent game copies and historical CLI delegation."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RootLayoutTests(unittest.TestCase):
    def run_python(self, *arguments, cwd=ROOT, timeout=30):
        return subprocess.run([sys.executable, "-S", *arguments], cwd=cwd,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                              capture_output=True, text=True, encoding="utf-8", timeout=timeout,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def test_game_entries_and_training_share_the_canonical_game_modules(self):
        # Documentation may live here without restoring the old runtime tree.
        self.assertFalse(any((ROOT / "game").rglob("*.py")))
        self.assertFalse((ROOT / "web").exists())
        self.assertFalse((ROOT / "tools").exists())
        self.assertTrue((ROOT / "static/web/vendor/manifest.json").is_file())
        process = self.run_python("-c", """
import main
from gemulator import ai, engine, storage
from training import training_matches
assert main.GameStore is storage.GameStore
assert training_matches.ai is ai and training_matches.engine is engine
server = main.create_server('127.0.0.1', 0)
assert isinstance(server.store, storage.GameStore)
server.server_close()
print('canonical-runtime-ok')
""")
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        self.assertEqual(process.stdout.strip(), "canonical-runtime-ok")
        with TemporaryDirectory() as temporary:
            for name in ("train_ai.py", "sensitivity_ai.py"):
                process = self.run_python(str(ROOT / "scripts" / name), "--help", cwd=temporary)
                self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                self.assertIn("usage:", process.stdout)


    def test_legacy_frozen_cli_uses_its_own_package_after_root_alias_removal(self):
        # Archived runs can use a different package name from the live project.
        # The live project must dispatch into them without restoring aliases.
        with TemporaryDirectory() as temporary:
            run = Path(temporary) / "old snapshot"
            frozen = run / "frozen"
            (frozen / "archived_runtime").mkdir(parents=True)
            (frozen / "archived_runtime/__init__.py").write_text("FROZEN_MARKER = 'old-run-owned-code'\n", encoding="utf-8")
            (frozen / "scripts").mkdir()
            code = """import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from archived_runtime import FROZEN_MARKER
print(json.dumps({'marker': FROZEN_MARKER, 'entry': __file__, 'arguments': sys.argv[1:]}))
"""
            for script, action in (("train_ai", "train"), ("sensitivity_ai", "run")):
                with self.subTest(script=script):
                    entry = frozen / "scripts" / (script + ".py")
                    entry.write_text(code, encoding="utf-8")
                    process = self.run_python("-m", "training.scripts." + script, action,
                                              "--run", str(run), "--resume")
                    self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                    result = json.loads(process.stdout)
                    self.assertEqual(result["marker"], "old-run-owned-code")
                    self.assertEqual(Path(result["entry"]), entry)
                    self.assertEqual(result["arguments"], [action, "--run", str(run), "--resume"])


if __name__ == "__main__":
    unittest.main()
