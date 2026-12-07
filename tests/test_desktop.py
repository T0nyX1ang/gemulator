import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import main
from main import create_server


class DesktopTests(unittest.TestCase):
    def test_port_conflict_preserves_the_existing_table_and_opens_the_new_address(self):
        created = []

        def serve(*args, **kwargs):
            server = create_server(*args, **kwargs)
            server.serve_forever = Mock(side_effect=KeyboardInterrupt)
            created.append(server)
            return server

        class ImmediateTimer:
            def __init__(self, delay, callback, args):
                self.callback, self.args = callback, args

            def start(self):
                self.callback(*self.args)

            def cancel(self):
                pass

        with create_server(port=0, quiet=True) as existing:
            original = existing.store.read()
            with (
                patch.dict(os.environ, {"HOST": "0.0.0.0", "PORT": str(existing.server_port)}),
                patch.object(main, "create_server", side_effect=serve),
                patch.object(main, "Timer", ImmediateTimer),
                patch.object(main.webbrowser, "open") as browser,
                patch("builtins.print"),
            ):
                main.main([])
            self.assertEqual(len(created), 1)
            self.assertNotEqual(existing.server_port, created[0].server_port)
            browser.assert_called_once_with(f"http://127.0.0.1:{created[0].server_port}")
            self.assertEqual(existing.store.read(), original)

    def test_cli_opens_browser_by_default_and_passes_backend(self):
        for options, opened in (([], True), (["--no-browser"], False)):
            with patch.object(main, "launch") as launch:
                main.main(["--ai-backend", "numpy", *options])
                self.assertEqual(launch.call_args.kwargs["open_browser"], opened)
                self.assertEqual(launch.call_args.kwargs["backend"], "numpy")
                self.assertEqual(launch.call_args.kwargs["model_path"].name, "expert-30u.json.gz")

    def test_missing_model_fails_before_server_start(self):
        with patch.object(main, "create_server") as create:
            with self.assertRaises(OSError):
                main.launch(model_path=Path("missing-model.json.gz"), backend="python")
            create.assert_not_called()
