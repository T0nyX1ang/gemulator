import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import main
from main import create_server
from gemulator import engine
from gemulator.ai import core as ai, native as parallel_native
from gemulator.ai.params import DEFAULT_AI_PARAMS, player_params


class DesktopTests(unittest.TestCase):
    def test_bundled_trained_policies_follow_seats_and_remain_new_game_defaults(self):
        expected = player_params(json.loads(main.default_params_path().read_text(encoding="utf-8")))
        self.assertNotEqual(expected[0], DEFAULT_AI_PARAMS)
        self.assertNotEqual(expected[0], expected[1])
        created = []

        def serve(*args, **kwargs):
            server = create_server(*args, **kwargs)
            server.serve_forever = Mock(side_effect=KeyboardInterrupt)
            created.append(server)
            return server

        with TemporaryDirectory() as directory, patch("os.getcwd", return_value=directory), \
                patch.object(main, "create_server", side_effect=serve), patch("builtins.print"):
            main.main(["--host", "127.0.0.1", "--port", "0", "--no-browser"])
        store = created[0].store
        state = store.read()
        self.assertEqual(player_params(state["ai_params"]), expected)
        for controllers in (["ai", "human"], ["human", "ai"], ["ai", "ai"]):
            state = store.reset(["玩家一", "玩家二"], state["revision"], controllers=controllers)
            self.assertEqual(player_params(state["ai_params"]), expected)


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
            with patch.dict(os.environ, {"HOST": "0.0.0.0", "PORT": str(existing.server_port)}), \
                    patch.object(main, "create_server", side_effect=serve), \
                    patch.object(main, "Timer", ImmediateTimer), \
                    patch.object(main.webbrowser, "open") as browser, patch("builtins.print"):
                main.main(["--open-browser"])
            self.assertEqual(len(created), 1)
            self.assertNotEqual(existing.server_port, created[0].server_port)
            browser.assert_called_once_with(f"http://127.0.0.1:{created[0].server_port}")
            self.assertEqual(existing.store.read(), original)

    def test_source_and_frozen_browser_defaults_allow_explicit_overrides(self):
        for frozen in (False, True):
            for arguments, opened in (([], frozen), (["--open-browser"], True), (["--no-browser"], False)):
                with self.subTest(frozen=frozen, arguments=arguments), \
                        patch.object(main.sys, "frozen", frozen, create=True), patch.object(main, "launch") as launch:
                    main.main(["--host", "127.0.0.1", "--port", "0", *arguments])
                    expected_path = main.ROOT / "config" / ("ai_params_bundle.json" if frozen else "ai_params_best.json")
                    launch.assert_called_once_with("127.0.0.1", 0, params_path=expected_path, open_browser=opened)
                    launch.reset_mock()
                    main.main(["--ai-params", "other-policy.json", *arguments])
                    self.assertEqual(launch.call_args.kwargs["params_path"], Path("other-policy.json"))

    def test_worker_entry_does_not_start_a_server_or_load_default_policies(self):
        with patch("gemulator.ai.parallel.worker_main") as worker, patch.object(main, "launch") as launch, \
                patch.object(main, "default_params_path", side_effect=AssertionError("Worker policies come from its task")):
            main.main(["--ai-worker"])
            worker.assert_called_once_with()
            launch.assert_not_called()

    def test_missing_or_invalid_policies_fail_before_starting_a_server(self):
        with TemporaryDirectory() as directory, patch.object(main, "create_server") as create:
            path = Path(directory) / "policies.json"
            for content in (None, "{bad", "null", '{"unknown_parameter": 1}'):
                if content is not None:
                    path.write_text(content, encoding="utf-8")
                with self.subTest(content=content), patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                    main.main(["--ai-params", str(path), "--no-browser"])
                self.assertEqual(error.exception.code, 2)
                create.assert_not_called()

    def test_worker_reuses_matching_sources_and_isolates_alternatives(self):
        with patch.object(parallel_native.sys, "frozen", True, create=True), \
                patch.object(parallel_native, "_load", side_effect=AssertionError("No loose .py files in the bundle")):
            modules = parallel_native._search_modules({})
            self.assertEqual(modules, (ai, engine))
            self.assertEqual(parallel_native._worker_command(), [parallel_native.sys.executable, "--ai-worker"])
        with patch.object(parallel_native.sys, "frozen", False, create=True):
            self.assertEqual(parallel_native._worker_command(),
                             [parallel_native.sys.executable, "-S", "-m", "gemulator.ai.native"])
            with patch.object(parallel_native, "_load", side_effect=AssertionError("Do not initialize identical sources twice")):
                self.assertEqual(parallel_native._search_modules({"ai_path": ai.__file__, "engine_path": engine.__file__}),
                                 (ai, engine))
            with TemporaryDirectory() as directory:
                sources = {}
                for name, module in (("ai", ai), ("engine", engine)):
                    target = Path(directory) / (name + ".py")
                    target.write_text(Path(module.__file__).read_text(encoding="utf-8-sig") +
                                      "\nSOURCE_MARKER = 'alternate'\n", encoding="utf-8")
                    sources[name + "_path"] = str(target)
                alternate_ai, alternate_engine = parallel_native._search_modules(sources)
                self.assertIsNot(alternate_ai, ai)
                self.assertIsNot(alternate_engine, engine)
                self.assertEqual(alternate_ai.SOURCE_MARKER, "alternate")
                self.assertIs(alternate_ai.apply_action, alternate_engine.apply_action)


if __name__ == "__main__":
    unittest.main()
