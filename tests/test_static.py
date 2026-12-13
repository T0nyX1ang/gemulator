"""Browser integration test for the generated static site."""

import json
import os
import unittest
from contextlib import ExitStack
from functools import partial
from http.server import SimpleHTTPRequestHandler
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlsplit

from build_static import ROOT, build
from gemulator.ai.backend.browser import _CARD_TABLE, _entity_request, _policy_request
from gemulator.ai.mcts.action_ids import action_indices, noble_slots
from gemulator.ai.mcts.board import encode_entity_board, entity_inputs, noble_entities
from gemulator.catalog import COLORS
from gemulator.engine import new_game
from gemulator.rules import legal_moves
from serve_static import StaticHandler, StaticServer
from tests.scenarios import crowded_game, mixed_reservation_position
from tests.test_checkmate import _two_turn_game


class Handler(StaticHandler):
    def end_headers(self):
        SimpleHTTPRequestHandler.end_headers(self)

    def log_message(self, *args):
        pass


def browser_executable():
    for candidate in (
        Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _check_bank(page, stock, selected):
    assert page.evaluate("state.bank") == stock
    counts = page.locator("button.bank-token").evaluate_all("""buttons => Object.fromEntries(
        buttons.map(button => [
            button.dataset.color || button.dataset.replayColor,
            [Number(button.querySelector('.bank-quantity').firstChild.textContent),
             Number(button.querySelector('.selected-number')?.textContent || 0)],
        ])
    )""")
    assert counts == {color: [count - selected.get(color, 0), selected.get(color, 0)] for color, count in stock.items()}


def _check_batched_predictions(page):
    games = [new_game(seed=i) for i in range(6)] + [mixed_reservation_position(), crowded_game(0)]
    inputs = []
    for game in games:
        slots = noble_slots(game)
        actions = action_indices(game, legal_moves(game), slots)
        nobles = noble_entities(game, slots)
        state = encode_entity_board(game)
        entities = json.dumps(entity_inputs(state))
        compact = _entity_request(state)
        inputs.append((_policy_request(actions, nobles), entities, compact))
    # Same board, different legal actions.
    inputs.append((_policy_request(actions[:1], nobles), entities, compact))
    assert page.evaluate(
        """async ([inputs, table]) => {
        const {createPredictor, expandEntities, loadSimd} = await import('./inference.mjs');
        const identical = (a, b) => Array.isArray(a)
            ? a.length === b.length && a.every((x, i) => identical(x, b[i]))
            : Object.is(a, b);
        for (const [, full, compact] of inputs) {
            if (!identical(JSON.parse(full), expandEntities(JSON.parse(compact), table))) {
                throw Error('Compact input changed a feature');
            }
        }
        const weights = await fetch('./model.bin.gz');
        const buffer = await new Response(weights.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
        const single = createPredictor(buffer);
        const expected = inputs.map(([request, entities]) => single(request, entities));
        const simd = await loadSimd();
        if (!simd) throw Error('Missing SIMD kernel in generated site');
        const exports = new Set(WebAssembly.Module.exports(simd).map(item => item.name));
        for (const name of ['m96_288', 's96_96', 's96_32', 'scores', 'values']) {
            if (!exports.has(name)) throw Error('Missing SIMD export ' + name);
        }
        const check = module => {
            const batched = createPredictor(buffer, module);
            // Vary board boundaries and order, then exercise duplicate and cached inputs.
            return [[0,1,2,3,4,5,6,7], [7,8,8,0], [6], [7,6,0,8,1]].every((indices, batch) => {
                const suffix = batch === 3 ? ' ' : '';
                const results = batched.batch(indices.map(i => inputs[i][0]), indices.map(i => inputs[i][2] + suffix), table);
                return results.length === indices.length && results.every((result, i) => result === expected[indices[i]]);
            });
        };
        if (!check(simd)) throw Error('SIMD differs from scalar FP64');
        const originalFetch = globalThis.fetch;
        try {
            for (const response of [new Response(null, {status: 404}), new Response('invalid wasm')]) {
                globalThis.fetch = async () => response;
                const fallback = await loadSimd();
                if (fallback !== null || !check(fallback)) throw Error('FP64 fallback failed');
            }
        } finally {
            globalThis.fetch = originalFetch;
        }
        return true;
    }""",
        [inputs, _CARD_TABLE],
    )


def _check_game(page, address):
    page.goto(address)
    page.wait_for_function("Gemulator.engine === 'micropython' && typeof state !== 'undefined' && state !== null")
    _check_batched_predictions(page)
    assert page.locator(".gem-card").count() == 12
    assert page.locator("#nobles .noble-name").all_text_contents() == page.evaluate(
        "state.nobles.map(({id}) => '贵族 ' + id.slice(1))"
    )
    names = ["标准思考", "深度思考", "极限思考"]
    for select in ("#ai-level-0", "#ai-level-1", "#replay-ai-level"):
        assert [s.strip() for s in page.locator(f"{select} option").all_text_contents()] == names
    assert page.locator("#ai-toggle-button").inner_text() == "开始自动对局"

    page.evaluate("""async () => {
        globalThis.postGame = (path, body) => Gemulator.request(path, {
            method: 'POST', body: JSON.stringify(body),
        });
        const s = await Gemulator.getState();
        acceptState(await postGame('/api/new-game', {revision:s.revision, seed:42,
            controllers:['human','ai'], ai_levels:['standard','standard']}), {handoff:false});
    }""")
    stock = page.evaluate("state.bank")
    blue = page.locator('.bank-token[data-color="blue"]')
    blue.click()
    _check_bank(page, stock, {"blue": 1})
    blue.click()
    _check_bank(page, stock, {"blue": 2})
    assert page.evaluate("selectedTokens") == {"blue": 2}
    page.locator('.bank-token[data-color="white"]').click()
    _check_bank(page, stock, {"blue": 1, "white": 1})
    page.locator('.bank-token[data-color="green"]').click()
    page.locator(".take-button").click()
    page.wait_for_function("state.history_length === 1 && !busy")
    assert page.evaluate("state.bank.blue") == stock["blue"] - 1
    assert not page.evaluate("state.ai_running || state.ai_thinking")
    page.locator("#ai-level-1").select_option("standard")
    page.locator("#ai-step-button").click()
    page.wait_for_function("!aiInFlight && state.history_length === 2")
    stats = page.evaluate("state.last_ai[1].stats")
    assert (stats["method"], stats["backend"], stats["simulations"]) == ("mcts", "browser", 400)
    assert stats["nodes"] == 400

    page.locator("#replay-button").click()
    page.locator("#replay-ai-level").select_option("standard")
    page.wait_for_function("replay?.analysisStatus === 'ready'")
    page.locator('.bank-token[data-replay-color="blue"]').click(click_count=2)
    _check_bank(page, stock, {"blue": 2})
    page.locator("#replay-take-clear").click()
    _check_bank(page, stock, {})
    actual = page.evaluate("replay.analysis")
    assert actual["stats"]["simulations"] == 400
    assert actual["actual_operation"]["status"] == "scored"
    assert actual["actual_operation"]["visits"] >= actual["stats"]["played_visit_floor"] == 50
    assert actual["win_rate"]["method"] == "mcts"
    player_row = page.locator("#replay-actual")
    best_row = page.locator("#replay-score-best")
    assert player_row.inner_text().startswith(page.evaluate("state.players[0].name") + "：")
    assert best_row.inner_text().startswith("AI 建议：")
    assert best_row.locator("xpath=preceding-sibling::*[1]").get_attribute("id") == "replay-actual"
    for row in (player_row, best_row):
        assert row.locator(".replay-move-score").inner_text().startswith("评分 ")
        assert row.locator(".replay-move-win-rate").inner_text().startswith("胜率 ")
        assert row.locator(".replay-move-visits").inner_text().startswith("访问 ")
        assert row.evaluate("""element => {
            const body = getComputedStyle(element);
            return Array.from(element.querySelectorAll('.replay-move-metric')).every(metric => {
                const style = getComputedStyle(metric);
                const weightMatches = metric.classList.contains('replay-move-visits')
                    ? style.fontWeight === body.fontWeight
                    : Number(style.fontWeight) > Number(body.fontWeight);
                return style.fontFamily === body.fontFamily && style.fontSize === body.fontSize && weightMatches;
            });
        }""")
    assert len(actual["decks"]) == 3 and len(actual["cards"]) == 12 and actual["take_options"]
    assert abs(sum(actual["win_rate"]["probabilities"]) - 1.0) < 1e-12
    assert "当前胜率" in page.locator("#win-rate-result").inner_text()
    page.locator("#replay-exit").click()

    with page.expect_download() as downloaded:
        page.locator("#record-export-button").click()
    record = json.loads(downloaded.value.path().read_text(encoding="utf-8"))
    assert record["schema"] == "gemulator-record-3"
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#record-file").set_input_files(downloaded.value.path())
    page.wait_for_function("replay?.step === 0 && liveState.history_length === 2")
    page.reload()
    page.wait_for_function("typeof state !== 'undefined' && state?.history_length === 2")

    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#record-file").set_input_files(
        {
            "name": "legacy.json",
            "mimeType": "application/json",
            "buffer": json.dumps(dict(record, schema=3)).encode(),
        }
    )
    page.wait_for_function("replay?.step === 0 && liveState.history_length === 2")
    page.evaluate("""() => {
        const key = Object.keys(sessionStorage).find(key => key.startsWith("gemulator:"));
        const session = JSON.parse(sessionStorage.getItem(key));
        sessionStorage.setItem(key, JSON.stringify({...session, schema: 3}));
    }""")
    page.reload()
    page.wait_for_function("typeof state !== 'undefined' && state?.history_length === 2")
    assert page.evaluate("async () => (await Gemulator.exportSession()).schema") == "gemulator-record-3"

    checkmate_board = _two_turn_game()
    checkmate_board.pop("log")
    page.evaluate(
        """async (initial) => {
        const s = await Gemulator.getState();
        const record = {schema:'gemulator-record-3', initial, actions:[], controllers:['human','ai'], ai_levels:['strong','strong']};
        const prepared = await Gemulator.request('/api/record/import', {method:'POST', body:JSON.stringify({revision:s.revision, record})});
        acceptState(prepared, {handoff:false});
    }""",
        checkmate_board,
    )
    page.locator("#replay-button").click()
    page.wait_for_function("replay?.analysisStatus === 'ready'")
    analysis = page.evaluate("replay.analysis")
    proof = analysis["checkmate"]["attack"]
    assert (proof["status"], proof["depth"], proof["jobs"]) == ("checkmate", 2, 5), proof
    assert analysis["win_rate"] == {"method": "forced", "probabilities": [0, 1, 0]}
    win_rate = page.locator("#win-rate-result").inner_text()
    assert "已证明必胜" in win_rate and "玩家二胜率 100.0%" in win_rate
    scored = [item for item in analysis["actions"] if item.get("forced_win")]
    assert len(scored) == len(proof["proven_actions"])
    assert all(item["score"] == 100 for item in scored)
    evidence = page.locator("#replay-checkmate-evidence")
    assert evidence.is_visible() and evidence.get_attribute("open") is None
    assert page.locator("#replay-checkmate-summary").is_hidden()
    assert evidence.locator("summary").inner_text() == "玩家二 · 两手必胜实例路线"
    assert "+100.0" in page.locator("#replay-score-best").inner_text()
    evidence.locator("summary").click()
    assert evidence.locator("li").first.is_visible()
    if len(scored) > 1:
        assert evidence.locator("#replay-checkmate-first-actions li").count() == len(scored)
    assert page.evaluate("""getComputedStyle(document.querySelector('#replay-checkmate-line li')).fontSize ===
                            getComputedStyle(document.querySelector('#replay-score-best')).fontSize""")
    page.evaluate("""() => {
        const attack = {...replay.analysis.checkmate.attack, status:'unknown', complete:false, reason:'time', line:[]};
        renderCheckmateAnalysis({attack});
    }""")
    assert page.locator("#replay-checkmate-summary").inner_text() == "存在必胜路线（因达到限时而未搜索完全）"
    assert evidence.is_visible()
    assert evidence.locator("#replay-checkmate-first-actions li").count() == len(scored)
    page.locator("#replay-ai-level").select_option("strong")
    page.wait_for_function("replay?.analysisStatus === 'ready' && replay.analysis.level === 'strong'")
    assert evidence.get_attribute("open") is None
    public_report = page.evaluate("""async () => {
        const query = new URLSearchParams({step: 0, viewer: 0, game_id: state.id,
            session_id: state.session_id, level: 'standard'});
        return Gemulator.request('/api/replay-analysis?' + query);
    }""")
    assert list(public_report["checkmate"]) == ["attack"]
    assert public_report["checkmate"]["attack"]["reason"] == "actor_view_required"
    assert public_report["win_rate"]["method"] == "mcts"
    assert all(item["action"].get("card_id") != "c23" and not item.get("forced_win") for item in public_report["actions"])
    page.locator("#replay-exit").click()

    full = new_game(seed=15)
    for color in COLORS:
        full["players"][0]["tokens"][color] = 2
        full["bank"][color] = 2
    full["players"][1]["reserved"].append(full["decks"]["2"].pop())
    full.pop("log")
    page.evaluate(
        """async (initial) => {
        const s = await Gemulator.getState();
        const record = {schema:'gemulator-record-3', initial, actions:[], controllers:['human','ai'], ai_levels:['standard','standard']};
        const next = await Gemulator.request('/api/record/import', {method:'POST', body:JSON.stringify({revision:s.revision, record})});
        acceptState(next, {handoff:false});
    }""",
        full,
    )
    for color in ("white", "green", "red"):
        page.locator(f'.bank-token[data-color="{color}"]').click()
    page.locator("#take-confirm").click()
    dialog = page.locator("#take-return-dialog")
    assert dialog.locator(".planned-take").is_visible()
    dialog.get_by_role("button", name="取消拿取").click()

    page.locator('.deck[data-level="3"]').click()
    page.locator('[data-blind-confirm="3"]').click()
    preview = dialog.locator(".return-card-preview .gem-card")
    assert preview.get_attribute("data-card-id") == full["decks"]["3"][-1]
    assert preview.is_visible()
    assert not page.locator("#action-body .gem-card, #action-body .return-control").count()
    assert page.evaluate("state.phase === 'return_tokens' && state.current_player === 0 && state.turn === 1")
    dialog.get_by_role("button", name="返回牌桌").click()
    page.locator("#open-return-dialog").click()
    assert preview.is_visible()
    dialog.locator('[data-plan-return="blue"][data-delta="1"]').click()
    dialog.locator("#take-return-confirm").click()
    page.wait_for_function("state.current_player === 1 && state.history_length === 1")
    assert not dialog.is_visible()
    (entry,) = page.evaluate("state.log.slice(1)")
    assert entry["action"] == {"action": "reserve", "player_id": 0, "level": 3, "return_tokens": {"blue": 1}}
    assert entry["message"] == "从 3 级牌堆盲抽并预留一张卡牌，获得黄金 ×1，归还 蓝宝石 x1"

    report = page.evaluate(
        """async (initial) => {
        const post = (path, body) => Gemulator.request(path, {method:'POST', body:JSON.stringify(body)});
        let s = await Gemulator.getState();
        const record = {schema:'gemulator-record-3', initial, actions:[], controllers:['ai','ai'], ai_levels:['extreme','standard']};
        s = await post('/api/record/import', {revision:s.revision, record});
        s = await post('/api/ai-step', {revision:s.revision});
        const hardest = s.last_ai[0].stats;
        let selfPlay = await post('/api/new-game', {revision:s.revision, seed:42,
            controllers:['ai','ai'], ai_levels:['standard','standard']});
        let turns = 0;
        while (selfPlay.phase !== 'finished' && turns++ < 180) {
            selfPlay = await post('/api/ai-step', {revision:selfPlay.revision});
        }
        return {hardest, phase:selfPlay.phase, turns, winners:selfPlay.winners,
            scores:selfPlay.players.map(player => player.score)};
    }""",
        full,
    )
    assert report["hardest"]["simulations"] == 1600 and report["hardest"]["root_candidates"] == 119
    assert report["phase"] == "finished" and report["winners"], report


class StaticSiteTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("playwright"), "Playwright is not installed.")
    def test_generated_site_in_chromium(self):
        from playwright.sync_api import sync_playwright

        if not (ROOT / "static/web/vendor/manifest.json").is_file():
            self.skipTest("Prepare the browser runtime with scripts/vendor_runtime.py.")
        with ExitStack() as stack:
            playwright = stack.enter_context(sync_playwright())
            executable = browser_executable()
            if executable is None and not Path(playwright.chromium.executable_path).is_file():
                self.skipTest("Install Chromium with uv run playwright install chromium.")

            temp = stack.enter_context(TemporaryDirectory(prefix="gemulator-static-test-"))
            directory, _ = build(Path(temp) / "site")
            # Serve from a nested URL to catch absolute asset references.
            server = stack.enter_context(StaticServer(("127.0.0.1", 0), partial(Handler, directory=str(directory.parent))))
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            stack.callback(thread.join, 5)
            stack.callback(server.shutdown)
            browser = playwright.chromium.launch(executable_path=executable)
            stack.callback(browser.close)
            context = browser.new_context(viewport={"width": 1440, "height": 1050})
            context.add_init_script("Object.defineProperty(navigator, 'hardwareConcurrency', {value: 7})")
            external = []

            def route(request):
                url = urlsplit(request.request.url)
                if url.hostname == "127.0.0.1" and not url.path.startswith("/api/"):
                    request.continue_()
                else:
                    external.append(request.request.url)
                    request.abort()

            context.route("http**/*", route)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda message: print(message.text[:350], flush=True) if message.type == "error" else None)
            _check_game(page, f"http://127.0.0.1:{server.server_port}/{directory.name}/")
            self.assertEqual(external, [])
            self.assertEqual(errors, [])
