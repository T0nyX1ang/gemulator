"""Optional browser acceptance: uv run --with playwright python scripts/check_static.py."""
import hashlib
import json
import os
from pathlib import Path
import sys
from threading import Thread
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve_static import StaticServer, StaticHandler


class Handler(StaticHandler):
    # Deliberately omit COOP/COEP: the basic site must work on plain hosting.
    def end_headers(self):
        from http.server import SimpleHTTPRequestHandler
        SimpleHTTPRequestHandler.end_headers(self)

    def log_message(self, *args):
        pass


def main():
    site = ROOT / "dist/static"
    output = ROOT / ".artifacts/static-check"
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(str(site))
    server = StaticServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    report = {"external_requests": [], "http_api_requests": [], "failed_requests": [], "checks": []}
    try:
        with sync_playwright() as pw:
            options = {}
            for candidate in (Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "Google/Chrome/Application/chrome.exe",
                              Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe"):
                if candidate.is_file():
                    options["executable_path"] = str(candidate)
                    break
            browser = pw.chromium.launch(headless=True, **options)
            context = browser.new_context(viewport={"width": 1440, "height": 1050})

            def route(request):
                address = urlsplit(request.request.url)
                if address.scheme in ("http", "https") and address.hostname != "127.0.0.1":
                    report["external_requests"].append(request.request.url)
                    return request.abort()
                if address.path.startswith("/api/"):
                    report["http_api_requests"].append(request.request.url)
                    return request.abort()
                return request.continue_()

            context.route("**/*", route)
            context.on("requestfailed", lambda request: report["failed_requests"].append({"url":request.url,"error":request.failure}))
            page = context.new_page()
            page.set_default_timeout(30000)
            page.on("pageerror", lambda error: print("pageerror", error, flush=True))
            page.on("console", lambda message: print("console", message.text[:700], flush=True) if message.type == "error" else None)
            address = f"http://127.0.0.1:{server.server_port}/"
            page.goto(address)
            page.wait_for_function("globalThis.Gemulator?.engine === 'micropython' && typeof state !== 'undefined' && state !== null")
            assert page.locator(".gem-card").count() == 12
            report["checks"].append("real_micropython_static_site_without_api_or_external_requests")
            print("initialized", flush=True)
            report["api_errors"] = page.evaluate("""async () => {
                const before = await Gemulator.getState();
                const cases = [
                  ['GET', '/api/missing', 404], ['POST', '/api/state', 405],
                  ['GET', '/api/actions', 405], ['GET', '/api/new-game', 405],
                  ['GET', '/api/ai-step', 405], ['GET', '/api/ai-control', 405],
                  ['GET', '/api/replay-analysis-cancel', 405], ['POST', '/api/actions', 422],
                  ['GET', '/api/state?viewer=0&viewer=1', 422],
                  ['GET', '/api/replay?step=%EF%BC%90', 422],
                  ['GET', '/api/replay-analysis?level=nope', 422],
                  ['GET', '/api/replay?step=999', 400], ['GET', '/api/replay?game_id=old', 409]
                ];
                for (const [method, path, expected] of cases) {
                  try {
                    await Gemulator.request(path, {method, ...(method === 'POST' ? {body:'{}'} : {})});
                    throw new Error(`Expected ${expected} for ${path}`);
                  } catch (error) {
                    if (error.status !== expected) throw error;
                  }
                }
                const after = await Gemulator.getState();
                if (after.id !== before.id || after.revision !== before.revision ||
                    after.history_length !== before.history_length) throw new Error('Invalid API request mutated the game');
                return cases;
            }""")
            report["checks"].append("shared_api_route_validation_and_error_statuses_in_real_micropython")
            page.locator('.bank-token[data-color="blue"]').click()
            page.locator('.bank-token[data-color="blue"]').click()
            assert page.evaluate("selectedTokens") == {"blue": 2}
            page.locator('.bank-token[data-color="white"]').click()
            assert page.evaluate("selectedTokens") == {"blue": 1, "white": 1}
            page.locator('.bank-token[data-color="green"]').click()
            page.locator(".take-button").click()
            page.wait_for_function("state.history_length === 1")
            if page.locator("#handoff-dialog").evaluate("element => element.open"):
                page.locator("#handoff-button").click()
            report["checks"].append("human_atomic_take_and_same_color_mode_switch")
            page.evaluate("""async () => {
                const s = await Gemulator.getState();
                const next = await Gemulator.request('/api/actions', {method:'POST', body:JSON.stringify({
                  action:'reserve', card_id:s.legal_actions.reserve[0], player_id:s.current_player,
                  revision:s.revision, session_id:s.session_id})});
                acceptState(next, {handoff:false});
            }""")
            page.locator('[data-public-reserved="1"]').click()
            assert page.locator("#public-reserved-cards .gem-card").count() == 1
            page.locator("#public-reserved-dialog [data-close]").click()
            report["checks"].append("public_reservations_dialog")
            before = page.evaluate("({id:state.id,revision:state.revision,history:state.history_length})")
            page.reload()
            page.wait_for_function("typeof state !== 'undefined' && state?.history_length === 2")
            assert page.evaluate("({id:state.id,revision:state.revision,history:state.history_length})") == before
            report["checks"].append("refresh_restores_private_game_and_full_history")
            page.evaluate("""() => {
                const suffix = `:${location.pathname.replace(/index\\.html$/, '')}:v2`;
                const key = `gemulator${suffix}`;
                const saved = sessionStorage.getItem(key);
                if (!saved) throw new Error('Missing canonical saved session');
                sessionStorage.setItem(`archived${suffix}`, saved);
                sessionStorage.setItem(`unrelated${suffix}`, '{"schema":2,"initial":null,"actions":[]}');
                sessionStorage.removeItem(key);
            }""")
            page.reload()
            page.wait_for_function("typeof state !== 'undefined' && state?.history_length === 2")
            assert page.evaluate("({id:state.id,revision:state.revision,history:state.history_length})") == before
            assert page.evaluate("""() => {
                const suffix = `:${location.pathname.replace(/index\\.html$/, '')}:v2`;
                return !!sessionStorage.getItem(`gemulator${suffix}`) &&
                  sessionStorage.getItem(`archived${suffix}`) === null &&
                  sessionStorage.getItem(`unrelated${suffix}`) !== null;
            }""")
            report["checks"].append("renamed_namespace_migrates_same_path_sessions_without_removing_unrelated_data")
            page.evaluate("replayAILevel='fast'; document.querySelector('#replay-ai-level').value='fast'")
            page.locator("#replay-button").click()
            page.wait_for_function("replay?.analysisStatus === 'ready'", timeout=90000)
            assert page.evaluate("replay.analysis.actor") == 0
            assert page.evaluate("replay.analysis.actual_operation.status") == "scored"
            assert page.evaluate("Object.keys(replay.analysis.cards).length") >= 12
            assert page.evaluate("Object.keys(replay.analysis.decks).length") == 3
            report["checks"].append("replay_card_blind_draw_take_and_actual_action_scores")
            page.locator("#replay-exit").click()
            before_reserve = page.evaluate("""async()=> {
                let s=await Gemulator.getState();
                s=await Gemulator.request('/api/new-game',{method:'POST',body:JSON.stringify({
                  revision:s.revision,seed:42,controllers:['human','human']})});
                for(let turn=0;turn<10;turn++){
                  if(s.players.every(p=>Object.values(p.tokens).reduce((a,b)=>a+b,0)===10)) break;
                  const tokens=s.legal_actions.take.slice().sort((a,b)=>
                    Object.values(b).reduce((x,y)=>x+y,0)-Object.values(a).reduce((x,y)=>x+y,0))[0];
                  const held={...s.players[s.current_player].tokens};
                  for(const [c,n] of Object.entries(tokens)) held[c]+=n;
                  let excess=Math.max(0,Object.values(held).reduce((a,b)=>a+b,0)-10);
                  const returns={};
                  for(const [c,n] of Object.entries(held)){
                    const count=Math.min(n,excess);if(count){returns[c]=count;excess-=count;}
                  }
                  s=await Gemulator.request('/api/actions',{method:'POST',body:JSON.stringify({
                    revision:s.revision,player_id:s.current_player,action:'take',tokens,return_tokens:returns})});
                }
                acceptState(s,{handoff:false});
                return s.history_length;
            }""")
            assert page.evaluate("Object.values(state.players[state.current_player].tokens).reduce((a,b)=>a+b,0)") == 10
            page.locator(".gem-card[data-card]").first.click()
            page.locator("#card-reserve").click()
            assert page.locator("#take-return-dialog").evaluate("element=>element.open")
            page.locator('[data-plan-return="gold"][data-delta="1"]').click()
            page.locator("#take-return-confirm").click()
            page.wait_for_function("expected=>state.history_length===expected", arg=before_reserve+1)
            assert page.evaluate("state.log.at(-1).action.return_tokens") == {"gold": 1}
            assert page.evaluate("state.phase") == "action"
            if page.locator("#handoff-dialog").evaluate("element => element.open"):
                page.locator("#handoff-button").click()
            report["checks"].append("full_hand_reserve_gold_and_return_is_one_ui_action")
            profile_ids = json.loads((site / "build-manifest.json").read_text(encoding="utf-8"))["params_ids"]
            for ai_seat in (0, 1):
                page.locator("#new-game-button").click()
                page.locator("#game-mode").select_option("human_ai")
                page.locator("#human-seat").select_option(str(1 - ai_seat))
                page.locator('#new-game-form button[type="submit"]').click()
                page.wait_for_function("seat => !busy && state.history_length===0 && state.controllers[seat]==='ai'", arg=ai_seat)
                page.wait_for_timeout(650)
                assert not page.evaluate("state.ai_running || state.ai_thinking || aiInFlight")
                assert page.evaluate("state.history_length") == 0
                assert page.locator("#ai-toggle-button").inner_text() == "开始自动对局"
                page.locator(f"#ai-level-{ai_seat}").select_option("fast")
                page.wait_for_function("seat => !aiControlInFlight && state.ai_levels[seat]==='fast'", arg=ai_seat)
                before_ai = page.evaluate("""async (aiSeat) => {
                    let s = await Gemulator.getState();
                    if(s.current_player!==aiSeat) s = await Gemulator.request('/api/actions',{method:'POST',body:JSON.stringify({
                      revision:s.revision,session_id:s.session_id,player_id:s.current_player,action:'take',tokens:{white:2}})});
                    acceptState(s,{handoff:false});
                    return s.history_length;
                }""", ai_seat)
                page.wait_for_timeout(650)
                assert not page.evaluate("state.ai_running || state.ai_thinking || aiInFlight")
                assert page.evaluate("state.history_length") == before_ai
                page.locator("#ai-step-button").click()
                page.wait_for_function("history => !aiInFlight && state.history_length===history+1", arg=before_ai)
                result = page.evaluate("seat => state.last_ai[seat].stats", ai_seat)
                assert result["params_id"] == profile_ids[ai_seat]
                assert result["depth"] == 1 and result["full_width"] and result["budget_seconds"] is None
                assert page.locator(f"#ai-level-field-{1 - ai_seat}").is_hidden()
                assert page.locator(f"#ai-level-field-{ai_seat}").is_visible()
                history = page.evaluate("state.history_length")
                page.locator(f"#ai-level-{ai_seat}").select_option("standard")
                page.wait_for_function("seat => !aiControlInFlight && state.ai_levels[seat] === 'standard'", arg=ai_seat)
                assert page.evaluate("state.history_length") == history
                select = page.locator(f"#ai-level-{ai_seat}").bounding_box()
                buttons = page.locator(".ai-toolbar-actions").bounding_box()
                assert select["width"] <= 132
                assert 0 <= buttons["x"] - select["x"] - select["width"] <= 16
                assert abs(buttons["y"] + buttons["height"] - select["y"] - select["height"]) <= 1
                page.locator("#ai-toolbar").screenshot(path=str(output / f"human-ai-controls-{ai_seat}.png"))
            report["checks"].append("human_ai_both_seats_use_bundled_best_profiles")
            report["checks"].append("live_strength_controls_follow_ai_seats_without_adding_moves")
            report["checks"].append("human_ai_both_seats_start_paused_and_wait_after_human_move")
            page.set_viewport_size({"width": 375, "height": 900})
            mobile = page.locator("#ai-toolbar").bounding_box()
            assert mobile["x"] >= 0 and mobile["x"] + mobile["width"] <= 375
            assert page.locator("#ai-level-1").bounding_box()["width"] <= 112
            page.locator("#ai-toolbar").screenshot(path=str(output / "human-ai-controls-mobile.png"))
            page.set_viewport_size({"width": 1440, "height": 1050})
            report["checks"].append("compact_strength_controls_sit_next_to_buttons_and_fit_mobile")
            page.locator("#new-game-button").click()
            assert page.locator("#new-game-dialog select[id^='ai-level-']").count() == 0
            page.locator("#new-game-dialog [data-close]").click()
            parallel = page.evaluate("""async()=> {
                let s=await Gemulator.getState();
                s=await Gemulator.request('/api/new-game',{method:'POST',body:JSON.stringify({revision:s.revision,
                  seed:42,controllers:['ai','ai'],ai_levels:['standard','standard']})});
                s=await Gemulator.request('/api/ai-step',{method:'POST',body:JSON.stringify({revision:s.revision})});
                return {stats:s.last_ai[0].stats,pool:Gemulator.parallel};
            }""")
            assert parallel["pool"]["target_workers"] == (parallel["pool"]["logical_cores"] * 3 + 3) // 4
            if parallel["pool"]["target_workers"] > 1:
                assert parallel["stats"]["parallel_workers"] == min(parallel["pool"]["target_workers"], parallel["stats"]["parallel_tasks"])
                assert not parallel["stats"]["parallel_fallback"]
                assert all(value > 0 for value in parallel["stats"]["worker_tasks"])
            report["parallel"] = parallel
            report["checks"].append("standard_search_uses_three_quarters_of_reported_logical_cores")
            page.evaluate("""async () => {
                let s=await Gemulator.getState();
                s=await Gemulator.request('/api/new-game',{method:'POST',body:JSON.stringify({revision:s.revision,
                  session_id:s.session_id,seed:203,controllers:['ai','ai'],ai_levels:['extreme','extreme']})});
                acceptState(s,{handoff:false});
                globalThis.pendingStep = playAIStep(false);
            }""")
            page.wait_for_function("async()=> (await Gemulator.getState()).ai_thinking")
            page.wait_for_function("Gemulator.parallel.target_workers===1 || Gemulator.parallel.busy_workers>0", timeout=90000)
            paused = page.evaluate("""async()=> {
                const s=await Gemulator.getState();
                const paused=await Gemulator.request('/api/ai-control',{method:'POST',body:JSON.stringify({
                  revision:s.revision,session_id:s.session_id,running:false})});
                await globalThis.pendingStep;
                return Gemulator.getState();
            }""")
            assert paused["history_length"] == 0 and not paused["ai_thinking"]
            assert page.evaluate("Gemulator.parallel.live_workers") == 0
            report["checks"].append("pause_terminates_extreme_worker_without_committing_partial_turn")
            page.locator("#ai-step-button").click()
            page.wait_for_function("async()=> (await Gemulator.getState()).ai_thinking")
            page.wait_for_function("Gemulator.parallel.target_workers===1 || Gemulator.parallel.busy_workers>0", timeout=90000)
            page.locator("#ai-level-0").select_option("fast")
            page.wait_for_function("!aiControlInFlight && !aiInFlight && state.history_length===1", timeout=90000)
            assert page.evaluate("state.last_ai[0].level") == "fast"
            assert not page.evaluate("state.ai_running")
            page.locator("#ai-level-0").select_option("standard")
            page.wait_for_function("!aiControlInFlight && state.ai_levels[0]==='standard'")
            saved = page.evaluate("async()=> Gemulator.exportSession()")
            assert saved["ai_decisions"]["1"]["level"] == "fast"
            page.reload()
            page.wait_for_function("typeof state!=='undefined' && state?.history_length===1 && state.ai_levels[0]==='standard'")
            assert page.locator("#ai-level-0").input_value() == "standard"
            assert page.evaluate("state.last_ai[0].level") == "fast"
            report["checks"].append("inflight_manual_strength_change_restarts_once_and_refresh_preserves_past_level")
            page.evaluate("""async () => {
                const s=await Gemulator.getState();
                acceptState(await Gemulator.request('/api/new-game',{method:'POST',body:JSON.stringify({
                  revision:s.revision,seed:203,controllers:['ai','ai'],ai_levels:['extreme','extreme']})}),{handoff:false});
            }""")
            page.locator("#ai-toggle-button").click()
            page.wait_for_function("async()=> (await Gemulator.getState()).ai_thinking")
            page.locator("#ai-level-0").select_option("fast")
            page.wait_for_function("!aiControlInFlight && state.history_length===1 && state.last_ai[0]?.level==='fast'", timeout=90000)
            assert page.evaluate("state.ai_running")
            page.locator("#ai-toggle-button").click()
            page.wait_for_function("!aiControlInFlight && !aiInFlight && !state.ai_running")
            assert page.evaluate("state.history_length") == 1
            report["checks"].append("inflight_autoplay_strength_change_keeps_running_without_committing_old_search")
            print("interactions passed", flush=True)
            full = page.evaluate("""async()=> {
                let s=await Gemulator.getState();
                s=await Gemulator.request('/api/new-game',{method:'POST',body:JSON.stringify({revision:s.revision,
                  session_id:s.session_id,seed:42,controllers:['ai','ai'],ai_levels:['fast','fast']})});
                acceptState(s,{handoff:false});
                let turns=0;
                while(s.phase!=='finished' && turns<180){
                  s=await Gemulator.request('/api/ai-step',{method:'POST',body:JSON.stringify({
                    revision:s.revision,session_id:s.session_id})});
                  turns++;
                }
                acceptState(s,{handoff:false});
                const saved=await Gemulator.exportSession();
                const trace=s.log.slice(1).map(entry=>({
                  action:entry.action,score:saved.ai_decisions[entry.step].score}));
                return {phase:s.phase,winners:s.winners,turns,history:s.history_length,
                  scores:s.players.map(p=>p.score),trace,log:s.log};
            }""")
            assert full["phase"] == "finished" and full["winners"]
            # JSON.stringify erases the distinction between 1.0 and 1; restore
            # the Python score type before comparing canonical trace digests.
            for entry in full["trace"]:
                entry["score"] = float(entry["score"])
            report["full_game"] = full
            report["full_game"]["trace_sha256"] = hashlib.sha256(json.dumps(full["trace"], sort_keys=True).encode("utf-8")).hexdigest()
            report["checks"].append("complete_real_rule_ai_selfplay_in_micropython")
            assert page.locator("#activity button").count() > 0
            page.screenshot(path=str(output / "static-table.png"), full_page=True)
            report["checks"].append("finished_game_log_step_navigation")
            assert not report["external_requests"] and not report["http_api_requests"]
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        (output / "static-acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"checks":report["checks"],"full_game_turns":report["full_game"]["turns"]},ensure_ascii=True),flush=True)


if __name__ == "__main__":
    main()
