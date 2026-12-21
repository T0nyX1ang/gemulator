"""Process-local game state with atomic actions and detached public snapshots."""

from gemulator.ai import (
    ANALYSIS_LEVEL,
    SIMULATIONS,
    SearchStopped,
    analyze_position,
    choose_action,
)
from gemulator.ai.checkmate.analysis import ENDGAME_SCORE
from gemulator.ai.runtime import explain_action
from gemulator.catalog import CARDS, NOBLES
from gemulator.compat import Event, Lock, OrderedDict, deepcopy, merge_maps, uuid4
from gemulator.engine import (
    RuleError,
    affordable,
    apply_action,
    bonuses,
    default_payment,
    new_game,
    result_message,
    score,
    snapshot,
)
from gemulator.rules import describe, public_view, reservation_parts, reserve_needs_return, turn_steps


class StaleStateError(ValueError):
    pass


DEFAULT_CONTROLLERS = ("human", "ai")


def _public_effects(before, after, action):
    """Compare public resources against cards already visible before the turn."""
    actor = before["current_player"]
    old, new = before["players"][actor], after["players"][actor]
    market = [cid for row in before["market"].values() for cid in row]
    effects = []
    target = action.get("card_id")
    if target in market and affordable(before["players"][1 - actor], target):
        effects.append(f"对手原本买得起 {target}，现在已无法从市场购买")
    previous_score, current_score = score(old), score(new)
    if current_score != previous_score:
        effects.append(f"声望从 {previous_score} 升至 {current_score}")
    for nid in new["nobles"][len(old["nobles"]) :]:
        effects.append(NOBLES[nid]["name"] + " 来访")
    if action["action"] == "buy" and after["phase"] == "action":
        color = CARDS[target]["bonus"]
        owned = bonuses(new)
        gaps = []
        for nid in after["nobles"]:
            requirements = NOBLES[nid]["requirements"]
            if owned[color] <= requirements[color]:
                missing = sum(max(0, count - owned[c]) for c, count in requirements.items())
                gaps.append((missing, NOBLES[nid]["name"]))
        if gaps:
            gap, name = min(gaps)
            effects.append(f"距 {name} 还差 {gap} 个永久加成" if gap else f"已满足 {name} 的来访条件")
    if after["phase"] == "action":
        unlocked, closer = [], []
        for cid in market + old["public_reserved"]:
            if cid == target and action["action"] == "buy":
                continue
            # Default payment's gold cost is the shortfall before spending any gold.
            was = default_payment(old, cid)["gold"] - old["tokens"]["gold"]
            now = default_payment(new, cid)["gold"] - new["tokens"]["gold"]
            if was > 0 and now <= 0:
                unlocked.append(cid)
            elif 0 < now < was:
                closer.append((now, -CARDS[cid]["points"], cid, was))
        if unlocked:
            unlocked.sort(key=lambda cid: -CARDS[cid]["points"])
            cards = "、".join(unlocked[:3])
            more = f" 等 {len(unlocked)} 张牌" if len(unlocked) > 3 else ""
            effects.append(f"新增可购 {cards}{more}")
        elif closer:
            now, _, cid, was = min(closer)
            effects.append(f"购买 {cid} 的缺口从 {was} 枚降至 {now} 枚")
    return effects


class GameStore:
    def __init__(self, *, model=None):
        self._model = model
        self._lock = Lock()
        self._game = new_game()
        self._session_id = uuid4().hex
        self._controllers = list(DEFAULT_CONTROLLERS)
        self._ai_levels = ["strong", "strong"]
        self._ai_running = False
        self._ai_job = None
        self._last_ai = {}
        self._start_history()

    def _viewer(self, viewer=None):
        if viewer is None:
            humans = [i for i, controller in enumerate(self._controllers) if controller == "human"]
            viewer = humans[0] if len(humans) == 1 else self._game["current_player"]
        return viewer

    @staticmethod
    def _board(game):
        # Store each board once; duplicating a growing log would use quadratic space.
        return deepcopy({key: value for key, value in game.items() if key != "log"})

    def _start_history(self):
        previous = getattr(self, "_analysis_job", None)
        if previous is not None:
            previous["event"].set()
        self._analysis_job = None
        self._analysis_cache = OrderedDict()
        self._analysis_cancelled = OrderedDict()
        self._history = [self._board(self._game)]
        self._entries = [{"step": 0, "turn": 1, "player_id": None, "action": None, "message": self._game["log"][0]["message"]}]
        self._turn_ends = [0]

    def _record(self, before, after, command):
        action = deepcopy(
            {
                key: value
                for key, value in command.items()
                if key in ("action", "player_id", "tokens", "card_id", "level", "noble_id", "payment", "return_tokens")
            }
        )
        action["player_id"] = before["current_player"]
        if action["action"] == "buy" and action.get("payment") is None:
            action["payment"] = default_payment(before["players"][before["current_player"]], action["card_id"])
        self._entries.append(
            {
                "step": len(self._history),
                "turn": before["turn"],
                "player_id": before["current_player"],
                "action": action,
                "message": "\n".join(
                    entry["message"] for entry in after["log"][len(before["log"]) :] if entry["player_id"] is not None
                ),
            }
        )
        self._history.append(self._board(after))
        raw_step = len(self._entries) - 1
        previous = self._entries[raw_step - 1]
        if (
            before["phase"] in ("return_tokens", "choose_noble")
            and previous["turn"] == before["turn"]
            and previous["player_id"] == action["player_id"]
        ):
            self._turn_ends[-1] = raw_step
        else:
            self._turn_ends.append(raw_step)
        # The last position may already be cached without a subsequent action.
        # A recorded return/noble also completes earlier operations in this turn.
        affected = (len(self._turn_ends) - 2, len(self._turn_ends) - 1)
        for key in list(self._analysis_cache):
            if key[0] in affected:
                del self._analysis_cache[key]
        if self._analysis_job is not None and self._analysis_job["key"][0] in affected:
            self._analysis_job["event"].set()
            self._analysis_job = None

    def _display_entry(self, step):
        first, end = self._turn_ends[step - 1] + 1, self._turn_ends[step]
        initial = self._entries[first]
        action = initial["action"]
        messages = [initial["message"]]
        followups = []
        for entry in self._entries[first + 1 : end + 1]:
            followup = entry["action"]
            if followup["action"] == "return_tokens" and action["action"] in ("reserve", "take"):
                action = dict(action, return_tokens=followup["tokens"])
                messages[0] = describe(action, self._history[first - 1])
                _, _, extra = entry["message"].partition("\n")
                if extra:
                    messages.append(extra)
            else:
                followups.append(followup)
                messages.append(entry["message"])
        if followups:
            action = dict(action, followups=followups)
        result = dict(initial, step=step, action=action, message="\n".join(messages))
        if action["action"] == "reserve" and action.get("return_tokens"):
            before = self._history[first - 1]
            opening, reply = reservation_parts(action)
            result["parts"] = [describe(opening, before), describe(reply, before)] + result["message"].split("\n")[1:]
        return result

    def _view(self, viewer=None, *, board=None, step=None):
        last = len(self._turn_ends) - 1
        if board is not None:
            if step is None:
                raise ValueError("A replay board requires a replay step.")
            viewer = board["current_player"] if viewer is None else viewer
            through = step
            replaying = True
        else:
            board, viewer = self._game, self._viewer(viewer)
            through = last
            replaying = False
        log = [self._entries[0]] + [self._display_entry(i) for i in range(1, through + 1)]
        view = snapshot(board, viewer)
        if board["phase"] == "finished":
            view["result_message"] = result_message(board)
        if replaying:
            view["legal_actions"] = {"take": [], "buy": [], "reserve": [], "reserve_deck": [], "pass": False}
        return merge_maps(
            view,
            {
                "session_id": self._session_id,
                "controllers": self._controllers.copy(),
                "ai_levels": self._ai_levels.copy(),
                "ai_level": self._ai_levels[board["current_player"]],
                "ai_running": not replaying and self._ai_running,
                "ai_thinking": not replaying and self._ai_job is not None,
                "last_ai": [None, None] if replaying else [deepcopy(self._last_ai.get(seat)) for seat in (0, 1)],
                "log": deepcopy(log),
                "history_length": last,
            },
        )

    def _check_revision(self, revision, session_id=None):
        if revision != self._game["revision"] or (session_id is not None and session_id != self._session_id):
            raise StaleStateError("局面已经更新或服务已重启。请刷新后重新选择行动。")

    def read(self, viewer=None):
        with self._lock:
            return self._view(viewer)

    def cancel_pending(self):
        """Stop search work when its HTTP server closes, preserving the game."""
        with self._lock:
            self._ai_running = False
            self._ai_job = None
            if self._analysis_job is not None:
                self._analysis_job["event"].set()
                self._analysis_job = None

    def _history_board(self, step, game_id, session_id):
        if (game_id is not None and game_id != self._game["id"]) or (
            session_id is not None and session_id != self._session_id
        ):
            raise StaleStateError("对局已经更换或服务已重启，请返回当前牌桌。")
        if type(step) is not int or not 0 <= step < len(self._turn_ends):
            raise RuleError("复盘操作序号不存在。")
        return dict(self._history[self._turn_ends[step]], log=[])

    def _reservation_return_board(self, first):
        before = self._history[first - 1]
        opening = self._entries[first]["action"]
        if opening["action"] != "reserve" or not reserve_needs_return(before):
            return None
        if "return_tokens" not in opening:
            return dict(self._history[first], log=[])
        draw, _ = reservation_parts(opening)
        return apply_action(dict(before, log=[]), draw, record_log=False)

    def replay(self, step=0, viewer=None, game_id=None, session_id=None, *, stage=None):
        with self._lock:
            historical = self._history_board(step, game_id, session_id)
            if stage == "return":
                first = self._turn_ends[step - 1] + 1 if step else 0
                pending = self._reservation_return_board(first) if first else None
                if pending is None:
                    raise RuleError("此操作没有预留后的退币阶段。")
                historical = pending
            view = self._view(viewer, board=historical, step=step)
            result = {
                "step": step,
                "total_steps": len(self._turn_ends) - 1,
                "game_id": self._game["id"],
                "session_id": self._session_id,
                "state": view,
            }
            if stage == "return":
                entry = self._entries[first]
                opening = entry["action"]
                opening = {key: value for key, value in opening.items() if key != "return_tokens"}
                view["log"][-1] = dict(entry, step=step, action=opening, message=describe(opening, self._history[first - 1]))
                result["stage"] = stage
            return result

    def _actual_operation(self, step, viewer=None):
        if step + 1 >= len(self._turn_ends):
            return None
        first, through = self._turn_ends[step] + 1, self._turn_ends[step + 1]
        before = self._history[first - 1]
        after = self._history[through]
        actual = {
            "step": step + 1,
            "through_step": step + 1,
            "action": deepcopy(self._entries[first]["action"]),
            "followups": [deepcopy(self._entries[i]["action"]) for i in range(first + 1, through + 1)],
            "complete": after["phase"] == "finished" or after["current_player"] != before["current_player"],
        }
        if viewer is not None and actual["complete"]:
            pending = self._reservation_return_board(first)
            if pending is not None:
                view = snapshot(pending, viewer)
                actual["return_view"] = view if viewer == before["current_player"] else public_view(view)
        return actual

    def _previous_turn(self, step, current, level):
        if not step or current["phase"] != "action":
            return None
        before = self._history[self._turn_ends[step - 1]]
        actor = before["current_player"]
        if actor == current["current_player"] or (
            not before["final_round"] and score(before["players"][actor]) < ENDGAME_SCORE
        ):
            return None
        actual = self._actual_operation(step - 1)
        if not actual or not actual["complete"]:
            return None
        previous = {"actor": actor}
        if actual["action"]["action"] == "reserve" and reserve_needs_return(before):
            previous["after_return"] = snapshot(current, actor)

        # Only a strict replay proof of the recorded move carries over. Never
        # use the live AI verdict, an example line or a different winning move.
        for strength in SIMULATIONS:
            cached = self._analysis_cache.get((step - 1, actor, strength))
            played = cached.get("actual_operation") if cached else None
            if not played:
                continue
            if played.get("forced_win"):
                previous["depth"] = played["checkmate_depth"]
                return previous
            reservation_depth = played.get("checkmate", {}).get("reservation_depth")
            if reservation_depth and "after_return" in previous:
                previous["depth"] = reservation_depth
                return previous
        if (step - 1, actor, level) in self._analysis_cache:
            return None
        # Direct jumps and imported games have no preceding analysis cached.
        previous.update(view=snapshot(dict(before, log=[]), actor), operation=actual)
        return previous

    def _recent_decision(self, step, level, stats, previous):
        entry = self._display_entry(step)
        action = entry["action"]
        if previous is not None:
            level = previous["level"]
            combined = stats.copy()
            for key in ("nodes", "simulations", "elapsed_ms"):
                value = previous["stats"].get(key)
                if type(value) is int:
                    prior = combined.get(key)
                    combined[key] = (prior if type(prior) is int else 0) + value
            stats = combined
        first = self._turn_ends[step - 1] + 1
        before = self._history[first - 1]
        context = {
            "defense": stats.get("defense"),
            "forced_win": stats.get("forced_win") is True,
            "checkmate_depth": stats.get("checkmate_depth"),
            "conditional_checkmate": stats.get("conditional_checkmate") is True,
        }
        result = {
            "action": action,
            "explanation": explain_action(action, before, **context),
            "effects": _public_effects(before, self._game, action),
            "turn": self._entries[first]["turn"],
            "level": level,
            "stats": stats,
        }
        parts = entry.get("parts")
        if isinstance(parts, list):
            _, reply = reservation_parts(action)
            result["parts"] = [parts[0], explain_action(reply, self._history[first - 1], **context)] + parts[2:]
        return result

    def cancel_analysis(self, step, viewer, game_id, session_id, level, request_id=None):
        with self._lock:
            self._history_board(step, game_id, session_id)
            job = self._analysis_job
            if request_id is not None:
                # Remember cancellation even if it overtakes the GET request.
                self._analysis_cancelled[request_id] = True
                if len(self._analysis_cancelled) > 128:
                    del self._analysis_cancelled[next(iter(self._analysis_cancelled))]
            if job is None or job["key"] != (step, viewer, level):
                return {"cancelled": False}
            if request_id is not None:
                job["requests"].discard(request_id)
                if job["requests"]:
                    return {"cancelled": False}
            self._analysis_job = None
            job["event"].set()
            return {"cancelled": True}

    def begin_analysis(self, step=0, viewer=None, game_id=None, session_id=None, *, level=ANALYSIS_LEVEL, request_id=None):
        """Return the shared job, whether to join it, or an already cached result."""
        if not isinstance(level, str) or level not in SIMULATIONS:
            raise RuleError("未知的 AI 思考级别。")
        with self._lock:
            historical = self._history_board(step, game_id, session_id)
            if request_id is not None and request_id in self._analysis_cancelled:
                raise StaleStateError("评分请求已取消。")
            viewer = historical["current_player"] if viewer is None else viewer
            key = (step, viewer, level)
            previous = self._analysis_job
            if previous is not None and previous["key"] != key:
                self._analysis_job = None
                previous["event"].set()
            if key in self._analysis_cache:
                self._analysis_cache[key] = self._analysis_cache.pop(key)
                return None, False, merge_maps(deepcopy(self._analysis_cache[key]), {"cached": True})
            job = self._analysis_job
            if job is not None and job["key"] == key:
                job["requests"].add(request_id)
                return job, True, None
            job = {
                "id": uuid4().hex,
                "key": key,
                "event": Event(),
                "result": None,
                "game_id": self._game["id"],
                "session_id": self._session_id,
                "requests": {request_id},
                "input": {
                    "view": snapshot(historical, viewer),
                    "level": level,
                    "actual_operation": self._actual_operation(step, viewer),
                    "previous_turn": self._previous_turn(step, historical, level),
                },
            }
            self._analysis_job = job
            return job, False, None

    def complete_analysis(self, identifier, result):
        with self._lock:
            job = self._analysis_job
            if job is None or job["id"] != identifier:
                raise StaleStateError("评分任务已取消，对局或复盘位置已更新。")
            result = merge_maps(
                result,
                {"step": job["key"][0], "game_id": job["game_id"], "session_id": job["session_id"], "cached": False},
            )
            job["result"] = result
            # A direct jump may have timed out before the recorded move was
            # proved. Discard estimates for that reply in either seat or level.
            played = result.get("actual_operation")
            if played and (played.get("forced_win") or played.get("checkmate", {}).get("reservation_depth")):
                for key in list(self._analysis_cache):
                    if key[0] == played["step"] and self._analysis_cache[key]["win_rate"]["method"] == "mcts":
                        del self._analysis_cache[key]
            self._analysis_cache[job["key"]] = result
            if len(self._analysis_cache) > 128:
                del self._analysis_cache[next(iter(self._analysis_cache))]
            self._analysis_job = None
            job["event"].set()
            return deepcopy(result)

    def analysis(self, step=0, viewer=None, game_id=None, session_id=None, *, level=ANALYSIS_LEVEL, request_id=None):
        job, follower, cached = self.begin_analysis(step, viewer, game_id, session_id, level=level, request_id=request_id)
        if cached is not None:
            return cached
        if job is None:
            raise RuntimeError("Replay analysis did not provide a job or cached result.")
        if follower:
            job["event"].wait()
            with self._lock:
                if job["result"] is None or self._game["id"] != job["game_id"] or self._session_id != job["session_id"]:
                    raise StaleStateError("评分任务已更新，请重试当前局面的评估。")
                return merge_maps(deepcopy(job["result"]), {"cached": True})

        def cancelled():
            with self._lock:
                return self._analysis_job is not job

        try:
            result = analyze_position(model=self._model, cancelled=cancelled, **job["input"])
            return self.complete_analysis(job["id"], result)
        except SearchStopped:
            raise StaleStateError("评分任务已取消，请重试当前局面的评估。") from None
        finally:
            with self._lock:
                if self._analysis_job is job:
                    self._analysis_job = None
                job["event"].set()

    def action(self, command):
        with self._lock:
            self._check_revision(command["revision"], command.get("session_id"))
            if self._controllers[self._game["current_player"]] == "ai":
                raise RuleError("当前由 AI 控制，请使用 AI 行动接口。")
            after = apply_action(self._game, command)
            self._record(self._game, after, command)
            self._game = after
            return self._view()

    def reset(self, names, revision, seed=None, session_id=None, *, controllers=None, ai_level="strong", ai_levels=None):
        with self._lock:
            self._check_revision(revision, session_id)
            self._game = new_game(names, seed=seed, revision=self._game["revision"] + 1)
            self._controllers = list(DEFAULT_CONTROLLERS if controllers is None else controllers)
            self._ai_levels = list(ai_levels) if ai_levels is not None else [ai_level, ai_level]
            self._ai_running = False
            self._ai_job = None
            self._last_ai = {}
            self._start_history()
            return self._view()

    def ai_control(self, revision, running=None, session_id=None, *, ai_levels=None):
        with self._lock:
            self._check_revision(revision, session_id)
            if "ai" not in self._controllers:
                raise RuleError("当前对局没有 AI 玩家。")
            levels = self._ai_levels if ai_levels is None else list(ai_levels)
            if levels == self._ai_levels and running is None:
                return self._view()
            self._ai_levels = levels
            if running is not None:
                self._ai_running = running
            self._ai_job = None
            self._game["revision"] += 1
            return self._view()

    def begin_ai_step(self, revision, session_id=None, automatic=False, *, ignore_defender_blind=False):
        with self._lock:
            self._check_revision(revision, session_id)
            if self._game["phase"] == "finished":
                raise RuleError("对局已经结束。")
            actor = self._game["current_player"]
            if self._controllers[actor] != "ai":
                raise RuleError("当前回合由人类玩家控制。")
            if automatic and not self._ai_running:
                raise StaleStateError("AI 自动对局已暂停。")
            if self._ai_job is not None:
                raise StaleStateError("AI 已经在思考这一回合。")
            level = self._ai_levels[actor]
            job = {
                "id": uuid4().hex,
                "revision": revision,
                "session_id": session_id,
                "view": snapshot(self._game, actor),
                "level": level,
                "ignore_defender_blind": ignore_defender_blind,
            }
            self._ai_job = job
            return job

    def complete_ai_step(self, job, decision):
        actor, level = job["view"]["current_player"], job["level"]
        revision, session_id = job["revision"], job["session_id"]
        with self._lock:
            if self._ai_job is not job:
                raise StaleStateError("AI 思考已取消，当前对局已更新。")
            self._check_revision(revision, session_id)
            # Validate the full plan before committing any part to the record.
            transitions = list(turn_steps(self._game, decision.action))
            stats = decision.stats
            keys = (
                "simulations",
                "samples",
                "nodes",
                "elapsed_ms",
                "root_candidates",
                "backend",
                "defense",
                "forced_win",
                "checkmate_depth",
                "conditional_checkmate",
                "mcts_score",
            )
            summary = {key: stats[key] for key in keys if key in stats}
            summary.update(method=stats.get("method", "mcts"), value=stats.get("value"))
            continuing = self._game["phase"] in ("return_tokens", "choose_noble")
            previous = self._last_ai.get(actor) if continuing else None
            for before, after, command in transitions:
                self._record(before, after, command)
            self._game = transitions[-1][1]
            self._last_ai[actor] = self._recent_decision(len(self._turn_ends) - 1, level, summary, previous)
            self._ai_job = None
            return self._view()

    def ai_step(self, revision, session_id=None, automatic=False, *, ignore_defender_blind=False):
        job = self.begin_ai_step(revision, session_id, automatic, ignore_defender_blind=ignore_defender_blind)

        def cancelled():
            with self._lock:
                return self._ai_job is not job

        try:
            decision = choose_action(
                job["view"],
                job["level"],
                model=self._model,
                cancelled=cancelled,
                ignore_defender_blind=ignore_defender_blind,
            )
            state = self.complete_ai_step(job, decision)
            if decision.action["action"] == "reserve" and state["phase"] == "return_tokens":
                return self.ai_step(
                    state["revision"], state["session_id"], automatic, ignore_defender_blind=ignore_defender_blind
                )
            return state
        except SearchStopped:
            raise StaleStateError("AI 思考已取消，当前对局已更新。") from None
        finally:
            with self._lock:
                if self._ai_job is job:
                    self._ai_job = None
