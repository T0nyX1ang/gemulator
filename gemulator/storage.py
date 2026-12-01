"""Process-local game state with atomic actions and detached public snapshots."""

from .ai import (
    ANALYSIS_LEVEL,
    LEVELS,
    SearchStopped,
    analyze_position,
    choose_action,
    level_settings,
    public_position_key,
)
from .ai.params import player_params
from .compat import Event, Lock, OrderedDict, asdict, deepcopy, uuid4
from .compat import merge_maps as _merge_maps
from .engine import RuleError, apply_action, default_payment, new_game, snapshot


class StaleStateError(ValueError):
    pass


DEFAULT_CONTROLLERS = ("human", "ai")


class GameStore:
    def __init__(self, *, ai_params=None):
        self._default_ai_params = player_params(ai_params)
        self._ai_params = self._default_ai_params
        self._lock = Lock()
        self._game = new_game()
        self._session_id = uuid4().hex
        self._controllers = list(DEFAULT_CONTROLLERS)
        self._ai_levels = ["strong", "strong"]
        self._ai_running = False
        self._ai_job = None
        self._last_ai = [None, None]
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
        self._entries = [{"step": 0, "turn": 1, "player_id": None, "action": None,
                          "message": self._game["log"][0]["message"]}]
        self._ai_decisions = {}

    def _record(self, before, after, command, *, ai_decision=None):
        action = deepcopy({key: value for key, value in command.items()
                           if key in ("action", "player_id", "tokens", "card_id", "level", "noble_id", "payment", "return_tokens")})
        action["player_id"] = before["current_player"]
        if action["action"] == "buy" and action.get("payment") is None:
            action["payment"] = default_payment(before["players"][before["current_player"]], action["card_id"])
        self._entries.append({
            "step": len(self._history), "turn": before["turn"],
            "player_id": before["current_player"], "action": action,
            "message": "\n".join(entry["message"] for entry in after["log"][len(before["log"]):]),
        })
        self._history.append(self._board(after))
        if ai_decision is not None:
            self._ai_decisions[len(self._entries) - 1] = self._compact_decision(before["current_player"], ai_decision)
        # The last position may already be cached without a subsequent action.
        # A recorded return/noble also completes earlier operations in this turn.
        affected = set()
        for step in range(len(self._history) - 2, -1, -1):
            if self._history[step]["turn"] != before["turn"]:
                break
            affected.add(step)
        for key in list(self._analysis_cache):
            if key[0] in affected:
                del self._analysis_cache[key]
        if self._analysis_job is not None and self._analysis_job["key"][0] in affected:
            self._analysis_job["event"].set()
            self._analysis_job = None

    def _view(self, viewer=None, *, board=None, step=None):
        replaying = board is not None
        if replaying:
            viewer = board["current_player"] if viewer is None else viewer
        else:
            board, viewer = self._game, self._viewer(viewer)
        view = dict(snapshot(board, viewer), session_id=self._session_id,
                    controllers=self._controllers.copy(), ai_levels=self._ai_levels.copy(),
                    ai_params=[params.to_dict() for params in self._ai_params],
                    ai_level=self._ai_levels[board["current_player"]],
                    ai_running=False if replaying else self._ai_running,
                    ai_thinking=not replaying and self._ai_job is not None,
                    last_ai=[None, None] if replaying else deepcopy(self._last_ai),
                    log=deepcopy(self._entries[:step + 1] if replaying else self._entries),
                    history_length=len(self._history) - 1)
        if replaying:
            view["legal_actions"] = {"take": [], "buy": [], "reserve": [], "reserve_deck": [], "pass": False}
        return view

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
        if (game_id is not None and game_id != self._game["id"]) or (session_id is not None and session_id != self._session_id):
            raise StaleStateError("对局已经更换或服务已重启，请返回当前牌桌。")
        if type(step) is not int or not 0 <= step < len(self._history):
            raise RuleError("复盘操作序号不存在。")
        return dict(self._history[step], log=[])

    def replay(self, step=0, viewer=None, game_id=None, session_id=None):
        with self._lock:
            historical = self._history_board(step, game_id, session_id)
            return {"step": step, "total_steps": len(self._history) - 1,
                    "game_id": self._game["id"], "session_id": self._session_id,
                    "state": self._view(viewer, board=historical, step=step)}

    def _recent_positions(self, step):
        params = self._ai_params[self._history[step]["current_player"]]
        return [(board["current_player"], public_position_key(board))
                for board in self._history[max(0, step - params.recent_history_window + 1):step + 1]
                if board["phase"] == "action"][-params.recent_position_limit:]

    def _actual_operation(self, step):
        if step + 1 >= len(self._entries):
            return None
        through = step + 1
        before = self._history[step]
        while through + 1 < len(self._entries):
            board = self._history[through]
            if board["turn"] != before["turn"] or board["current_player"] != before["current_player"] or board["phase"] not in ("return_tokens", "choose_noble"):
                break
            through += 1
        after = self._history[through]
        return {"step": step + 1, "through_step": through,
                "action": deepcopy(self._entries[step + 1]["action"]),
                "followups": [deepcopy(self._entries[i]["action"]) for i in range(step + 2, through + 1)],
                "decision": self._decision(step + 1),
                "complete": after["phase"] == "finished" or after["current_player"] != before["current_player"]}

    def _decision_defaults(self, actor, level):
        policy = self._ai_params[actor]
        settings = level_settings(level, policy)
        return {"level": level, "budget_seconds": settings["seconds"], "params_id": policy.fingerprint,
                "search_scope": "all_actions" if settings["beam"] is None else "candidates", "private": False}

    def _compact_decision(self, actor, metadata):
        """Record measured values and overrides, deriving policy data on read."""
        result = deepcopy(metadata)
        level = result.get("level", self._ai_levels[actor])
        defaults = self._decision_defaults(actor, level)
        result.pop("params_id", None)
        for name in ("budget_seconds", "search_scope", "private"):
            if result.get(name) == defaults[name]:
                result.pop(name, None)
        if level == self._ai_levels[actor]:
            result.pop("level", None)
        if "candidate_actions" in result and result["candidate_actions"] == result.get("root_candidates"):
            result.pop("candidate_actions")
        for name in ("score", "depth", "samples", "elapsed_ms", "root_candidates"):
            if result.get(name) is None:
                result.pop(name, None)
        return result

    def _decision(self, step):
        metadata = self._ai_decisions.get(step)
        if metadata is None:
            return None
        actor = self._history[step - 1]["current_player"]
        level = metadata.get("level", self._ai_levels[actor])
        result = self._decision_defaults(actor, level)
        result.update({name: None for name in ("score", "depth", "samples", "elapsed_ms", "root_candidates")})
        result.update(deepcopy(metadata))
        result.setdefault("candidate_actions", result["root_candidates"])
        return result

    @staticmethod
    def _decision_metadata(decision, level, budget):
        stats = decision.stats
        return _merge_maps({'level': level, 'budget_seconds': budget, 'score': stats.get('value')}, {key: stats.get(key) for key in ('depth', 'samples', 'elapsed_ms', 'root_candidates', 'candidate_actions')}, {'search_scope': 'all_actions' if stats.get('full_width') else 'candidates', 'private': False})

    def cancel_analysis(self, step, viewer, game_id, session_id, level, request_id=None):
        with self._lock:
            self._history_board(step, game_id, session_id)
            job = self._analysis_job
            matches = job is not None and job["key"] == (step, viewer, level)
            if request_id is not None:
                # Remember cancellation even if it overtakes the GET request.
                self._analysis_cancelled[request_id] = True
                if len(self._analysis_cancelled) > 128:
                    del self._analysis_cancelled[next(iter(self._analysis_cancelled))]
                if matches:
                    job["requests"].discard(request_id)
                    matches = not job["requests"]
            if matches:
                self._analysis_job = None
                job["event"].set()
            return {"cancelled": matches}

    def begin_analysis(self, step=0, viewer=None, game_id=None, session_id=None, *, level=ANALYSIS_LEVEL, request_id=None):
        """Return the shared job, whether to join it, or an already cached result."""
        if not isinstance(level, str) or level not in LEVELS:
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
                return None, False, dict(deepcopy(self._analysis_cache[key]), cached=True)
            job = self._analysis_job
            follower = job is not None and job["key"] == key
            if follower:
                job["requests"].add(request_id)
            else:
                job = {"id": uuid4().hex, "key": key, "event": Event(), "result": None,
                       "game_id": self._game["id"], "session_id": self._session_id, "requests": {request_id},
                       "input": {"view": snapshot(historical, viewer), "level": level,
                                 "recent_positions": self._recent_positions(step),
                                 "actual_operation": self._actual_operation(step),
                                 "player_policies": self._ai_params,
                                 "params": self._ai_params[historical["current_player"]]}}
                self._analysis_job = job
            return job, follower, None

    def complete_analysis(self, identifier, result):
        with self._lock:
            job = self._analysis_job
            if job is None or job["id"] != identifier:
                raise StaleStateError("评分任务已取消，对局或复盘位置已更新。")
            result = dict(result, step=job["key"][0], game_id=job["game_id"], session_id=job["session_id"], cached=False)
            job["result"] = result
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
        if follower:
            job["event"].wait()
            with self._lock:
                if job["result"] is None or self._game["id"] != job["game_id"] or self._session_id != job["session_id"]:
                    raise StaleStateError("评分任务已更新，请重试当前局面的评估。")
                return dict(deepcopy(job['result']), cached=True)

        def cancelled():
            with self._lock:
                return self._analysis_job is not job

        try:
            result = analyze_position(cancelled=cancelled, **job["input"])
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

    def reset(self, names, revision, seed=None, session_id=None, *, controllers=None, ai_level="strong", ai_levels=None, ai_params=None):
        policies = self._default_ai_params if ai_params is None else player_params(ai_params)
        with self._lock:
            self._check_revision(revision, session_id)
            self._game = new_game(names, seed=seed, revision=self._game["revision"] + 1)
            self._controllers = list(DEFAULT_CONTROLLERS if controllers is None else controllers)
            self._ai_levels = list(ai_levels) if ai_levels is not None else [ai_level, ai_level]
            self._ai_params = policies
            self._ai_running = False
            self._ai_job = None
            self._last_ai = [None, None]
            self._start_history()
            return self._view()

    def ai_control(self, revision, running=None, session_id=None, *, ai_levels=None):
        with self._lock:
            self._check_revision(revision, session_id)
            if "ai" not in self._controllers:
                raise RuleError("当前对局没有 AI 玩家。")
            changed = ai_levels is not None and list(ai_levels) != self._ai_levels
            if not changed and running is None:
                return self._view()
            if changed:
                # Compact records derive omitted levels from the game header.
                # Rebase those defaults without changing past decision metadata.
                decisions = {step: self._decision(step) for step in self._ai_decisions}
                self._ai_levels = list(ai_levels)
                self._ai_decisions = {
                    step: self._compact_decision(self._history[step - 1]["current_player"], metadata)
                    for step, metadata in decisions.items()}
            if running is not None:
                self._ai_running = running
            self._ai_job = None
            self._game["revision"] += 1
            return self._view()

    def begin_ai_step(self, revision, session_id=None, automatic=False):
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
            job = {"id": uuid4().hex}
            self._ai_job = job
            work = deepcopy(self._game)
            turn = work["turn"]
            level = self._ai_levels[actor]
            params = self._ai_params[actor]
            budget = level_settings(level, params)["seconds"]
            recent_positions = self._recent_positions(len(self._history) - 1)

            job.update({"revision": revision, "session_id": session_id, "work": work,
                        "turn": turn, "actor": actor, "level": level, "params": params,
                        "budget": budget, "recent_positions": recent_positions})
        return job

    @staticmethod
    def calculate_ai_step(job, cancelled=lambda: False):
        work, actor = job["work"], job["actor"]
        level, params, budget = job["level"], job["params"], job["budget"]
        recent_positions = job["recent_positions"]
        decision = choose_action(snapshot(work, actor), level, cancelled=cancelled, recent_positions=recent_positions, params=params)
        before = work
        command = {key: value for key, value in decision.action.items() if key != "followups"}
        work = apply_action(work, command)
        transitions = [(before, work, command, GameStore._decision_metadata(decision, level, budget))]
        followups = []
        planned = iter(decision.action.get("followups", ()))
        while work["current_player"] == actor and work["phase"] in ("return_tokens", "choose_noble"):
            if cancelled():
                raise StaleStateError("AI 思考已取消，当前对局已更新。")
            command = next(planned, None)
            if command is None:
                followup = choose_action(snapshot(work, actor), level, cancelled=cancelled, params=params)
                command = {key: value for key, value in followup.action.items() if key != "followups"}
                planned = iter(followup.action.get("followups", ()))
                metadata = GameStore._decision_metadata(followup, level, budget)
                decision.stats["nodes"] += followup.stats["nodes"]
                decision.stats["elapsed_ms"] += followup.stats["elapsed_ms"]
            else:
                metadata = dict(GameStore._decision_metadata(decision, level, budget), score=None, evaluation_source='turn_plan')
            before = work
            work = apply_action(work, command)
            transitions.append((before, work, command, metadata))
            followups.append(command)
        return decision, transitions, followups, work

    def complete_ai_step(self, job, calculation):
        decision, transitions, followups, work = calculation
        actor, turn, level = job["actor"], job["turn"], job["level"]
        revision, session_id = job["revision"], job["session_id"]
        with self._lock:
            if self._ai_job is not job:
                raise StaleStateError("AI 思考已取消，当前对局已更新。")
            self._check_revision(revision, session_id)
            for before, after, command, metadata in transitions:
                self._record(before, after, command, ai_decision=metadata)
            self._game = work
            self._last_ai[actor] = dict(asdict(decision), followups=followups, turn=turn, level=level)
            self._ai_job = None
            return self._view()

    def ai_step(self, revision, session_id=None, automatic=False):
        job = self.begin_ai_step(revision, session_id, automatic)

        def cancelled():
            with self._lock:
                return self._ai_job is not job

        try:
            return self.complete_ai_step(job, self.calculate_ai_step(job, cancelled))
        except SearchStopped:
            raise StaleStateError("AI 思考已取消，当前对局已更新。") from None
        finally:
            with self._lock:
                if self._ai_job is job:
                    self._ai_job = None
