"""Shared game API for HTTP and browser workers, without transport dependencies."""

from gemulator.ai import ANALYSIS_LEVEL, SIMULATIONS, Decision
from gemulator.catalog import CARDS, NOBLES, TOKEN_COLORS
from gemulator.compat import deepcopy, uuid4
from gemulator.engine import (
    DEFAULT_NAMES,
    TARGET_SCORE,
    RuleError,
    apply_action,
    eligible_nobles,
    normalize_player_names,
    score,
)
from gemulator.rules import operation_fields
from gemulator.storage import DEFAULT_CONTROLLERS, GameStore, StaleStateError

ACTIONS = {"take", "buy", "reserve", "return_tokens", "choose_noble", "pass"}
RECORD_SCHEMA = "gemulator-record-3"
_AI_LEVEL_OPTIONS = "、".join(SIMULATIONS)
# Leave room for replay and search increments in four-byte turns and browser revisions.
_MAX_SAVED_COUNTER = (1 << 31) - 1
_METHODS = {
    "/api/state": "GET",
    "/api/replay": "GET",
    "/api/replay-analysis": "GET",
    "/api/actions": "POST",
    "/api/new-game": "POST",
    "/api/ai-step": "POST",
    "/api/ai-control": "POST",
    "/api/replay-analysis-cancel": "POST",
    "/api/record/export": "GET",
    "/api/record/import": "POST",
}


class RequestError(ValueError):
    def __init__(self, detail, status=422):
        super().__init__(detail)
        self.status = status


API_ERRORS = (RequestError, RuleError, StaleStateError)


def error_response(error):
    status = error.status if isinstance(error, RequestError) else 400 if isinstance(error, RuleError) else 409
    return status, {"detail": str(error)}


def _fields(body, allowed, required):
    if not isinstance(body, dict):
        raise RequestError("请求内容必须是 JSON 对象。")
    if set(body) - allowed:
        raise RequestError("请求包含未知字段。")
    if required - set(body):
        raise RequestError("请求缺少必需字段。")
    return body


def _integer(value, name, minimum=None, maximum=None):
    if type(value) is not int:
        raise RequestError(f"{name} 必须是整数。")
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise RequestError(f"{name} 超出允许的范围。")


def _session(body):
    if body.get("session_id") is not None and not isinstance(body["session_id"], str):
        raise RequestError("session_id 必须是字符串。")


def validate_action(body):
    _fields(
        body,
        {
            "action",
            "player_id",
            "revision",
            "tokens",
            "card_id",
            "level",
            "noble_id",
            "payment",
            "session_id",
            "return_tokens",
        },
        {"action", "player_id", "revision"},
    )
    if not isinstance(body["action"], str) or body["action"] not in ACTIONS:
        raise RequestError("未知的行动类型。")
    _integer(body["player_id"], "player_id", 0, 1)
    _integer(body["revision"], "revision", 1)
    _session(body)
    for key in ("card_id", "noble_id"):
        if body.get(key) is not None and not isinstance(body[key], str):
            raise RequestError(f"{key} 必须是字符串。")
    if body.get("level") is not None:
        _integer(body["level"], "level", 1, 3)
    for key in ("tokens", "payment", "return_tokens"):
        amounts = body.get(key)
        if amounts is not None and (
            not isinstance(amounts, dict) or any(type(count) is not int for count in amounts.values())
        ):
            raise RequestError(f"{key} 必须是颜色到整数数量的映射。")
    command = operation_fields(body)
    command["revision"] = body["revision"]
    if body.get("session_id") is not None:
        command["session_id"] = body["session_id"]
    # Preserve the engine's validation of an expressly forbidden repayment.
    if body.get("return_tokens") is not None:
        command["return_tokens"] = body["return_tokens"]
    return command


def _ai_levels(levels):
    if (
        not isinstance(levels, list)
        or len(levels) != 2
        or any(not isinstance(item, str) or item not in SIMULATIONS for item in levels)
    ):
        raise RequestError(f"ai_levels 须按先手、后手提供两个档位，可选值为 {_AI_LEVEL_OPTIONS}。")
    return levels


def _controllers(controllers):
    if not isinstance(controllers, list) or len(controllers) != 2 or any(c not in ("human", "ai") for c in controllers):
        raise RequestError("controllers 必须是两个 human 或 ai 组成的列表。")
    return controllers


def validate_new_game(body):
    _fields(body, {"revision", "names", "seed", "session_id", "controllers", "ai_level", "ai_levels"}, {"revision"})
    _integer(body["revision"], "revision", 1)
    _session(body)
    try:
        names = normalize_player_names(body.get("names", DEFAULT_NAMES))
    except RuleError as error:
        raise RequestError(str(error)) from None
    if body.get("seed") is not None:
        _integer(body["seed"], "seed")
    controllers = _controllers(body.get("controllers", list(DEFAULT_CONTROLLERS)))
    level = body.get("ai_level", "strong")
    if not isinstance(level, str) or level not in SIMULATIONS:
        raise RequestError(f"ai_level 的可选值为 {_AI_LEVEL_OPTIONS}。")
    levels = _ai_levels(body.get("ai_levels", [level, level]))
    return dict(body, names=names, controllers=controllers, ai_level=level, ai_levels=levels)


def validate_ai_command(body, control=False):
    allowed = {"revision", "session_id"} | ({"running", "ai_levels"} if control else {"automatic"})
    _fields(body, allowed, {"revision"})
    if control and not {"running", "ai_levels"}.intersection(body):
        raise RequestError("请提供 running 或 ai_levels。")
    _integer(body["revision"], "revision", 1)
    _session(body)
    key = "running" if control else "automatic"
    if key in body and type(body[key]) is not bool:
        raise RequestError(f"{key} 必须是布尔值。")
    if control and "ai_levels" in body:
        _ai_levels(body["ai_levels"])
    return body


def validate_analysis_cancel(body):
    fields = {"step", "viewer", "game_id", "session_id", "level"}
    body = _fields(body, fields | {"request_id"}, fields)
    _integer(body["step"], "step", 0)
    _integer(body["viewer"], "viewer", 0, 1)
    for key in ("game_id", "session_id"):
        if not isinstance(body[key], str) or not body[key]:
            raise RequestError(f"{key} 必须是非空字符串。")
    if not isinstance(body["level"], str) or body["level"] not in SIMULATIONS:
        raise RequestError(f"level 的可选值为 {_AI_LEVEL_OPTIONS}。")
    if "request_id" in body and (not isinstance(body["request_id"], str) or not 1 <= len(body["request_id"]) <= 100):
        raise RequestError("request_id 须为 1 至 100 个字符的字符串。")
    return body


def _single(query, key, default=None):
    values = query.get(key)
    if values is None:
        return default
    if not isinstance(values, list) or len(values) != 1:
        raise RequestError(f"{key} 必须是单个参数。")
    return values[0]


def _viewer(query):
    value = _single(query, "viewer")
    if value is not None and value not in ("0", "1"):
        raise RequestError("viewer 必须为 0 或 1。")
    return None if value is None else int(value)


def validate_position(query, analysis=False):
    allowed = {"step", "viewer", "game_id", "session_id"}
    if analysis:
        allowed.update(("level", "request_id", "mode"))
    else:
        allowed.add("stage")
    if set(query) - allowed:
        raise RequestError("请求包含未知参数。")
    step = _single(query, "step", "0")
    if not isinstance(step, str) or not 1 <= len(step) <= 9 or not all("0" <= char <= "9" for char in step):
        raise RequestError("step 必须为非负整数。")
    arguments = {"step": int(step), "viewer": _viewer(query)}
    if not analysis:
        stage = _single(query, "stage")
        if stage is not None:
            if stage != "return":
                raise RequestError("stage 仅支持 return。")
            arguments["stage"] = stage
    for key in ("game_id", "session_id"):
        if key in query:
            value = _single(query, key)
            if not isinstance(value, str) or not value:
                raise RequestError(f"{key} 必须是单个非空字符串。")
            arguments[key] = value
    if analysis:
        level = _single(query, "level", ANALYSIS_LEVEL)
        if not isinstance(level, str) or level not in SIMULATIONS:
            raise RequestError(f"level 的可选值为 {_AI_LEVEL_OPTIONS}。")
        arguments["level"] = level
        mode = _single(query, "mode", "actions")
        if mode != "actions":
            raise RequestError("mode 仅支持 actions。")
        if "request_id" in query:
            value = _single(query, "request_id")
            if not isinstance(value, str) or not 1 <= len(value) <= 100:
                raise RequestError("request_id 须为 1 至 100 个字符的字符串。")
            arguments["request_id"] = value
    return arguments


def _reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def record_components(value):
    """Read the opening and actions with the current catalog IDs."""
    schema = value.get("schema") if isinstance(value, dict) else None
    # Remove support for the integer schema 3 when the record format reaches version 4.
    if schema != RECORD_SCHEMA and not (type(schema) is int and schema == 3):
        raise ValueError("Unknown saved game format")
    initial = deepcopy(value["initial"])
    actions = value["actions"]
    if not isinstance(initial, dict) or not isinstance(actions, list):
        raise ValueError("Invalid incremental game record")
    return initial, actions


def _saved_board(board, *, strict=True):
    """Validate the inventory and require a standard opening unless loading a test position."""

    def require(condition):
        if not condition:
            raise ValueError("Invalid saved board")

    require(type(strict) is bool and isinstance(board, dict))
    require(isinstance(board["id"], str) and 0 < len(board["id"]) <= 100)
    require(type(board["revision"]) is int and 1 <= board["revision"] <= _MAX_SAVED_COUNTER)
    require(type(board["turn"]) is int and 1 <= board["turn"] <= _MAX_SAVED_COUNTER)
    idle = board.get("idle_takes", 0)
    require(type(idle) is int and 0 <= idle <= board["turn"])
    require(type(board["current_player"]) is int and board["current_player"] in (0, 1))
    require(board["phase"] in ("action", "return_tokens", "choose_noble", "finished"))
    require(type(board["final_round"]) is bool and isinstance(board["winners"], list))
    require(all(type(p) is int and p in (0, 1) for p in board["winners"]))
    require(len(set(board["winners"])) == len(board["winners"]))
    require(isinstance(board["nobles"], list))
    cards, nobles = [], list(board["nobles"])
    for name in ("market", "decks"):
        require(set(board[name]) == {"1", "2", "3"})
        for level, row in board[name].items():
            require(isinstance(row, list) and all(c in CARDS and CARDS[c]["level"] == int(level) for c in row))
            require(name != "market" or len(row) <= 4)
            cards.extend(row)
    require(isinstance(board["players"], list) and len(board["players"]) == 2)
    names = normalize_player_names([p["name"] for p in board["players"]])
    holdings = [board["bank"]]
    for index, player in enumerate(board["players"]):
        require(type(player["id"]) is int and player["id"] == index)
        player["name"] = names[index]
        require(type(player["turns"]) is int and 0 <= player["turns"] <= _MAX_SAVED_COUNTER)
        for name in ("cards", "reserved", "nobles", "public_reserved"):
            require(isinstance(player.get(name, []), list))
        # Older recordings omitted this field when no reservations were public.
        public = player.setdefault("public_reserved", [])
        require(len(player["reserved"]) <= 3 and len(public) == len(set(public)) and set(public) <= set(player["reserved"]))
        cards.extend(player["cards"])
        cards.extend(player["reserved"])
        nobles.extend(player["nobles"])
        holdings.append(player["tokens"])
    require(len(cards) == len(CARDS) and set(cards) == set(CARDS))
    require(len(nobles) == 3 and len(set(nobles)) == 3 and all(n in NOBLES for n in nobles))
    for tokens in holdings:
        require(isinstance(tokens, dict) and set(tokens) == set(TOKEN_COLORS))
        require(all(type(n) is int and n >= 0 for n in tokens.values()))
    require(all(sum(tokens[c] for tokens in holdings) == (5 if c == "gold" else 4) for c in TOKEN_COLORS))
    actor, phase = board["current_player"], board["phase"]
    counts = [sum(p["tokens"].values()) for p in board["players"]]
    if strict:
        require(board["turn"] == 1 and actor == 0 and phase == "action")
        require(not board["final_round"] and not board["winners"] and not idle)
        require("_pending_take" not in board and board.get("take_history", []) == [])
        require(all(len(row) == 4 for row in board["market"].values()))
        require(not any(counts))
        for player in board["players"]:
            require(not player["turns"] and not player["cards"] and not player["reserved"] and not player["nobles"])
        # Conservation above now fixes the bank, deck sizes and three unclaimed nobles.
        return

    # Constructed midgame snapshots still have to satisfy the phase invariants.
    require(counts[1 - actor] <= 10)
    if phase == "return_tokens":
        require(10 < counts[actor] <= 13)
    else:
        require(counts[actor] <= 10)
    if phase == "choose_noble":
        require(len(eligible_nobles(board)) > 1)
    if phase == "finished":
        ranks = [(score(p), -len(p["cards"])) for p in board["players"]]
        require(board["final_round"] and actor == 1 and max(r[0] for r in ranks) >= TARGET_SCORE)
        require(board["winners"] == [i for i, rank in enumerate(ranks) if rank == max(ranks)])
    else:
        require(not board["winners"])
        # Only a purchase awaiting a noble choice can have scored without
        # finishing the actor's turn yet.
        if phase != "choose_noble":
            require(score(board["players"][actor]) < TARGET_SCORE)
        if board["final_round"]:
            require(actor == 1 and score(board["players"][0]) >= TARGET_SCORE)
        else:
            require(score(board["players"][1 - actor]) < TARGET_SCORE)


class Application:
    def __init__(self, *, store=None):
        self.store = GameStore() if store is None else store

    def request(self, path, method="GET", query=None, body=None):
        expected = _METHODS.get(path)
        if expected is None:
            raise RequestError("接口不存在。", 404)
        if method != expected:
            raise RequestError(f"该接口仅支持 {expected} 请求。", 405)
        # HTTP can defer reading JSON until the route and method are accepted.
        if callable(body):
            body = body()
        query = query or {}
        store = self.store
        if path == "/api/state":
            return store.read(_viewer(query))
        if path == "/api/replay":
            return store.replay(**validate_position(query))
        if path == "/api/replay-analysis":
            return store.analysis(**validate_position(query, analysis=True))
        if path == "/api/record/export":
            return self.export_session(resume=False)
        if path == "/api/record/import":
            body = _fields(body, {"record", "revision", "session_id"}, {"record", "revision"})
            _integer(body["revision"], "revision", 1)
            _session(body)
            return self.restore_session(
                body["record"], revision=body["revision"], session_id=body.get("session_id"), strict=True
            )
        if path == "/api/actions":
            return store.action(validate_action(body))
        if path == "/api/new-game":
            value = validate_new_game(body)
            return store.reset(
                value["names"],
                value["revision"],
                value.get("seed"),
                value.get("session_id"),
                controllers=value["controllers"],
                ai_levels=value["ai_levels"],
            )
        if path in ("/api/ai-step", "/api/ai-control"):
            control = path == "/api/ai-control"
            value = validate_ai_command(body, control=control)
            if control:
                return store.ai_control(
                    value["revision"], value.get("running"), value.get("session_id"), ai_levels=value.get("ai_levels")
                )
            return store.ai_step(value["revision"], value.get("session_id"), value.get("automatic", False))
        return store.cancel_analysis(**validate_analysis_cancel(body))

    def begin_ai(self, body):
        value = validate_ai_command(body)
        job = self.store.begin_ai_step(value["revision"], value.get("session_id"), value.get("automatic", False))
        return {key: job[key] for key in ("id", "view", "level")}

    def complete_ai(self, identifier, result):
        job = self.store._ai_job
        if job is None or job["id"] != identifier:
            raise StaleStateError("AI 思考已取消，当前对局已更新。")
        return self.store.complete_ai_step(job, Decision(**result))

    def cancel_ai(self, identifier):
        with self.store._lock:
            if self.store._ai_job is not None and self.store._ai_job["id"] == identifier:
                self.store._ai_job = None
        return {"cancelled": True}

    def begin_analysis(self, query):
        job, follower, cached = self.store.begin_analysis(**validate_position(query, analysis=True))
        if job is None:
            return {"cached": cached}
        if follower:
            return {"id": job["id"], "follower": True}
        return dict(job["input"], id=job["id"])

    def complete_analysis(self, identifier, result):
        return self.store.complete_analysis(identifier, result)

    def cancel_analysis_job(self, identifier, request_id=None):
        return self.store.cancel_analysis_job(identifier, request_id)

    def export_session(self, *, resume=True):
        """Store one opening and action deltas; runtime-only state is optional."""
        with self.store._lock:
            store = self.store
            initial = deepcopy(store._history[0])
            initial.pop("take_history", None)
            if not resume:
                initial.pop("id", None)
                initial.pop("revision", None)
            result = {
                "schema": RECORD_SCHEMA,
                "initial": initial,
                "actions": [
                    deepcopy({key: value for key, value in entry["action"].items() if key != "player_id"})
                    for entry in store._entries[1:]
                ],
                "controllers": store._controllers.copy(),
                "ai_levels": store._ai_levels.copy(),
            }
            if resume:
                result["resume"] = {
                    "session_id": store._session_id,
                    "revision": store._game["revision"],
                    "ai_running": store._ai_running,
                }
            return result

    @staticmethod
    def _restore_incremental(value, *, strict=True):
        initial, actions = record_components(value)
        initial.setdefault("id", uuid4().hex)
        initial.setdefault("revision", 1)
        _saved_board(initial, strict=strict)
        initial["take_history"] = []  # Rebuild repetition counts from played turns only.
        prepared = GameStore()
        initial["log"] = [{"turn": 1, "player_id": None, "message": f"对局开始，{initial['players'][0]['name']}先手。"}]
        prepared._game = initial
        prepared._controllers = _controllers(value["controllers"])
        prepared._ai_levels = _ai_levels(value["ai_levels"])
        prepared._start_history()
        for command in actions:
            if not isinstance(command, dict):
                raise ValueError("Invalid recorded action")
            command = dict(command)
            command.setdefault("player_id", prepared._game["current_player"])
            command["revision"] = prepared._game["revision"]
            command = validate_action(command)
            before = prepared._game
            after = apply_action(before, command)
            prepared._record(before, after, command)
            prepared._game = after
        resume = value.get("resume", {})
        if not isinstance(resume, dict):
            raise ValueError("Invalid session continuation")
        current_revision = resume.get("revision", prepared._game["revision"])
        _integer(current_revision, "revision", prepared._game["revision"], _MAX_SAVED_COUNTER)
        prepared._game["revision"] = current_revision
        prepared._session_id = resume.get("session_id", prepared._session_id)
        if not isinstance(prepared._session_id, str) or not prepared._session_id:
            raise ValueError("Invalid saved session")
        prepared._ai_running = resume.get("ai_running", False)
        if type(prepared._ai_running) is not bool:
            raise ValueError("Invalid saved AI control")
        return prepared

    def restore_session(self, value, *, revision=None, session_id=None, strict=True):
        """Only trusted Python callers may opt into a constructed midgame initial state."""
        # Prepare and validate off the current table; commit only after success.
        names = (
            "_game",
            "_controllers",
            "_ai_levels",
            "_ai_running",
            "_last_ai",
            "_session_id",
            "_history",
            "_entries",
            "_turn_ends",
        )
        try:
            prepared = self._restore_incremental(value, strict=strict)
            prepared.read()
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError):
            raise RequestError("游玩记录无效：文件格式不受支持、内容不完整，或历史操作与局面不一致。") from None
        store = self.store
        with store._lock:
            if revision is not None:
                store._check_revision(revision, session_id)
                # A fresh identity rejects old replay/search results, while a
                # uniform revision shift preserves the replayable operation chain.
                identity = uuid4().hex
                offset = max(1, store._game["revision"] + 1 - prepared._game["revision"])
                for board in [prepared._game] + prepared._history:
                    board["id"] = identity
                    board["revision"] += offset
                prepared._session_id = store._session_id
                prepared._ai_running = False
            if store._analysis_job is not None:
                store._analysis_job["event"].set()
            for name in names:
                setattr(store, name, getattr(prepared, name))
            store._ai_job = store._analysis_job = None
            store._analysis_cache.clear()
            store._analysis_cancelled.clear()
            return store._view()
