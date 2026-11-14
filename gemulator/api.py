"""Shared game API for HTTP and browser workers, without transport dependencies."""

from .ai import ANALYSIS_LEVEL, LEVELS, Decision
from .ai.params import DEFAULT_AI_PARAMS, player_params
from .compat import deepcopy
from .engine import RuleError, apply_action
from .storage import GameStore, StaleStateError

ACTIONS = {"take", "buy", "reserve", "return_tokens", "choose_noble", "pass"}
_METHODS = {
    "/api/state": "GET", "/api/replay": "GET", "/api/ai-params": "GET",
    "/api/replay-analysis": "GET", "/api/actions": "POST", "/api/new-game": "POST",
    "/api/ai-step": "POST", "/api/ai-control": "POST", "/api/replay-analysis-cancel": "POST",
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


def _integer(value, name, minimum=None, maximum=None):
    if type(value) is not int:
        raise RequestError(f"{name} 必须是整数。")
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise RequestError(f"{name} 超出允许的范围。")


def _session(body):
    if body.get("session_id") is not None and not isinstance(body["session_id"], str):
        raise RequestError("session_id 必须是字符串。")


def validate_action(body):
    _fields(body, {"action", "player_id", "revision", "tokens", "card_id", "level", "noble_id", "payment", "session_id", "return_tokens"}, {"action", "player_id", "revision"})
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
        if body.get(key) is not None:
            if not isinstance(body[key], dict) or any(type(count) is not int for count in body[key].values()):
                raise RequestError(f"{key} 必须是颜色到整数数量的映射。")
    return {key: value for key, value in body.items() if value is not None}


def validate_new_game(body):
    _fields(body, {"revision", "names", "seed", "session_id", "controllers", "ai_level", "ai_levels", "ai_params"}, {"revision"})
    _integer(body["revision"], "revision", 1)
    _session(body)
    names = body.get("names", ["玩家一", "玩家二"])
    if not isinstance(names, list) or len(names) != 2 or any(not isinstance(name, str) for name in names):
        raise RequestError("请提供两位玩家的名称。")
    names = [name.strip() for name in names]
    if any(not name or len(name) > 20 for name in names):
        raise RequestError("玩家名称须为 1 至 20 个字符。")
    if body.get("seed") is not None:
        _integer(body["seed"], "seed")
    controllers = body.get("controllers", ["human", "human"])
    if not isinstance(controllers, list) or len(controllers) != 2 or any(c not in ("human", "ai") for c in controllers):
        raise RequestError("controllers 必须是两个 human 或 ai 组成的列表。")
    level = body.get("ai_level", "strong")
    if not isinstance(level, str) or level not in LEVELS:
        raise RequestError("ai_level 必须为 fast、standard、strong 或 extreme。")
    levels = body.get("ai_levels", [level, level])
    if not isinstance(levels, list) or len(levels) != 2 or any(not isinstance(item, str) or item not in LEVELS for item in levels):
        raise RequestError("ai_levels 必须是两个 fast、standard、strong 或 extreme 组成的列表，按先手、后手排列。")
    if "ai_params" in body:
        try:
            player_params(body["ai_params"])
        except ValueError as error:
            raise RequestError(str(error)) from None
    return dict(body, names=names, controllers=controllers, ai_level=level, ai_levels=levels)


def validate_ai_command(body, control=False):
    allowed = {"revision", "session_id", "running" if control else "automatic"}
    _fields(body, allowed, {"revision", "running"} if control else {"revision"})
    _integer(body["revision"], "revision", 1)
    _session(body)
    key = "running" if control else "automatic"
    if key in body and type(body[key]) is not bool:
        raise RequestError(f"{key} 必须是布尔值。")
    return body


def validate_analysis_cancel(body):
    fields = {"step", "viewer", "game_id", "session_id", "level"}
    _fields(body, fields | {"request_id"}, fields)
    _integer(body["step"], "step", 0)
    _integer(body["viewer"], "viewer", 0, 1)
    for key in ("game_id", "session_id"):
        if not isinstance(body[key], str) or not body[key]:
            raise RequestError(f"{key} 必须是非空字符串。")
    if not isinstance(body["level"], str) or body["level"] not in LEVELS:
        raise RequestError("level 必须为 fast、standard、strong 或 extreme。")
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
        allowed.update(("level", "request_id"))
    if set(query) - allowed:
        raise RequestError("请求包含未知参数。")
    step = _single(query, "step", "0")
    if not isinstance(step, str) or not 1 <= len(step) <= 9 or not all("0" <= char <= "9" for char in step):
        raise RequestError("step 必须为非负整数。")
    arguments = {"step": int(step), "viewer": _viewer(query)}
    for key in ("game_id", "session_id"):
        if key in query:
            value = _single(query, key)
            if not isinstance(value, str) or not value:
                raise RequestError(f"{key} 必须是单个非空字符串。")
            arguments[key] = value
    if analysis:
        level = _single(query, "level", ANALYSIS_LEVEL)
        if not isinstance(level, str) or level not in LEVELS:
            raise RequestError("level 必须为 fast、standard、strong 或 extreme。")
        arguments["level"] = level
        if "request_id" in query:
            value = _single(query, "request_id")
            if not isinstance(value, str) or not 1 <= len(value) <= 100:
                raise RequestError("request_id 须为 1 至 100 个字符的字符串。")
            arguments["request_id"] = value
    return arguments


def _reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


class Application:
    def __init__(self, params=None, *, store=None):
        self.store = GameStore(ai_params=params) if store is None else store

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
        if path == "/api/ai-params":
            return DEFAULT_AI_PARAMS.to_dict()
        if path == "/api/actions":
            return store.action(validate_action(body))
        if path == "/api/new-game":
            value = validate_new_game(body)
            return store.reset(value["names"], value["revision"], value.get("seed"), value.get("session_id"),
                               controllers=value["controllers"], ai_level=value["ai_level"],
                               ai_levels=value["ai_levels"], ai_params=value.get("ai_params"))
        if path in ("/api/ai-step", "/api/ai-control"):
            control = path == "/api/ai-control"
            value = validate_ai_command(body, control=control)
            if control:
                return store.ai_control(value["revision"], value["running"], value.get("session_id"))
            return store.ai_step(value["revision"], value.get("session_id"), value.get("automatic", False))
        return store.cancel_analysis(**validate_analysis_cancel(body))

    def begin_ai(self, body):
        value = validate_ai_command(body)
        job = self.store.begin_ai_step(value["revision"], value.get("session_id"), value.get("automatic", False))
        payload = {key: job[key] for key in ("id", "work", "turn", "actor", "level", "budget", "recent_positions")}
        payload["params"] = job["params"].to_dict()
        return payload

    def complete_ai(self, identifier, result):
        job = self.store._ai_job
        if job is None or job["id"] != identifier:
            raise StaleStateError("AI 思考已取消，当前对局已更新。")
        decision = Decision(**result["decision"])
        work, transitions = job["work"], []
        for step in result["steps"]:
            if work["current_player"] != job["actor"]:
                raise RequestError("AI 行动计划超过一个回合。")
            before = work
            # The state owner reapplies real rules instead of accepting a board
            # supplied by the calculation worker or JavaScript.
            work = apply_action(work, step["command"])
            transitions.append((before, work, step["command"], step["metadata"]))
        if not transitions or (work["phase"] != "finished" and work["current_player"] == job["actor"]):
            raise RequestError("AI 尚未完成必需的归还或贵族选择。")
        return self.store.complete_ai_step(job, (decision, transitions, result["followups"], work))

    def cancel_ai(self, identifier):
        with self.store._lock:
            if self.store._ai_job is not None and self.store._ai_job["id"] == identifier:
                self.store._ai_job = None
        return {"cancelled": True}

    def begin_analysis(self, query):
        job, follower, cached = self.store.begin_analysis(**validate_position(query, analysis=True))
        if cached is not None:
            return {"cached": cached}
        if follower:
            return {"id": job["id"], "follower": True}
        return dict(job["input"], id=job["id"], params=job["input"]["params"].to_dict())

    def complete_analysis(self, identifier, result):
        return self.store.complete_analysis(identifier, result)

    def export_session(self):
        names = ("_game", "_controllers", "_ai_levels", "_ai_running", "_last_ai", "_session_id", "_history", "_entries", "_ai_decisions")
        return {"schema": 1, "state": {name: deepcopy(getattr(self.store, name)) for name in names},
                "ai_params": [params.to_dict() for params in self.store._ai_params]}

    def restore_session(self, value):
        if not isinstance(value, dict) or value.get("schema") != 1:
            raise ValueError("Unknown saved game format")
        state = value["state"]
        if not isinstance(state["_history"], list) or len(state["_history"]) != len(state["_entries"]):
            raise ValueError("Saved history is inconsistent")
        policies = player_params(value["ai_params"])
        for name in ("_game", "_controllers", "_ai_levels", "_ai_running", "_last_ai", "_session_id", "_history", "_entries"):
            setattr(self.store, name, state[name])
        self.store._ai_decisions = {int(key): item for key, item in state["_ai_decisions"].items()}
        self.store._ai_params = policies
        self.store._ai_job = self.store._analysis_job = None
        return self.store.read()
