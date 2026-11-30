"""Deferred browser root jobs and the pure-Python worker implementation.

The main thread schedules messages without SharedArrayBuffer. Prepared search
contexts survive a wait; compact packets contain only sampled information.
No partial search result is accepted as a decision.
"""
from ..catalog import CARDS, NOBLES, TOKEN_COLORS
from ..compat import json, perf_counter
from .parallel import WorkerError as WorkerError
from .parallel import counters, prepare_search, root_score, root_tasks, validate_result

_CARD_IDS = tuple(sorted(CARDS))
_CARD_CODES = {name: index for index, name in enumerate(_CARD_IDS)}
_NOBLE_IDS = tuple(sorted(NOBLES))
_NOBLE_CODES = {name: index for index, name in enumerate(_NOBLE_IDS)}
_ACTION_IDS = ("take", "buy", "reserve", "return_tokens", "choose_noble", "pass")
_MOVE_FIELDS = ("player_id", "card_id", "level", "tokens", "payment", "return_tokens", "noble_id", "followups")


class DeferredSearch(BaseException):
    def __init__(self, request):
        self.request = request


_limit = 1
_requests = []
_answers = []
_positions = []
_position_cursor = 0


def configure(limit=1):
    global _limit, _requests, _answers, _positions, _position_cursor
    _limit = max(1, int(limit))
    _requests, _answers = [], []
    _positions, _position_cursor = [], 0


def rewind():
    global _position_cursor
    _position_cursor = 0


def position_context(signature, factory):
    global _position_cursor
    if not available():
        return factory()
    index = _position_cursor
    _position_cursor += 1
    if index == len(_positions):
        context = factory()
        context.reusable = True
        _positions.append((signature, context))
    else:
        previous, context = _positions[index]
        if previous != signature:
            raise WorkerError("A resumed position has different inputs")
        context.resumes += 1
    return context


def complete(answer):
    if len(_requests) != len(_answers) + 1:
        raise WorkerError("No browser search is waiting for this result")
    _answers.append(answer)


def available():
    return _limit > 1


def _cards(values):
    return [_CARD_CODES[value] for value in values]


def _nobles(values):
    return [_NOBLE_CODES[value] for value in values]


def _resources(tokens):
    mask, values = 0, []
    for index, color in enumerate(TOKEN_COLORS):
        if color in tokens:
            mask |= 1 << index
            values.append(tokens[color])
    return [mask] + values


def _restore_resources(row):
    values = iter(row[1:])
    return {color: next(values) for index, color in enumerate(TOKEN_COLORS) if row[0] & (1 << index)}


def pack_move(move):
    if set(move) - set(_MOVE_FIELDS) - {"action"}:
        raise WorkerError("Unsupported root command fields")
    row = [_ACTION_IDS.index(move["action"])]
    for field in _MOVE_FIELDS:
        value = move.get(field)
        if value is not None:
            if field == "card_id":
                value = _CARD_CODES[value]
            elif field == "noble_id":
                value = _NOBLE_CODES[value]
            elif field in ("tokens", "payment", "return_tokens"):
                value = _resources(value)
            elif field == "followups":
                value = [pack_move(command) for command in value]
        row.append(value)
    while row[-1] is None:
        row.pop()
    return row


def unpack_move(row):
    result = {"action": _ACTION_IDS[row[0]]}
    for field, value in zip(_MOVE_FIELDS, row[1:]):
        if value is None:
            continue
        if field == "card_id":
            value = _CARD_IDS[value]
        elif field == "noble_id":
            value = _NOBLE_IDS[value]
        elif field in ("tokens", "payment", "return_tokens"):
            value = _restore_resources(value)
        elif field == "followups":
            value = [unpack_move(command) for command in value]
        result[field] = value
    return result


def _board(world):
    return [world["id"], world["revision"], world["current_player"], world["turn"], world["phase"],
            world["final_round"], world["winners"], [world["bank"][c] for c in TOKEN_COLORS],
            [_cards(world["market"][level]) for level in ("1", "2", "3")], _nobles(world["nobles"]),
            [[p["id"], p["name"], [p["tokens"][c] for c in TOKEN_COLORS], _cards(p["cards"]),
              _cards(p.get("public_reserved", [])), _nobles(p["nobles"]), p["turns"]] for p in world["players"]]]


def _pack_recent(recent):
    result = []
    for actor, key in recent:
        result.append([actor, [key[0], [_cards(row) for row in key[1]], _nobles(key[2]), list(key[3]),
                              [[list(p[0]), _cards(p[1]), p[2], _cards(p[3]), _nobles(p[4])] for p in key[4]]]])
    return result


def pack_request(payload):
    board = _board(payload["worlds"][0])
    if any(_board(world) != board for world in payload["worlds"][1:]):
        raise WorkerError("Sampled worlds have different public boards")
    result = dict(payload)
    result.update(version=2, board=board, moves=[pack_move(move) for move in payload["moves"]],
                  worlds=[[[_cards(world["decks"][level]) for level in ("1", "2", "3")],
                           [_cards(p["reserved"]) for p in world["players"]]] for world in payload["worlds"]],
                  recent=_pack_recent(payload["recent"]))
    return result


def unpack_request(payload):
    if payload.get("version") != 2:
        raise WorkerError("Unsupported browser search packet")
    board, worlds = payload["board"], []
    for decks, reserved in payload["worlds"]:
        players = []
        for index, row in enumerate(board[10]):
            players.append({"id": row[0], "name": row[1], "tokens": dict(zip(TOKEN_COLORS, row[2])),
                            "cards": [_CARD_IDS[c] for c in row[3]], "reserved": [_CARD_IDS[c] for c in reserved[index]],
                            "public_reserved": [_CARD_IDS[c] for c in row[4]], "nobles": [_NOBLE_IDS[n] for n in row[5]], "turns": row[6]})
        worlds.append({"id": board[0], "revision": board[1], "current_player": board[2], "turn": board[3],
                       "phase": board[4], "final_round": board[5], "winners": list(board[6]), "log": [],
                       "bank": dict(zip(TOKEN_COLORS, board[7])), "nobles": [_NOBLE_IDS[n] for n in board[9]],
                       "market": {str(i+1): [_CARD_IDS[c] for c in row] for i, row in enumerate(board[8])},
                       "decks": {str(i+1): [_CARD_IDS[c] for c in row] for i, row in enumerate(decks)}, "players": players})
    recent = []
    for actor, key in payload["recent"]:
        recent.append((actor, (key[0], tuple(tuple(_CARD_IDS[c] for c in row) for row in key[1]),
                              tuple(_NOBLE_IDS[n] for n in key[2]), tuple(key[3]),
                              tuple((tuple(p[0]), tuple(_CARD_IDS[c] for c in p[1]), p[2],
                                     tuple(_CARD_IDS[c] for c in p[3]), tuple(_NOBLE_IDS[n] for n in p[4])) for p in key[4]))))
    result = dict(payload, worlds=worlds, recent=recent, moves=[unpack_move(row) for row in payload["moves"]])
    return result


def run_worlds(worlds, moves, search, depth, ai_path=None, engine_path=None, root_keys=None):
    index = getattr(search, "_browser_request_index", None)
    if index is None:
        index = len(_requests)
        search._browser_request_index = index
    identity = (worlds, moves, search.root, depth, search.params.fingerprint)
    if index < len(_answers):
        if _requests[index]["identity"] != identity:
            raise WorkerError("Browser search preparation changed while resuming")
        return validate_result(_answers[index], len(worlds), len(moves), search.params.fingerprint,
                               root_pruning=getattr(search, "root_pruning", False))
    if not available() or index != len(_requests):
        raise WorkerError("Browser search workers are unavailable")
    aliases, tasks = root_tasks(len(worlds), len(moves), root_keys)
    payload = {"worlds": worlds, "moves": moves, "root": search.root, "depth": depth,
               "settings": search.settings, "params": search.params.to_dict(), "params_id": search.params.fingerprint,
               "recent": list(search.recent.elements()), "aliases": aliases, "tasks": tasks,
               "large_search": getattr(search, "large_search", False),
               "root_pruning": getattr(search, "root_pruning", False)}
    packet = pack_request(payload)
    _requests.append({"identity": identity, "payload": packet})
    raise DeferredSearch(packet)


class RootWorker:
    def __init__(self, slice_steps=8192):
        self.search = None
        self.payload = None
        self.elapsed = 0.0
        self.signature = None
        self.policies = {}
        self.baseline = None
        self.reused = False
        self.worlds = {}
        self.commands = {}
        self.root_scores = {}
        self.root_hits = 0
        self.packet = None
        self.pending = None
        self.slice_steps = max(1, int(slice_steps))

    def handle(self, raw):
        from .core import Search
        from .params import normalize_params
        message = json.loads(raw)
        if message["op"] == "resume":
            return self.resume()
        if self.pending is not None:
            raise WorkerError("Browser root worker is waiting for a resume")
        if message["op"] == "begin":
            packet = message["payload"]
            params_id = packet["params_id"]
            if params_id not in self.policies:
                policy = normalize_params(packet["params"])
                if policy.fingerprint != params_id:
                    raise WorkerError("Browser worker policy fingerprint mismatch")
                if len(self.policies) >= 4:
                    self.policies.pop(next(iter(self.policies)))
                self.policies[params_id] = policy
            signature = tuple(packet[name] for name in ("board", "worlds", "root", "depth", "settings", "params_id", "recent", "large_search"))
            self.reused = self.search is not None and self.signature == signature
            if not self.reused:
                self.payload = unpack_request(dict(packet, worlds=[], moves=[]))
                self.search = prepare_search(dict(self.payload, params=self.policies[params_id]), Search)
                self.worlds = {}
                self.root_scores = {}
            self.packet, self.commands, self.root_hits = packet, {}, 0
            self.signature = signature
            self.baseline = counters(self.search)
            self.elapsed = 0.0
            return json.dumps({"params_id": self.search.params.fingerprint, "policy_ids": list(self.policies), "cache_reused": self.reused})
        if self.search is None:
            raise WorkerError("Browser root worker has no search")
        if message["op"] == "finish":
            return json.dumps({"counters": counters(self.search, self.baseline), "params_id": self.search.params.fingerprint,
                               "cpu_ms": round(self.elapsed * 1000, 2), "cache_reused": self.reused,
                               "root_score_hits": self.root_hits})
        if message["op"] not in ("roots", "batch"):
            raise WorkerError("Unknown browser root worker operation")
        cooperative = message.get("cooperative", False)
        self.pending = self.records(message, cooperative)
        if cooperative:
            self.search._slice_steps = self.slice_steps
            self.search._next_slice = self.search.nodes + self.slice_steps
            return self.resume()
        started = perf_counter()
        result = next(self.pending)
        self.pending = None
        self.elapsed += perf_counter() - started
        return json.dumps(result)

    def resume(self):
        if self.pending is None:
            raise WorkerError("Browser root worker has no suspended task")
        started = perf_counter()
        result = next(self.pending)
        if result is not None:
            self.pending = None
        self.elapsed += perf_counter() - started
        return json.dumps(result) if result is not None else None

    def records(self, message, cooperative):
        from .core import _combine_world_values
        if cooperative:
            from .cooperative import root_score_steps, root_value_steps
        records = []
        if message["op"] == "roots":
            best = message.get("best")
            best = -float("inf") if best is None else best
            for move_index, row in message["tasks"]:
                command_key = json.dumps(row)
                keys = [(index, command_key) for index in range(len(self.packet["worlds"]))]
                if all(key in self.root_scores for key in keys):
                    value = _combine_world_values([self.root_scores[key] for key in keys], self.search.params)
                    self.root_hits += len(keys)
                    exact = True
                else:
                    worlds = [self.world(index) for index in range(len(keys))]
                    move = unpack_move(row)
                    children = [self.search.transition(world, move) for world in worlds]
                    samples = []
                    if cooperative:
                        value = yield from root_value_steps(self.search, worlds, children, self.payload["depth"], best, sample_values=samples, scout=True)
                    else:
                        value = self.search.root_value(worlds, children, self.payload["depth"], best, sample_values=samples, scout=True)
                    exact = not self.search.root_was_pruned
                    for key, score in zip(keys, samples):
                        if len(self.root_scores) < 8192:
                            self.root_scores[key] = score
                    if not exact:
                        value = best - 1e-7
                if exact:
                    best = max(best, value)
                records.append([move_index, value, exact])
            yield {"records": records}
            return
        for task in message["tasks"]:
            world_index, move_index = task[:2]
            if move_index not in self.commands:
                row = task[2] if len(task) > 2 else self.packet["moves"][move_index]
                self.commands[move_index] = (json.dumps(row), row)
            command_key, row = self.commands[move_index]
            key = (world_index, command_key)
            if key in self.root_scores:
                value = self.root_scores[key]
                self.root_hits += 1
            else:
                world = self.world(world_index)
                move = unpack_move(row)
                if cooperative:
                    value = yield from root_score_steps(self.search, world, move, self.payload["depth"])
                else:
                    value = root_score(self.search, world, move, self.payload["depth"])
                if len(self.root_scores) < 8192:
                    self.root_scores[key] = value
            records.append([world_index, move_index, value])
        yield {"records": records}

    def world(self, index):
        if index not in self.worlds:
            sample = dict(self.packet, worlds=[self.packet["worlds"][index]], moves=[], recent=[])
            self.worlds[index] = unpack_request(sample)["worlds"][0]
        return self.worlds[index]
