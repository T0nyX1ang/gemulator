"""Shared playing and replay evaluation for the native and browser games."""

from gemulator.ai.checkmate.analysis import tactics_steps
from gemulator.ai.checkmate.solver import CHECKMATE, run_search, search_jobs
from gemulator.ai.mcts.action_ids import action_indices, noble_slots
from gemulator.ai.mcts.board import encode_board, prepare_draw
from gemulator.ai.mcts.search import WORLD_SEEDS, Decision, MCTSSearch, SearchSettings, check_cancelled, terminal_winners
from gemulator.catalog import COLORS
from gemulator.compat import IS_MICROPYTHON, lru_cache, perf_counter, random
from gemulator.rules import advance, describe, legal_moves, public_view, reservations, reserve_needs_return, sample_position

LEVELS = {"standard": 400, "strong": 800, "extreme": 1600}
ANALYSIS_LEVEL = "extreme"
_DEFENSE_REASONS = {
    "blocked": "挡住对手下一手的致胜购牌",
    "uncertain": "避开确定会输给对手下一手购牌的走法",
    "unavoidable": "对手下一手必有致胜购牌",
    "checkmate_blocked": "避开已经证实的败着",
    "checkmate_unavoidable": "对手有必胜策略",
}


@lru_cache(maxsize=2)
def load_model(path=None, backend="auto"):
    if IS_MICROPYTHON:
        from gemulator.ai.mcts.browser import BrowserModel

        return BrowserModel()
    from gemulator.ai.backend.numpy_inference import load_numpy
    from gemulator.ai.mcts.checkpoint import DEFAULT_MODEL
    from gemulator.ai.mcts.policy import Model

    if backend == "auto":
        try:
            load_numpy()
        except ValueError:
            backend = "python"
        else:
            backend = "numpy"
    return Model.load(DEFAULT_MODEL if path is None else path, backend=backend)


def _search(model, level):
    return MCTSSearch(model, settings=SearchSettings(simulations=LEVELS[level], forced_playouts=False, max_turns=0))


def explain_action(move, board, defense=None, *, forced_win=False, checkmate_depth=None):
    detail = describe(move, board)
    if forced_win:
        depth = "一步" if not checkmate_depth or checkmate_depth == 1 else f"{checkmate_depth} 手"
        return f"{detail} · {depth}必胜"
    reason = _DEFENSE_REASONS.get(defense) if isinstance(defense, str) else None
    return f"{detail} · {reason}" if reason else detail


def choose_action_steps(view, level="strong", *, model=None, cancelled=None, jobs=1):
    started = perf_counter()
    check_cancelled(cancelled)
    check = None if cancelled is None else lambda: check_cancelled(cancelled)
    wins, attack = yield from tactics_steps(view, level, check_cancelled=check, jobs=jobs)
    win_depth = attack["depth"] if wins else None
    if len(wins) == 1:
        plan = next(iter(wins.values()))
        stats = {
            "method": "checkmate",
            "forced_win": True,
            "value": 100.0,
            "simulations": 0,
            "samples": 0,
            "checkmate_depth": win_depth,
            "nodes": attack["nodes"],
            "elapsed_ms": round((perf_counter() - started) * 1000),
        }
        return Decision(plan, explain_action(plan, view, forced_win=True, checkmate_depth=win_depth), stats)
    tree = _search(load_model() if model is None else model, level)
    decision = tree.search(view, cancelled=cancelled, greedy=True, root_choices=tuple(wins) if wins else None).decision
    decision.stats["nodes"] = decision.stats["simulations"] + attack.get("nodes", 0)
    if wins:
        root_actions = tree.roots[0][1].actions
        win_ids = {root_actions[i]: plan for i, plan in wins.items()}
        ratings = _ratings(tree, None, cancelled, only=win_ids)
        best = max(win_ids, key=lambda i: (ratings[i]["score"], ratings[i]["visits"], -i))
        decision.action = win_ids[best]
        decision.stats.update(value=1.0, forced_win=True, checkmate_depth=win_depth)
        decision.stats["mcts_score"] = round(100 * ratings[best]["score"], 2)
    decision.explanation = explain_action(decision.action, view, forced_win=bool(wins), checkmate_depth=win_depth)
    decision.stats["elapsed_ms"] = round((perf_counter() - started) * 1000)
    decision.stats["value"] = round(100 * decision.stats["value"], 2)
    return decision


def choose_action(view, level="strong", *, model=None, cancelled=None):
    steps = choose_action_steps(view, level, model=model, cancelled=cancelled, jobs=search_jobs())
    return run_search(steps, None if cancelled is None else lambda: check_cancelled(cancelled))


def _ratings(tree, known, cancelled, *, only=None):
    """Use visit-weighted root Q, with a one-turn estimate for unvisited moves."""
    items = {}
    seen = set()
    for _, root in tree.roots:
        if id(root) in seen:
            continue
        seen.add(id(root))
        for index, move in zip(root.actions, root.moves):
            if only is not None and index not in only:
                continue
            if known is not None and move.get("card_id") is not None and move["card_id"] not in known:
                continue
            items.setdefault(index, {"action": move, "visits": 0, "score": 0.0})
        for index, visits, value in zip(root.actions, root.visits, root.edge_q):
            if index in items:
                item = items[index]
                item["visits"] += visits
                item["score"] += visits * value

    pending, totals, world_values = {}, {}, {}
    for index, item in items.items():
        if item["visits"]:
            item["score"] /= item["visits"]
            continue
        totals[index] = 0.0
        for sample, (seed, root) in enumerate(tree.roots):
            check_cancelled(cancelled)
            move = item["action"]
            after = advance(prepare_draw(root.board, move, seed), move)
            boards = (advance(after, reply) for reply in legal_moves(after)) if after["phase"] == "return_tokens" else (after,)
            key = (index, sample)
            world_values[key] = -1.0
            for board in boards:
                winners = terminal_winners(board)
                if winners:
                    value = 0.01 if len(winners) == 2 else 1.0 if root.actor in winners else -1.0
                    world_values[key] = max(world_values[key], value)
                else:
                    encoded = encode_board(board)
                    seat = 0 if board["current_player"] == root.actor else 1
                    pending.setdefault(encoded, []).append((key, seat))

    boards = list(pending)
    for start in range(0, len(boards), 32):
        check_cancelled(cancelled)
        batch = boards[start : start + 32]
        for encoded, values in zip(batch, tree.model.predict_values(batch)):
            for key, seat in pending[encoded]:
                world_values[key] = max(world_values[key], values[seat])
    for (index, _), value in world_values.items():
        totals[index] += value
    for index, value in totals.items():
        items[index]["score"] = value / len(tree.roots)
    return items


def _rating_fields(item, checkmate_depth):
    fields = {"score": round(100 * item["score"], 2), "visits": item["visits"]}
    if checkmate_depth is not None:
        fields.update(score=100.0, forced_win=True, checkmate_depth=checkmate_depth)
    return fields


def _entry(move, item, checkmate_depth):
    action = {key: value for key, value in move.items() if key != "followups"}
    result = dict(_rating_fields(item, checkmate_depth), action=action)
    if "followups" in move:
        result["followups"] = move["followups"]
    return result


def _win_rate(view, tree=None, *, attack=None):
    if view["phase"] == "finished":
        winners = view["winners"]
        return {
            "method": "terminal",
            "probabilities": [float(winners == [0]), float(winners == [1]), float(len(winners) == 2)],
        }
    if attack is not None and (attack["status"] == CHECKMATE or attack.get("proven_actions")):
        actor = view["current_player"]
        return {"method": "forced", "probabilities": [float(actor == 0), float(actor == 1), 0.0]}
    # Use the same public board from either seat, regardless of the action analysis scope.
    public = public_view(view)
    boards = [encode_board(sample_position(public, random.Random(seed))) for seed in WORLD_SEEDS[: tree.settings.worlds]]
    values = tree.model.predict_values(boards)
    advantage = sum((row[0] - row[1]) / 2 for row in values) / len(values)
    # The value head estimates signed outcomes. Use a small draw prior so
    # that probability conversion does not amplify noise in its two outputs.
    draw = 0.02 * (1 - abs(advantage))
    wins = [(1 - draw + advantage) / 2, (1 - draw - advantage) / 2]
    if view["current_player"] == 1:
        wins.reverse()
    return {"method": "model", "probabilities": wins + [draw]}


def _recorded_plan(actual, deferred):
    action = actual["action"].copy()
    followups = list(actual["followups"])
    if action["action"] == "take" and followups and followups[0]["action"] == "return_tokens":
        action["return_tokens"] = followups.pop(0)["tokens"]
    if deferred:
        action.pop("return_tokens", None)
        return action
    return dict(action, followups=followups) if actual["complete"] else None


def _actual(actual, known, board, ratings, view, checkmate_depths):
    if actual is None:
        return None
    action = actual["action"].copy()
    followups = list(actual["followups"])
    decision = actual.get("decision")
    if decision is not None and view["viewer"] != board["current_player"]:
        actor = view["players"][board["current_player"]]
        if any(cid is None for _, cid in reservations(actor)):
            decision = dict(decision, score=None, private=True)
            decision.pop("mcts_score", None)
            decision.pop("forced_win", None)
            decision.pop("checkmate_depth", None)
    result = {
        "step": actual["step"],
        "through_step": actual["through_step"],
        "action": action,
        "followups": followups,
        "score": None,
        "decision": decision,
        "status": "pending",
        "expected": action["action"] == "reserve" and "level" in action,
    }
    if action.get("card_id") is not None and action["card_id"] not in known:
        return dict(result, status="hidden", action=None, followups=[])
    deferred = action["action"] == "reserve" and reserve_needs_return(board)
    plan = _recorded_plan(actual, deferred)
    if plan is not None:
        if action["action"] == "take" and followups and followups[0]["action"] == "return_tokens":
            action["return_tokens"] = plan["return_tokens"]
            followups.pop(0)
        (index,) = action_indices(board, (plan,), noble_slots(board))
        item = ratings.get(index)
        if item is not None:
            depth = None if deferred and action.get("return_tokens") else checkmate_depths.get(index)
            rating = _rating_fields(item, depth)
            result.update(rating, status="scored")
    return result


def analyze_position_steps(view, level=ANALYSIS_LEVEL, *, model=None, cancelled=None, actual_operation=None, jobs=1):
    """Rate the available moves and the recorded operation without revealing blind reserves."""
    started = perf_counter()
    actor, viewer = view["current_player"], view["viewer"]
    stats = {"simulations": 0, "samples": 0, "nodes": 0, "elapsed_ms": 0}
    result = {
        "actor": actor,
        "viewer": viewer,
        "level": level,
        "information_scope": "actor" if actor == viewer else "public",
        "status": "ready",
        "cards": {},
        "decks": {},
        "actions": [],
        "take_options": [],
        "actual_operation": None,
        "recommendation": None,
        "stats": stats,
    }
    if view["phase"] == "finished":
        return dict(result, status="finished", win_rate=_win_rate(view))

    belief = view if actor == viewer else public_view(view)
    known = {card["id"] for row in belief["market"].values() for card in row}
    known.update(cid for _, cid in reservations(belief["players"][actor]) if cid is not None)
    check = None if cancelled is None else lambda: check_cancelled(cancelled)
    preferred = None
    if actor == viewer and actual_operation is not None:
        move = actual_operation["action"]
        if move.get("card_id") is None or move["card_id"] in known:
            deferred = move["action"] == "reserve" and reserve_needs_return(view)
            if not (deferred and move.get("return_tokens")):
                preferred = _recorded_plan(actual_operation, deferred)
    _, attack = yield from tactics_steps(
        view, level, check_cancelled=check, jobs=jobs, include_openings=True, preferred_action=preferred
    )
    result["checkmate"] = {"attack": attack}
    tree = _search(load_model() if model is None else model, level)
    decision = tree.search(belief, cancelled=cancelled, greedy=True).decision
    stats = result["stats"] = decision.stats
    stats["nodes"] = stats["simulations"] + attack.get("nodes", 0)
    root = tree.roots[0][1]
    board = root.board
    ratings = _ratings(tree, known, cancelled)
    slots = noble_slots(board)
    proofs = attack.get("proven_actions", ())
    proven_indices = action_indices(board, (proof["action"] for proof in proofs), slots)
    checkmate_depths = {index: proof["depth"] for index, proof in zip(proven_indices, proofs) if index in ratings}
    ranked = sorted(
        ratings,
        key=lambda index: (
            checkmate_depths.get(index, float("inf")),
            -ratings[index]["visits"],
            -round(100 * ratings[index]["score"], 2),
            index,
        ),
    )
    actions = [_entry(ratings[index]["action"], ratings[index], checkmate_depths.get(index)) for index in ranked]
    result["actions"] = actions

    if ranked:
        if checkmate_depths or any(cid is None for _, cid in reservations(belief["players"][actor])):
            index = ranked[0]
        else:
            (index,) = action_indices(board, (decision.action,), slots)
        item = ratings[index]
        move = item["action"]
        result["recommendation"] = dict(
            _entry(move, item, checkmate_depths.get(index)), explanation=explain_action(move, board)
        )
    else:
        result["status"] = "limited"
    stats["value"] = result["recommendation"]["score"] if result["recommendation"] else None

    for item in actions:
        action = item["action"]
        cid, tier, kind = action.get("card_id"), action.get("level"), action["action"]
        if cid is not None:
            card = result["cards"].setdefault(
                cid, {"kind": "action", "score": item["score"], "best_action": kind, "alternatives": {}}
            )
            alternatives = card["alternatives"]
            if kind not in alternatives or item["score"] > alternatives[kind]["score"]:
                alternatives[kind] = item
            if item["score"] > card["score"]:
                card.update(score=item["score"], best_action=kind)
        elif tier is not None:
            current = result["decks"].get(str(tier))
            if current is None or item["score"] > current["score"]:
                result["decks"][str(tier)] = dict(item, kind="action", expected=True, samples=stats["samples"])

    # A human can pick a different take/return sequence that has the exact
    # same successor. Use its representative value and keep the chosen pickup.
    take_options = {}
    takes = [move for move in legal_moves(board, distinct=False) if move["action"] == "take"]
    for index, move in zip(action_indices(board, takes, slots), takes):
        item = _entry(move, ratings[index], checkmate_depths.get(index))
        key = bytes(move["tokens"].get(c, 0) for c in COLORS)
        if key not in take_options or item.get("forced_win") or item["score"] > take_options[key]["score"]:
            take_options[key] = item
    result["take_options"] = list(take_options.values())
    result["actual_operation"] = _actual(actual_operation, known, board, ratings, view, checkmate_depths)
    preferred_opening = attack.pop("preferred_opening", None)
    if preferred_opening is not None and result["actual_operation"] is not None:
        result["actual_operation"]["checkmate"] = preferred_opening
    result["win_rate"] = _win_rate(view, tree, attack=attack)
    stats["elapsed_ms"] = round((perf_counter() - started) * 1000)
    return result


def analyze_position(view, level=ANALYSIS_LEVEL, *, model=None, cancelled=None, actual_operation=None):
    steps = analyze_position_steps(
        view, level, model=model, cancelled=cancelled, actual_operation=actual_operation, jobs=search_jobs()
    )
    return run_search(steps, None if cancelled is None else lambda: check_cancelled(cancelled))
