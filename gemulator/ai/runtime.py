"""Shared playing and replay evaluation for the native and browser games."""

from gemulator.ai.bruteforce.analysis import analyze_tactics
from gemulator.ai.mcts.action_ids import action_indices, noble_slots
from gemulator.ai.mcts.board import encode_board, prepare_draw
from gemulator.ai.mcts.search import WORLD_SEEDS, Decision, MCTSSearch, SearchSettings, check_cancelled, terminal_winners
from gemulator.catalog import COLORS
from gemulator.compat import IS_MICROPYTHON, lru_cache, perf_counter, random
from gemulator.rules import advance, describe, legal_moves, public_view, reservations, sample_position

LEVELS = {"standard": 400, "strong": 800, "extreme": 1600}
ANALYSIS_LEVEL = "extreme"
_DEFENSE_REASONS = {"blocked": "挡住对手下一手的致胜购牌",
                    "uncertain": "避开确定会输给对手下一手购牌的走法",
                    "unavoidable": "对手下一手必有致胜购牌",
                    "mate_blocked": "避开已经证实的败着",
                    "mate_unavoidable": "对手有必胜策略"}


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


def explain_action(move, defense=None, *, forced_win=False, mate_depth=None):
    detail = describe(move)
    if forced_win:
        depth = "一步" if not mate_depth or mate_depth == 1 else f"{mate_depth} 手"
        return f"{detail} · {depth}必胜"
    reason = _DEFENSE_REASONS.get(defense) if isinstance(defense, str) else None
    return f"{detail} · {reason}" if reason else detail


def _playing_search(view, level, model, cancelled, *, known=None):
    started = perf_counter()
    check_cancelled(cancelled)
    check = None if cancelled is None else lambda: check_cancelled(cancelled)
    wins, losses, choices, defense, tactics = analyze_tactics(view, level, check_cancelled=check)
    win_depth = tactics["attack"]["depth"] if wins else None
    if len(wins) == 1 and known is None:
        plan = next(iter(wins.values()))
        stats = {"method": "bruteforce", "forced_win": True, "value": 1.0, "simulations": 0, "samples": 0,
                 "mate_depth": win_depth, "nodes": tactics["attack"]["nodes"],
                 "elapsed_ms": round((perf_counter() - started) * 1000)}
        return None, Decision(plan, explain_action(plan, forced_win=True, mate_depth=win_depth), stats), None, tactics
    tree = _search(load_model() if model is None else model, level)
    decision = tree.search(view, cancelled=cancelled, greedy=True, root_choices=choices).decision
    root_actions = tree.roots[0][1].actions
    win_ids = {root_actions[i]: plan for i, plan in wins.items()}
    loss_ids = {root_actions[i]: depth for i, depth in losses.items()}
    ratings = None
    if known is not None or wins:
        ratings = _ratings(tree, known, cancelled, loss_ids, only=win_ids if known is None else None)
    if wins:
        best = max(win_ids, key=lambda i: (ratings[i]["score"], ratings[i]["visits"], -i))
        decision.action = win_ids[best]
        decision.explanation = explain_action(decision.action, forced_win=True, mate_depth=win_depth)
        decision.stats.update(value=1.0, forced_win=True, mate_depth=win_depth)
        if len(wins) > 1:
            decision.stats["mcts_score"] = round(100 * ratings[best]["score"], 2)
        for index in win_ids:
            item = ratings[index]
            if len(wins) > 1:
                item["mcts_score"] = item["score"]
            item.update(score=1.0, forced_win=True, mate_depth=win_depth)
    if defense:
        decision.stats["defense"] = defense
        decision.explanation = explain_action(decision.action, defense)
        if defense in ("unavoidable", "mate_unavoidable"):
            decision.stats["value"] = -1.0
    decision.stats["elapsed_ms"] = round((perf_counter() - started) * 1000)
    return tree, decision, ratings, tactics


def choose_action(view, level="strong", *, model=None, cancelled=None):
    _, decision, _, _ = _playing_search(view, level, model, cancelled)
    decision.stats["value"] = round(100 * decision.stats["value"], 2)
    return decision


def _ratings(tree, known, cancelled, losses, *, only=None):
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

    pending, totals = {}, {}
    for index, item in items.items():
        if index in losses:
            item.update(score=-1.0, forced_loss=True, mate_depth=losses[index])
            continue
        if item["visits"]:
            item["score"] /= item["visits"]
            continue
        totals[index] = 0.0
        for seed, root in tree.roots:
            check_cancelled(cancelled)
            move = item["action"]
            after = advance(prepare_draw(root.board, move, seed), move)
            winners = terminal_winners(after)
            if winners:
                totals[index] += 0.01 if len(winners) == 2 else 1.0 if root.actor in winners else -1.0
            else:
                encoded = encode_board(after)
                seat = 0 if after["current_player"] == root.actor else 1
                pending.setdefault(encoded, []).append((index, seat))

    boards = list(pending)
    for start in range(0, len(boards), 32):
        check_cancelled(cancelled)
        batch = boards[start:start + 32]
        for encoded, values in zip(batch, tree.model.predict_values(batch)):
            for index, seat in pending[encoded]:
                totals[index] += values[seat]
    for index, value in totals.items():
        items[index]["score"] = value / len(tree.roots)
    return items


def _rating_fields(item):
    fields = {"score": round(100 * item["score"], 2), "visits": item["visits"]}
    for flag in ("forced_win", "forced_loss"):
        if item.get(flag):
            fields[flag] = True
    if "mate_depth" in item:
        fields["mate_depth"] = item["mate_depth"]
    if "mcts_score" in item:
        fields["mcts_score"] = round(100 * item["mcts_score"], 2)
    return fields


def _entry(move, item):
    action = {key: value for key, value in move.items() if key != "followups"}
    result = dict(_rating_fields(item), action=action)
    if "followups" in move:
        result["followups"] = move["followups"]
    return result


def _win_rate(view, tree=None):
    if view["phase"] == "finished":
        winners = view["winners"]
        return {"method": "terminal", "probabilities": [float(winners == [0]), float(winners == [1]), float(len(winners) == 2)]}
    # Use the same public board from either seat, regardless of the action analysis scope.
    public = public_view(view)
    boards = [encode_board(sample_position(public, random.Random(seed))) for seed in WORLD_SEEDS[:tree.settings.worlds]]
    values = tree.model.predict_values(boards)
    advantage = sum((row[0] - row[1]) / 2 for row in values) / len(values)
    # The value head estimates signed outcomes. Use a small draw prior so
    # that probability conversion does not amplify noise in its two outputs.
    draw = 0.02 * (1 - abs(advantage))
    wins = [(1 - draw + advantage) / 2, (1 - draw - advantage) / 2]
    if view["current_player"] == 1:
        wins.reverse()
    return {"method": "model", "probabilities": wins + [draw]}


def _actual(actual, known, board, ratings, view):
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
            decision.pop("mate_depth", None)
    result = {"step": actual["step"], "through_step": actual["through_step"], "action": action,
              "followups": followups, "score": None, "decision": decision, "status": "pending",
              "expected": action["action"] == "reserve" and "level" in action}
    if action.get("card_id") is not None and action["card_id"] not in known:
        return dict(result, status="hidden", action=None, followups=[])
    if actual["complete"]:
        if action["action"] in ("take", "reserve") and followups and followups[0]["action"] == "return_tokens":
            action["return_tokens"] = followups.pop(0)["tokens"]
        plan = dict(action, followups=followups)
        index, = action_indices(board, (plan,), noble_slots(board))
        item = ratings.get(index)
        if item is not None:
            result.update(_rating_fields(item), status="scored")
    return result


def analyze_position(view, level=ANALYSIS_LEVEL, *, model=None, cancelled=None, actual_operation=None):
    """Rate the available moves and the recorded operation without revealing blind reserves."""
    started = perf_counter()
    actor, viewer = view["current_player"], view["viewer"]
    stats = {"simulations": 0, "samples": 0, "nodes": 0, "elapsed_ms": 0}
    result = {"actor": actor, "viewer": viewer, "level": level, "information_scope": "actor" if actor == viewer else "public",
              "status": "ready", "cards": {}, "decks": {}, "actions": [], "take_options": [],
              "actual_operation": None, "recommendation": None, "stats": stats}
    if view["phase"] == "finished":
        return dict(result, status="finished", win_rate=_win_rate(view))

    belief = view if actor == viewer else public_view(view)
    known = {card["id"] for row in belief["market"].values() for card in row}
    known.update(cid for _, cid in reservations(belief["players"][actor]) if cid is not None)
    tree, decision, ratings, result["mate"] = _playing_search(belief, level, model, cancelled, known=known)
    stats = result["stats"] = decision.stats
    board = tree.roots[0][1].board
    ranked = sorted(ratings.items(), key=lambda pair: (0, -pair[1].get("mcts_score", 0), -pair[1]["visits"], pair[0])
                    if pair[1].get("forced_win") else (1, -pair[1]["visits"], -round(100 * pair[1]["score"], 2), pair[0]))
    actions = [_entry(item["action"], item) for _, item in ranked]
    result["actions"] = actions

    if actions:
        # Use the same choice as live play whenever the actor's
        # legal choices are fully known, including when visits tie.
        selected = decision.action
        if any(cid is None for _, cid in reservations(belief["players"][actor])):
            best = actions[0]
            selected = dict(best["action"], followups=best.get("followups", ()))
        else:
            index, = action_indices(board, (selected,), noble_slots(board))
            best = _entry(selected, ratings[index])
        result["recommendation"] = dict(best, explanation=explain_action(
            selected, stats.get("defense"), forced_win=best.get("forced_win", False), mate_depth=best.get("mate_depth")))
    else:
        result["status"] = "limited"
    stats["value"] = result["recommendation"]["score"] if result["recommendation"] else None

    for item in actions:
        action = item["action"]
        cid, tier, kind = action.get("card_id"), action.get("level"), action["action"]
        if cid is not None:
            card = result["cards"].setdefault(cid, {"kind": "action", "score": item["score"], "best_action": kind, "alternatives": {}})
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
    for index, move in zip(action_indices(board, takes, noble_slots(board)), takes):
        item = _entry(move, ratings[index])
        key = bytes(move["tokens"].get(c, 0) for c in COLORS)
        if key not in take_options or item["score"] > take_options[key]["score"]:
            take_options[key] = item
    result["take_options"] = list(take_options.values())
    result["actual_operation"] = _actual(actual_operation, known, board, ratings, view)
    result["win_rate"] = _win_rate(view, tree)
    stats["elapsed_ms"] = round((perf_counter() - started) * 1000)
    return result
