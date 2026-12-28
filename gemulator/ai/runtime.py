"""Shared playing and replay evaluation for the native and browser games."""

from gemulator.ai.checkmate.analysis import LIMITS, tactics_steps
from gemulator.ai.checkmate.solver import CHECKMATE, NO_CHECKMATE, SKIPPED, played_win_steps, run_search, search_jobs
from gemulator.ai.mcts.action_ids import action_indices, noble_slots
from gemulator.ai.mcts.search import SIMULATIONS, Decision, MCTSSearch, SearchSettings, check_cancelled
from gemulator.catalog import COLORS
from gemulator.compat import lru_cache, perf_counter, zip
from gemulator.engine import default_payment
from gemulator.rules import (
    describe,
    legal_moves,
    operation_fields,
    public_view,
    reservation_parts,
    reservations,
    reserve_needs_return,
)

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
    from gemulator.ai.backend import load_model as load_backend

    return load_backend(path, backend, cache_batches=True)


def _search(model, level, *, settings=None):
    return MCTSSearch(
        model,
        settings=settings
        if settings is not None
        else SearchSettings(simulations=SIMULATIONS[level], forced_playouts=False, max_turns=0),
        zero_sum_values=True,
    )


def _win_probability(value):
    return min(1.0, max(0.0, (1 + value) / 2))


def _evaluated_q(item):
    return item["q"] if item["q"] is not None else float("-inf")


def explain_action(move, board, defense=None, *, forced_win=False, checkmate_depth=None, conditional_checkmate=False):
    detail = describe(move, board)
    if forced_win or conditional_checkmate:
        depth = "一步" if not checkmate_depth or checkmate_depth == 1 else f"{checkmate_depth} 手"
        if conditional_checkmate:
            return f"{detail} · {depth}乐观胜势（略过对手盲订购牌）"
        return f"{detail} · {depth}必胜"
    reason = _DEFENSE_REASONS.get(defense) if isinstance(defense, str) else None
    return f"{detail} · {reason}" if reason else detail


def _tactical_decision_steps(
    view, level, model, cancelled, jobs, *, ignore_defender_blind, replay=False, preferred=None, search_settings=None
):
    """Share the strict proof and the live tie-breaker, keeping replay ratings separate."""
    started = perf_counter()
    check_cancelled(cancelled)
    check = None if cancelled is None else lambda: check_cancelled(cancelled)
    wins, attack = yield from tactics_steps(
        view, level, check_cancelled=check, jobs=jobs, include_openings=replay, preferred_action=preferred
    )
    forced = bool(wins)
    proof = attack
    extra_nodes = 0
    if not wins and ignore_defender_blind and attack["status"] == NO_CHECKMATE and attack.get("complete"):
        # A speculative search can only use the remainder of this decision's
        # deadline. Never let it replace or become part of a strict proof.
        seconds = LIMITS[level][1]
        remaining = seconds - (perf_counter() - started) if seconds else 0
        if not seconds or remaining > 0:
            wins, proof = yield from tactics_steps(
                view, level, check_cancelled=check, jobs=jobs, ignore_defender_blind=True, time_limit=remaining
            )
            extra_nodes = proof.get("nodes", 0)
    if not wins:
        return None, attack, extra_nodes

    if len(wins) == 1:
        plan = next(iter(wins.values()))
        decision = Decision(plan, "", {"method": "checkmate", "value": None, "simulations": 0, "samples": 0})
    else:
        tree = _search(load_model() if model is None else model, level, settings=search_settings)
        decision = tree.search(view, cancelled=cancelled, greedy=True, root_choices=tuple(wins)).decision
        win_ids = {tree.root.actions[i]: plan for i, plan in wins.items()}
        ratings = _ratings(tree, only=win_ids)
        best = max(win_ids, key=lambda i: (_evaluated_q(ratings[i]), ratings[i]["visits"], -i))
        decision.action = win_ids[best]
        q = ratings[best]["q"]
        decision.stats.update(value=q, selected_visits=ratings[best]["visits"])
        if q is not None:
            decision.stats["mcts_score"] = round(100 * q, 2)
    extra_nodes += decision.stats["simulations"]
    decision.stats.update(
        nodes=attack.get("nodes", 0) + extra_nodes,
        eligible_root_candidates=len(wins),
        forced_win=forced,
        checkmate_depth=proof["depth"],
    )
    if forced:
        decision.stats["value"] = 1.0
    else:
        decision.stats["conditional_checkmate"] = True
    decision.explanation = explain_action(
        decision.action, view, forced_win=forced, checkmate_depth=proof["depth"], conditional_checkmate=not forced
    )
    return decision, attack, extra_nodes


def choose_action_steps(
    view, level="strong", *, model=None, cancelled=None, jobs=1, ignore_defender_blind=False, search_settings=None
):
    started = perf_counter()
    decision, attack, extra_nodes = yield from _tactical_decision_steps(
        view, level, model, cancelled, jobs, ignore_defender_blind=ignore_defender_blind, search_settings=search_settings
    )
    if decision is None:
        tree = _search(load_model() if model is None else model, level, settings=search_settings)
        decision = tree.search(view, cancelled=cancelled, greedy=True).decision
        decision.stats["nodes"] = decision.stats["simulations"] + attack.get("nodes", 0) + extra_nodes
    decision.stats["elapsed_ms"] = round((perf_counter() - started) * 1000)
    if decision.stats["value"] is not None:
        decision.stats["value"] = round(100 * decision.stats["value"], 2)
    return decision


def choose_action(view, level="strong", *, model=None, cancelled=None, ignore_defender_blind=False):
    steps = choose_action_steps(
        view,
        level,
        model=model,
        cancelled=cancelled,
        jobs=search_jobs(),
        ignore_defender_blind=ignore_defender_blind,
    )
    return run_search(steps, None if cancelled is None else lambda: check_cancelled(cancelled))


def _ratings(tree, known=None, *, only=None):
    """Keep public legal moves, attaching root Q only when a simulation visited them."""
    items = {}
    values = tree.root_action_values()
    for root in tree.root_observations():
        for index, move in zip(root.actions, root.moves, strict=True):
            if index in items or (only is not None and index not in only):
                continue
            if known is not None and move.get("card_id") is not None and move["card_id"] not in known:
                continue
            visits, value = values.get(index, (0, None))
            items[index] = {"action": move, "visits": visits, "q": value}
    return items


def _rating_fields(item, checkmate_depth):
    value = item["q"]
    fields = {
        "q": value,
        "score": None if value is None else round(100 * value, 2),
        "win_probability": None if value is None else _win_probability(value),
        "visits": item["visits"],
    }
    if checkmate_depth is not None:
        fields.update(score=100.0, win_probability=1.0, forced_win=True, checkmate_depth=checkmate_depth)
    elif item.get("forced_loss"):
        fields.update(score=-100.0, win_probability=0.0, forced_loss=True)
    return fields


def _entry(move, item, checkmate_depth, conditional_depth=None):
    action = {key: value for key, value in move.items() if key != "followups"}
    result = _rating_fields(item, checkmate_depth)
    result["action"] = action
    if conditional_depth is not None and checkmate_depth is None:
        result.update(conditional_checkmate=True, conditional_checkmate_depth=conditional_depth)
    if "followups" in move:
        result["followups"] = move["followups"]
    return result


def _win_rate(view, value=None, *, attack=None, forced_loss=False):
    if view["phase"] == "finished":
        winners = view["winners"]
        return {
            "method": "terminal",
            "probabilities": [float(winners == [0]), float(winners == [1]), float(len(winners) == 2)],
        }
    if forced_loss or (attack is not None and (attack["status"] == CHECKMATE or attack.get("proven_actions"))):
        winner = 1 - view["current_player"] if forced_loss else view["current_player"]
        return {"method": "forced", "probabilities": [float(winner == 0), float(winner == 1), 0.0]}
    probability = _win_probability(value)
    wins = [probability, 1 - probability]
    if view["current_player"] == 1:
        wins.reverse()
    return {"method": "mcts", "probabilities": wins + [0.0]}


def _recorded_action(actual):
    action = operation_fields(actual["action"])
    followups = [operation_fields(move) for move in actual["followups"]]
    if action["action"] in ("take", "reserve") and followups and followups[0]["action"] == "return_tokens":
        action["return_tokens"] = followups.pop(0)["tokens"]
    return action, followups


def _recorded_plan(actual, deferred=False):
    action, followups = _recorded_action(actual)
    if deferred:
        action.pop("return_tokens", None)
        return action
    return dict(action, followups=followups) if actual["complete"] else None


def _known_cards(view):
    known = {card["id"] for row in view["market"].values() for card in row}
    known.update(cid for _, cid in reservations(view["players"][view["current_player"]]) if cid is not None)
    return known


def _entry_probability(item):
    if item.get("forced_loss"):
        # Keep the original MCTS ordering even when all replies display 0%.
        return -1.0 if item["q"] is None else _win_probability(item["q"])
    value = item["win_probability"]
    return -1.0 if value is None else float(value)


def _card_action_rank(item):
    return item["visits"], _entry_probability(item)


def _variant_rank(item):
    reserve_win = item["action"]["action"] == "reserve" and item.get("forced_win", False)
    return reserve_win, _card_action_rank(item)


def _add_visits(item, visits, q):
    if visits:
        previous = item["visits"]
        item["visits"] += visits
        item["q"] = q if not previous else item["q"] + (q - item["q"]) * visits / item["visits"]


def _with_return(opening, reply):
    move = dict(opening, return_tokens=reply["tokens"])
    if reply.get("followups"):
        move["followups"] = reply["followups"]
    return move


def _reservation_ratings(tree, ratings, proofs, forced_loss):
    """Estimate hypothetical returns using only information available before the draw."""
    board, slots = tree.root.board, tree.root.slots
    options = {}

    def option(parent, index, move):
        return options.setdefault(parent, {}).setdefault(
            index, {"action": move, "visits": 0, "q": None, "forced_loss": forced_loss}
        )

    for parent, reply, visits, q in tree.reservation_returns():
        if parent not in ratings:
            continue
        move = _with_return(ratings[parent]["action"], reply)
        (index,) = action_indices(board, (move,), slots)
        _add_visits(option(parent, index, move), visits, q)

    # A proof may cover a return the network never visited.
    for proof in proofs:
        move = proof["action"]
        if move["action"] == "reserve" and move.get("return_tokens"):
            opening = {k: v for k, v in move.items() if k not in ("return_tokens", "followups")}
            parent, index = action_indices(board, (opening, move), slots)
            option(parent, index, move)
    return options


def _action_rank(item, index, depth, selected):
    return (
        depth if depth is not None else float("inf"),
        index != selected,
        -item["visits"],
        -_evaluated_q(item),
        index,
    )


def _replay_search(view, level, model, cancelled, jobs, plan, preferred, actor_view, forced_loss):
    """Score all moves with the replay floor, independently of any constrained selection."""
    selection, extra_nodes = None, 0
    actor = view["current_player"]
    if forced_loss:
        attack = {"status": SKIPPED, "attacker": actor, "reason": "opponent_forced_win"}
    elif not actor_view:
        attack = {"status": SKIPPED, "attacker": actor, "reason": "actor_view_required", "max_depth": LIMITS[level][0]}
    else:
        selection, attack, extra_nodes = yield from _tactical_decision_steps(
            view, level, model, cancelled, jobs, ignore_defender_blind=True, replay=True, preferred=preferred
        )
    tree = _search(model, level)
    minimum = (tree.settings.simulations + 7) // 8
    floor = (plan, minimum) if plan is not None else None
    stats = tree.search(view, cancelled=cancelled, greedy=True, root_visit_floor=floor).decision.stats
    stats["nodes"] = stats["simulations"] + attack.get("nodes", 0) + extra_nodes
    stats["raw_mcts_selected_visits"] = stats["selected_visits"]
    stats["tactical_nodes"] = extra_nodes
    stats["tactical_simulations"] = 0
    selected = conditional_depth = None
    if selection is not None:
        (selected,) = action_indices(tree.root.board, (selection.action,), tree.root.slots)
        stats["tactical_simulations"] = selection.stats["simulations"]
        stats["tactical_selected_visits"] = selection.stats.get("selected_visits", 0)
        stats["eligible_tactical_candidates"] = selection.stats["eligible_root_candidates"]
        if selection.stats.get("conditional_checkmate"):
            conditional_depth = selection.stats["checkmate_depth"]
    return tree, attack, stats, selected, conditional_depth


def _proof_depths(tree, proofs):
    indices = action_indices(tree.root.board, (proof["action"] for proof in proofs), tree.root.slots)
    return {index: proof["depth"] for index, proof in zip(indices, proofs, strict=True)}


def _return_ratings(model, level, recorded, stats, cancelled, jobs, actor_view, forced_loss):
    """Evaluate the observed return without revealing it to the opening search."""
    _, reply = reservation_parts(_recorded_plan(recorded))
    tree, attack, search, selected, conditional_depth = yield from _replay_search(
        recorded["return_view"], level, model, cancelled, jobs, reply, reply, actor_view, forced_loss
    )
    stats["return_candidates"] = search["root_candidates"]
    stats["return_checkmate_nodes"] = attack.get("nodes", 0)
    stats["nodes"] += search["nodes"]
    for key in (
        "simulations",
        "raw_mcts_selected_visits",
        "tactical_nodes",
        "tactical_simulations",
        "tactical_selected_visits",
        "eligible_tactical_candidates",
    ):
        if key in search:
            stats["return_" + key] = search[key]
    depths = _proof_depths(tree, attack.get("proven_actions", ()))
    return _ratings(tree), tree.root_value(), depths, selected, conditional_depth, attack


def _actual(actual, known, board, ratings, checkmate_depths, played_options=None, *, pending_opening=None):
    if actual is None:
        return None
    action, followups = _recorded_action(actual)
    result = {
        "step": actual["step"],
        "through_step": actual["through_step"],
        "action": action,
        "followups": followups,
        "score": None,
        "q": None,
        "win_probability": None,
        "status": "unvisited" if actual["complete"] else "pending",
        "expected": action["action"] == "reserve" and "level" in action,
    }
    if action.get("card_id") is not None and action["card_id"] not in known:
        return dict(result, status="hidden", action=None, followups=[])
    if not actual["complete"] and pending_opening is not None:
        # The reservation itself is already recorded; its later return is not.
        # Use only the pre-draw opening rating, never a hypothetical return.
        rating = _rating_fields(pending_opening, pending_opening.get("checkmate_depth"))
        return dict(result, **rating, status="scored" if rating["score"] is not None else "unvisited")
    if actual["complete"]:
        plan = dict(action, followups=followups)
        (index,) = action_indices(board, (plan,), noble_slots(board))
        item = (played_options if played_options is not None else ratings).get(index)
        if item is not None and item.get("after_draw"):
            result["after_draw"] = True
            result["reservation_visits"] = item["reservation_visits"]
            result["reservation_q"] = item["reservation_q"]
            result["expected"] = (
                "level" in action
                and actual["return_view"]["players"][board["current_player"]]["reserved"][-1].get("id") is None
            )
        if item is not None:
            depth = item.get("checkmate_depth") if item.get("after_draw") else checkmate_depths.get(index)
            rating = _rating_fields(item, depth)
            result.update(rating, status="scored" if rating["score"] is not None else "unvisited")
    return result


def _replay_move(item, board, *, returning=False):
    move = item["action"]
    if returning:
        _, move = reservation_parts(move)
    text = explain_action(
        move,
        board,
        conditional_checkmate=item.get("conditional_checkmate"),
        checkmate_depth=item.get("conditional_checkmate_depth"),
    )
    for step in item.get("followups", ()):
        if step["action"] == "choose_noble":
            text += "，" + describe(step, board)
    fields = (
        "q",
        "score",
        "win_probability",
        "visits",
        "forced_win",
        "forced_loss",
        "checkmate_depth",
        "followups",
        "conditional_checkmate",
        "conditional_checkmate_depth",
    )
    return dict({key: item[key] for key in fields if key in item}, action=move, explanation=text)


def _replay_alternatives(options, board, *, returning=False):
    if not options:
        return []
    best = options[0]
    if best.get("forced_loss") or best["score"] is None or best["score"] <= -100.0:
        return []
    # Round to the same precision as action scores so the boundary stays inclusive.
    minimum = round(best["score"] - 2.0, 2)
    alternatives = []
    for item in options[1:]:
        # A high MCTS estimate is not a proof, even when it rounds to 100.
        if not item.get("forced_win") and (best.get("forced_win") or not item["visits"]):
            continue
        if item["score"] is None or item["score"] < minimum:
            continue
        alternatives.append(_replay_move(item, board, returning=returning))
        if len(alternatives) == 2:
            break
    return alternatives


def _reservation_reveal(opening, board, view):
    if "level" in opening:
        return view["players"][opening["player_id"]]["reserved"][-1].get("id")
    for tier, row in view["market"].items():
        for card in row:
            if card["id"] not in board["market"][tier]:
                return card["id"]
    return None


def analyze_position_steps(
    view, level=ANALYSIS_LEVEL, *, model=None, cancelled=None, actual_operation=None, previous_turn=None, jobs=1
):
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
        "alternatives": [],
        "stats": stats,
    }
    if view["phase"] == "finished":
        return dict(result, status="finished", win_rate=_win_rate(view))

    belief = view if actor == viewer else public_view(view)
    known = _known_cards(belief)
    check = None if cancelled is None else lambda: check_cancelled(cancelled)
    deferred = reserve_needs_return(belief)
    plan = None
    preferred = None
    if actual_operation is not None:
        move = operation_fields(actual_operation["action"])
        if move.get("card_id") is None or move["card_id"] in known:
            plan = _recorded_plan(actual_operation, deferred and move["action"] == "reserve")
            if actor == viewer:
                preferred = _recorded_plan(actual_operation) or plan
    forced_loss, previous_nodes = False, 0
    if previous_turn and previous_turn["actor"] != actor:
        if previous_turn.get("depth"):
            forced_loss = True
        else:
            previous_view = previous_turn["view"]
            opening = _recorded_plan(previous_turn["operation"])
            if opening and opening["action"] == "reserve" and previous_view["phase"] == "return_tokens":
                _, opening = reservation_parts(opening)
            forced_loss, previous_nodes = yield from played_win_steps(previous_view, opening, LIMITS[level], check)
    model = load_model() if model is None else model
    tree, attack, stats, selected, conditional_depth = yield from _replay_search(
        belief, level, model, cancelled, jobs, plan, preferred, actor == viewer, forced_loss
    )
    result["checkmate"] = {"attack": attack}
    result["stats"] = stats
    stats["nodes"] += previous_nodes
    root = tree.root
    board = root.board
    ratings = _ratings(tree, known)
    if forced_loss:
        for item in ratings.values():
            item["forced_loss"] = True
    slots = noble_slots(board)
    proofs = attack.get("proven_actions", ())
    checkmate_depths = _proof_depths(tree, proofs)
    root_depths = checkmate_depths.copy()
    returns = {}
    played_options = None
    if deferred:
        groups = _reservation_ratings(tree, ratings, proofs, forced_loss)
        for parent, group in groups.items():
            choices = [_entry(item["action"], item, checkmate_depths.get(i)) for i, item in group.items()]
            choices.sort(key=_variant_rank, reverse=True)
            returns[parent] = choices
            if choices[0].get("forced_win"):
                root_depths[parent] = choices[0]["checkmate_depth"]
    root_value = tree.root_value()
    # Other determinizations can contribute valid public ratings (e.g. pass),
    # but are not a basis for a definite recommendation in the first world.
    recommendable = set(root.actions) if actor != viewer else None
    del tree, root
    ranked = sorted(ratings, key=lambda index: _action_rank(ratings[index], index, root_depths.get(index), selected))
    # The actual flip only supplies the separate return decision.
    played_parent = None
    return_value = return_attack = None
    if deferred and plan and plan["action"] == "reserve" and actual_operation and actual_operation["complete"]:
        (played_parent,) = action_indices(board, (plan,), slots)
        if "return_view" in actual_operation:
            parent = ratings[played_parent]
            played_options = {}
            (
                reply_ratings,
                return_value,
                return_depths,
                return_selected,
                return_conditional,
                return_attack,
            ) = yield from _return_ratings(
                model, level, actual_operation, stats, cancelled, jobs, actor == viewer, forced_loss
            )
            return_order = {}
            for reply_id, rating in reply_ratings.items():
                move = _with_return(plan, rating["action"])
                (index,) = action_indices(board, (move,), slots)
                rating["forced_loss"] = forced_loss
                # A pre-draw universal proof is still valid, but any newly
                # discovered proof belongs exclusively to the observed return.
                depths = [d for d in (return_depths.get(reply_id), checkmate_depths.get(index)) if d is not None]
                depth = min(depths) if depths else None
                return_order[index] = _action_rank(rating, reply_id, depth, return_selected)
                played_options[index] = dict(
                    _entry(move, rating, depth, return_conditional if reply_id == return_selected else None),
                    after_draw=True,
                    reservation_visits=parent["visits"],
                    reservation_q=parent["q"],
                )
            result["return_options"] = [played_options[i] for i in sorted(played_options, key=lambda i: return_order[i])]
            stats["return_selected_visits"] = result["return_options"][0]["visits"]
        else:
            played_options = groups.get(played_parent, {})
    for index in ranked:
        item = _entry(
            ratings[index]["action"], ratings[index], root_depths.get(index), conditional_depth if index == selected else None
        )
        result["actions"].append(item)
        if index in returns:
            item["return_options"] = returns[index]

    recommendation_options = [
        (index, item)
        for index, item in zip(ranked, result["actions"], strict=True)
        if recommendable is None or index in recommendable
    ]
    if recommendation_options:
        index, candidate = recommendation_options[0]
        best = _replay_move(candidate, board)
        best["adaptive_return"] = deferred and best["action"]["action"] == "reserve" and index in checkmate_depths
        result["recommendation"] = best
        result["alternatives"] = _replay_alternatives([item for _, item in recommendation_options], board)
    else:
        result["status"] = "limited"
    stats["value"] = result["recommendation"]["score"] if result["recommendation"] else None
    stats["selected_visits"] = result["recommendation"]["visits"] if result["recommendation"] else 0

    card_ranks, deck_ranks = {}, {}
    for index, candidate in zip(ranked, result["actions"], strict=True):
        item = {key: value for key, value in candidate.items() if key != "return_options"}
        action = item["action"]
        cid, tier, kind = action.get("card_id"), action.get("level"), action["action"]
        rank = _action_rank(item, index, item.get("checkmate_depth"), None)
        if cid is not None:
            card = result["cards"].setdefault(cid, {"kind": "action", "best_action": kind, "alternatives": {}})
            alternatives = card["alternatives"]
            if kind not in alternatives or rank < card_ranks[cid, kind]:
                alternatives[kind] = item
                card_ranks[cid, kind] = rank
        elif tier is not None and (tier not in deck_ranks or rank < deck_ranks[tier]):
            result["decks"][str(tier)] = dict(item, kind="action", expected=True, samples=stats["samples"])
            deck_ranks[tier] = rank

    for cid, card in result["cards"].items():
        alternatives = card["alternatives"]
        purchase = alternatives.get("buy")
        if purchase is not None and "payment" not in purchase["action"]:
            action = dict(purchase["action"], payment=default_payment(board["players"][actor], cid))
            alternatives["buy"] = dict(purchase, action=action)
        top = min(alternatives, key=lambda option: card_ranks[cid, option])
        card.update(score=alternatives[top]["score"], best_action=top)

    # A human can pick a different take/return sequence that has the exact
    # same successor. Use its representative value and keep the chosen pickup.
    take_options, take_ranks = {}, {}
    takes = [move for move in legal_moves(board, distinct=False) if move["action"] == "take"]
    for index, move in zip(action_indices(board, takes, slots), takes, strict=True):
        depth = checkmate_depths.get(index)
        item = _entry(move, ratings[index], depth, conditional_depth if index == selected else None)
        key = bytes(move["tokens"].get(c, 0) for c in COLORS)
        # Match the main recommendation ordering, not the highest raw Q.
        rank = _action_rank(ratings[index], index, depth, selected)
        if key not in take_ranks or rank < take_ranks[key]:
            take_options[key] = item
            take_ranks[key] = rank
    result["take_options"] = list(take_options.values())
    pending_opening = None
    if deferred and plan and plan["action"] == "reserve" and actual_operation and not actual_operation["complete"]:
        (parent,) = action_indices(board, (plan,), slots)
        pending_opening = _entry(plan, ratings[parent], root_depths.get(parent))
    played = _actual(
        actual_operation, known, board, ratings, checkmate_depths, played_options, pending_opening=pending_opening
    )
    presented = played
    if played_parent is not None and played is not None:
        opening = _entry(plan, ratings[played_parent], root_depths.get(played_parent))
        presented = dict(played, opening=dict(opening, explanation=describe(plan, board)))
        if result.get("return_options") and actual_operation is not None:
            return_view = actual_operation["return_view"]
            best_return = result["return_options"][0]
            return_proof = {"status": CHECKMATE} if best_return.get("forced_win") else None
            result["return_decision"] = {
                "actual": _replay_move(played, return_view, returning=True),
                "recommendation": _replay_move(best_return, return_view, returning=True),
                "alternatives": _replay_alternatives(result["return_options"], return_view, returning=True),
                "revealed_card": _reservation_reveal(plan, board, return_view),
                "checkmate": {"attack": return_attack},
                "win_rate": _win_rate(return_view, return_value, attack=return_proof, forced_loss=forced_loss),
            }
    result["actual_operation"] = presented
    preferred_opening = attack.pop("preferred_opening", None)
    if preferred_opening is not None and result["actual_operation"] is not None:
        result["actual_operation"]["checkmate"] = preferred_opening
    result["root_value"] = root_value
    result["win_rate"] = _win_rate(view, root_value, attack=attack, forced_loss=forced_loss)
    stats["elapsed_ms"] = round((perf_counter() - started) * 1000)
    return result


def analyze_position(view, level=ANALYSIS_LEVEL, *, model=None, cancelled=None, actual_operation=None, previous_turn=None):
    steps = analyze_position_steps(
        view,
        level,
        model=model,
        cancelled=cancelled,
        actual_operation=actual_operation,
        previous_turn=previous_turn,
        jobs=search_jobs(),
    )
    return run_search(steps, None if cancelled is None else lambda: check_cancelled(cancelled))
