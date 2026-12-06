"""Bounded AND/OR proofs using only the proving player's information."""

from gemulator.ai.bruteforce import _SecondSeatReplies
from gemulator.catalog import CARDS, COLORS, NOBLES, TOKEN_COLORS
from gemulator.compat import perf_counter
from gemulator.engine import (
    _CARD_COSTS,
    NOBLE_POINTS,
    TARGET_SCORE,
    _card_totals,
    _eligible_noble_ids,
    affordable,
    legal_actions,
    score,
)
from gemulator.rules import (
    advance,
    describe,
    iter_legal_moves,
    position_from_decks,
    public_view,
    reservations,
    unseen_cards_by_level,
)

MATE, NO_MATE, UNKNOWN, SKIPPED = "mate", "no_mate", "unknown", "skipped"
TIERS = ("1", "2", "3")
_PHASES = ("action", "return_tokens", "choose_noble")
_ORDER = ("buy", "reserve", "take", "reserve_deck", "pass")
_ATTACK_ORDER = ("buy", "take", "reserve", "reserve_deck", "pass")
_CARD_ID = {cid: int(cid[1:]) for cid in CARDS}
_CARD_POINTS = {cid: card["points"] for cid, card in CARDS.items()}
_CARD_TIER = {cid: str(card["level"]) for cid, card in CARDS.items()}
_NOBLE_ID = {nid: int(nid[1:]) for nid in NOBLES}
_MAX_CARD_POINTS = max(_CARD_POINTS.values())


def move_key(move):
    """An identity for a complete turn independent of dictionary key order."""
    noble = next((step["noble_id"] for step in move.get("followups", ())), move.get("noble_id"))
    resources = tuple(tuple(move[field].get(color, 0) for color in TOKEN_COLORS) if field in move else ()
                      for field in ("tokens", "payment", "return_tokens"))
    return (move["action"], move.get("card_id"), move.get("level"), noble) + resources


class _Limit(Exception):
    pass


class _Position:
    """One engine board plus each tier's pool of indistinguishable unknown cards.

    ``hidden`` records which concrete reservations merely stand for the
    defender's unknown slots. Their assigned identities have no strategic
    meaning and may be swapped with a card in the corresponding deck.
    """

    def __init__(self, board, pools, hidden, pool_key=None):
        self.board = board
        self.pools = pools
        self.hidden = hidden
        self.pool_key = pool_key if pool_key is not None else b"\xff".join(
            bytes(_CARD_ID[cid] for cid in pools[tier]) for tier in TIERS)
        self.final_replies = None

    def swapped(self, defender, slot, deck_card):
        board = self.board
        tier = _CARD_TIER[slot]
        deck = board["decks"][tier].copy()
        deck[deck.index(deck_card)] = slot
        decks = board["decks"].copy()
        decks[tier] = deck
        players = board["players"].copy()
        held = players[defender]["reserved"].copy()
        held[held.index(slot)] = deck_card
        players[defender] = dict(players[defender], reserved=held)
        return _Position(dict(board, players=players, decks=decks),
                         self.pools, tuple(deck_card if cid == slot else cid for cid in self.hidden), self.pool_key)

    def key(self, remaining):
        board = self.board
        data = bytearray((remaining, board["current_player"], _PHASES.index(board["phase"]), board["final_round"]))
        data.extend(bytes(board["bank"][c] for c in TOKEN_COLORS))
        data.extend(bytes(sorted(_NOBLE_ID[nid] for nid in board["nobles"])))
        data.append(255)
        for tier in TIERS:
            data.append(len(board["decks"][tier]))
            data.extend(bytes(sorted(_CARD_ID[cid] for cid in board["market"][tier])))
            data.append(255)
        for player in board["players"]:
            owned, points = _card_totals(tuple(player["cards"]))
            data.extend(bytes(player["tokens"][c] for c in TOKEN_COLORS))
            data.extend(bytes(owned + (points + NOBLE_POINTS * len(player["nobles"]), len(player["cards"]))))
            data.extend(bytes(sorted(_CARD_ID[cid] for cid in player["reserved"] if cid not in self.hidden)))
            data.append(255)
        return bytes(data) + self.pool_key


def _position(view, attacker):
    public = public_view(view)
    if view["viewer"] == attacker:
        public["players"][attacker] = view["players"][attacker]
    if any(cid is None for _, cid in reservations(public["players"][attacker])):
        return None, "attacker_private_cards"
    pools = {tier: tuple(cards) for tier, cards in unseen_cards_by_level(public).items()}
    defender = 1 - attacker
    unknown = reservations(public["players"][defender])
    for tier in TIERS:
        slots = sum(str(level) == tier and cid is None for level, cid in unknown)
        if len(pools[tier]) != view["deck_counts"][tier] + slots:
            return None, "incomplete_inventory"
    board = position_from_decks(public, {tier: list(cards) for tier, cards in pools.items()})
    reserved = board["players"][defender]["reserved"]
    hidden = tuple(reserved[i] for i, (_, cid) in enumerate(unknown) if cid is None)
    return _Position(board, pools, hidden), None


def _visible(board):
    return [cid for tier in TIERS for cid in board["market"][tier]]


def _potential_score(position, seat, turns):
    """Optimistic reach bound with free bank access and no spending or discards."""
    board = position.board
    player = board["players"][seat]
    owned, _ = _card_totals(tuple(player["cards"]))
    known = _visible(board) + player["reserved"]
    hidden_tiers = {_CARD_TIER[cid] for cid in player["reserved"] if cid in position.hidden}
    for tier in hidden_tiers:
        known.extend(position.pools[tier])
    resources = tuple(owned[i] + player["tokens"][color] for i, color in enumerate(COLORS))
    gold = player["tokens"]["gold"]

    def best(cards, extra):
        points = 0
        for cid in cards:
            value = _CARD_POINTS[cid]
            if value <= points:
                continue
            costs = _CARD_COSTS[cid]
            if sum(max(0, costs[i] - have) for i, have in enumerate(resources)) <= gold + extra:
                points = value
        return points

    available_later = known + [cid for tier in TIERS for cid in position.pools[tier]]
    first = known if board["current_player"] == seat else available_later
    gain = 0 if board["current_player"] == seat and board["phase"] != "action" else best(first, 0)
    for turn in range(1, turns):
        # Each earlier complete move adds at most three usable resources.
        gain += best(available_later, 3 * turn)
    nobles = sum(sum(max(0, NOBLES[nid]["requirements"][color] - owned[i]) for i, color in enumerate(COLORS)) <= turns
                 for nid in board["nobles"])
    return score(player) + gain + min(turns, nobles) * NOBLE_POINTS


def _required(board, attacker):
    return max(0 if board["final_round"] else TARGET_SCORE, score(board["players"][1 - attacker]))


def _could_reach(position, attacker, remaining):
    board = position.board
    required = _required(board, attacker)
    ceiling = score(board["players"][attacker]) + _MAX_CARD_POINTS * remaining
    ceiling += NOBLE_POINTS * min(remaining, len(board["nobles"]))
    return ceiling >= required and (remaining > 2 or _potential_score(position, attacker, remaining) >= required)


def _final_plans(board, attacker):
    player = board["players"][attacker]
    owned, _ = _card_totals(tuple(player["cards"]))
    nobles, points, need = tuple(board["nobles"]), score(player), _required(board, attacker)
    if points + NOBLE_POINTS * bool(_eligible_noble_ids(owned, nobles)) >= need:
        return iter_legal_moves(board, order=_ORDER)
    if board["phase"] != "action":
        return ()
    eligible = {color: NOBLE_POINTS * bool(_eligible_noble_ids(
        tuple(count + (i == index) for i, count in enumerate(owned)), nobles)) for index, color in enumerate(COLORS)}
    cards = {cid for cid in _visible(board) + player["reserved"]
             if points + _CARD_POINTS[cid] + eligible[CARDS[cid]["bonus"]] >= need}
    return iter_legal_moves(board, order=("buy",), buy_cards=cards) if cards else ()


def _step(move, reveal=None):
    return {"action": move} if reveal is None else {"action": move, "reveal": reveal}


class _Search:
    def __init__(self, attacker, max_nodes, time_limit, check_cancelled):
        self.attacker = attacker
        self.defender = 1 - attacker
        self.max_nodes = max_nodes
        self.time_limit = time_limit
        self.check_cancelled = check_cancelled
        self.started = perf_counter()
        self.nodes = 0
        self.memo = {}

    def tick(self):
        if self.check_cancelled is not None:
            self.check_cancelled()
        if self.max_nodes and self.nodes >= self.max_nodes:
            raise _Limit("nodes")
        if self.time_limit and self.nodes % 8 == 0 and perf_counter() - self.started >= self.time_limit:
            raise _Limit("time")
        self.nodes += 1

    def plans(self, position, remaining):
        board = position.board
        if board["current_player"] == self.attacker:
            moves = _final_plans(board, self.attacker) if remaining == 1 else iter_legal_moves(board, order=_ATTACK_ORDER)
            for move in moves:
                yield position, move
            return
        if not position.hidden or board["phase"] != "action":
            for move in iter_legal_moves(board, order=_ORDER):
                yield position, move
            return

        for move in iter_legal_moves(board, order=("buy",)):
            if move["card_id"] not in position.hidden:
                yield position, move

        harmless_assignment = True
        has_hidden_buy = False
        player = board["players"][self.defender]
        for tier in TIERS:
            slots = [cid for cid in position.hidden if _CARD_TIER[cid] == tier]
            if not slots:
                continue
            harmless = 0
            for cid in position.pools[tier]:
                if not affordable(player, cid):
                    harmless += 1
                    continue
                has_hidden_buy = True
                assigned = position if cid in slots else position.swapped(self.defender, slots[0], cid)
                for move in iter_legal_moves(assigned.board, order=("buy",), buy_cards=(cid,)):
                    yield assigned, move
            harmless_assignment = harmless_assignment and harmless >= len(slots)

        for move in iter_legal_moves(board, order=("reserve", "take", "reserve_deck")):
            yield position, move
        available = legal_actions(board)
        if harmless_assignment and not (available["take"] or available["reserve"] or available["reserve_deck"] or
                                       any(cid not in position.hidden for cid in available["buy"])):
            if has_hidden_buy:
                # A forced pass would tell the attacker that none of these slots
                # is affordable. Do not treat that narrower belief as refuted.
                yield position, None
            else:
                for move in iter_legal_moves(board, order=("pass",)):
                    yield position, move

    def outcomes(self, position, move):
        board = position.board
        actor, kind, cid = board["current_player"], move["action"], move.get("card_id")
        hidden = position.hidden
        if kind == "buy" and cid in hidden:
            tier = _CARD_TIER[cid]
            pools = position.pools.copy()
            pools[tier] = tuple(card for card in pools[tier] if card != cid)
            yield _Position(advance(board, move), pools, tuple(card for card in hidden if card != cid)), None
            return

        blind = kind == "reserve" and cid is None
        tier = str(move["level"]) if blind else _CARD_TIER.get(cid)
        draws = tier is not None and board["decks"][tier] and (blind or cid in board["market"][tier])
        if not draws:
            yield _Position(advance(board, move), position.pools, hidden, position.pool_key), None
        elif blind and actor == self.defender:
            after = advance(board, move)
            yield _Position(after, position.pools, hidden + (board["decks"][tier][-1],), position.pool_key), None
        else:
            for card in position.pools[tier]:
                assigned = position.swapped(self.defender, card, board["decks"][tier][-1]) if card in hidden else position
                source = assigned.board
                deck = source["decks"][tier]
                if card != deck[-1]:
                    decks = source["decks"].copy()
                    decks[tier] = [cid for cid in deck if cid != card] + [card]
                    source = dict(source, decks=decks)
                pools = position.pools.copy()
                pools[tier] = tuple(cid for cid in pools[tier] if cid != card)
                yield _Position(advance(source, move), pools, assigned.hidden), card

    def after(self, position, move, remaining):
        self.tick()
        if move is None:
            return UNKNOWN, ()
        board = position.board
        attacking = board["current_player"] == self.attacker
        if attacking and remaining == 1:
            # Once the attacker has used its last turn, the only live branch is
            # the second seat's final reply. Its score test covers all draws.
            after = advance(board, move)
            if self.attacker == 1:
                won = after["phase"] == "finished" and after["winners"] == [self.attacker]
            elif after["final_round"]:
                if position.final_replies is None:
                    position.final_replies = _SecondSeatReplies(board, position.pools)
                won = not position.final_replies.can_prevent_win(after, move.get("card_id"))
            else:
                won = False
            return (MATE if won else NO_MATE), (_step(move),)

        # The last defender reply cannot change the winner by drawing a card.
        if board["final_round"] and board["current_player"] == 1:
            won = advance(board, move)["winners"] == [self.attacker]
            return (MATE if won else NO_MATE), (_step(move),)

        result, line = MATE, ()
        for child, reveal in self.outcomes(position, move):
            verdict, continuation = self.node(child, remaining - attacking)
            if verdict == NO_MATE:
                return NO_MATE, (_step(move, reveal),) + continuation
            if verdict == UNKNOWN:
                result = UNKNOWN
            elif len(continuation) + 1 > len(line):
                line = (_step(move, reveal),) + continuation
        return result, line

    def _last_reply_cut(self, position):
        board = position.board
        if board["final_round"] or board["phase"] != "action":
            return False
        attacker, defender = board["players"][self.attacker], board["players"][self.defender]
        market = _visible(board)
        points = score(attacker)
        guaranteed, best, second = 0, 0, 0
        for cid in market + attacker["reserved"]:
            total = points + _CARD_POINTS[cid]
            if total < TARGET_SCORE or not affordable(attacker, cid):
                continue
            if total > best:
                second, best = best, total
            else:
                second = max(second, total)
            if cid in attacker["reserved"] or (len(defender["reserved"]) == 3 and not affordable(defender, cid)):
                guaranteed = max(guaranteed, total)
        guaranteed = max(guaranteed, second)
        if guaranteed < TARGET_SCORE:
            return False
        reach = _potential_score(position, self.defender, 1)
        if self.attacker == 0:
            return reach < TARGET_SCORE and guaranteed > _potential_score(position, self.defender, 2)
        return guaranteed > reach

    def node(self, position, remaining):
        self.tick()
        board = position.board
        if board["phase"] == "finished":
            return (MATE if board["winners"] == [self.attacker] else NO_MATE), ()
        attacking = board["current_player"] == self.attacker
        if not remaining or not _could_reach(position, self.attacker, remaining):
            return NO_MATE, ()
        key = position.key(remaining)
        cached = self.memo.get(key)
        if cached is not None:
            return cached
        if not attacking and remaining == 1 and self._last_reply_cut(position):
            verdict, line = MATE, ()
            # Choose a sample continuation; the bound above covers every reply.
            move = next(iter_legal_moves(board, order=_ORDER), None)
            if move is not None:
                child, reveal = next(self.outcomes(position, move))
                try:
                    result, continuation = self.node(child, remaining)
                except _Limit:
                    result = UNKNOWN
                if result == MATE:
                    line = (_step(move, reveal),) + continuation
        else:
            verdict, line, examined = (NO_MATE if attacking else MATE), (), False
            for assigned, move in self.plans(position, remaining):
                examined = True
                result, continuation = self.after(assigned, move, remaining)
                if (attacking and result == MATE) or (not attacking and result == NO_MATE):
                    verdict, line = result, continuation
                    break
                if result == UNKNOWN:
                    verdict = UNKNOWN
                elif len(continuation) > len(line):
                    line = continuation
            if not attacking and not examined:
                verdict = UNKNOWN
        if verdict != UNKNOWN:
            self.memo[key] = (verdict, line)
        return verdict, line


def _annotated(line):
    return [dict(step, explanation=describe(step["action"])) for step in line]


def solve_mate(view, attacker=None, *, max_depth=4, min_depth=1, max_nodes=12000, time_limit=0.35,
               classify=False, check_cancelled=None):
    """Prove a sole win within the given number of the attacker's complete turns.

    Missing evidence and search limits are reported as unknown. With
    ``classify``, a root action is listed whenever it was proven within budget.
    At a defender root, a refuting move can depend on a favorable public refill.
    """
    if not 1 <= min_depth <= max_depth <= 64 or max_nodes < 0 or time_limit < 0:
        raise ValueError("Invalid mate search limits")
    actor = view["current_player"]
    attacker = actor if attacker is None else attacker
    if attacker not in (0, 1):
        raise ValueError("Invalid proving seat")
    search = _Search(attacker, max_nodes, time_limit, check_cancelled)
    result = {"attacker": attacker, "status": UNKNOWN, "max_depth": max_depth, "checked_depth": 0,
              "depth": None, "line": [], "proven_actions": [], "refutation": None}
    if view["phase"] == "finished":
        won = view["winners"] == [attacker]
        return dict(result, status=MATE if won else NO_MATE, depth=0 if won else None, complete=True, nodes=0, elapsed_ms=0)
    position, reason = _position(view, attacker)
    if position is None:
        return dict(result, reason=reason, complete=False, nodes=0, elapsed_ms=0)

    attacking = actor == attacker
    proofs = {}
    try:
        for depth in range(min_depth, max_depth + 1):
            search.tick()
            if not _could_reach(position, attacker, depth):
                result.update(status=NO_MATE, checked_depth=depth, complete=True)
                continue
            result.update(status=UNKNOWN, complete=False, refutation=None)
            proved, refuted, unresolved = False, False, False
            longest = ()
            for assigned, move in search.plans(position, depth):
                key = move_key(move) if move is not None else None
                earlier = proofs.get(key)
                verdict, line = ((MATE, earlier["line"]) if earlier is not None else search.after(assigned, move, depth))
                if verdict == MATE:
                    proved = True
                    if earlier is None:
                        proofs[key] = {"action": move, "depth": depth, "line": line}
                    if attacking and result["status"] != MATE:
                        result.update(status=MATE, depth=depth, line=_annotated(line))
                    if len(line) > len(longest):
                        longest = line
                    if attacking and not classify:
                        break
                elif verdict == NO_MATE:
                    refuted = True
                    if not attacking and result["refutation"] is None:
                        result.update(status=NO_MATE, checked_depth=depth, refutation=_annotated(line)[0])
                    if not attacking and not classify:
                        break
                else:
                    unresolved = True
            if (attacking and proved) or (not attacking and not refuted and not unresolved and proved):
                result.update(status=MATE, depth=depth, complete=not classify or not unresolved)
                if not attacking:
                    result["line"] = _annotated(longest)
                break
            if not unresolved or (not attacking and refuted):
                result.update(status=NO_MATE, checked_depth=depth, complete=not unresolved)
    except _Limit as error:
        result.update(reason=str(error), complete=False)
        if result["status"] != MATE and result["checked_depth"] < max_depth:
            result["status"] = UNKNOWN
    if result["status"] == UNKNOWN and "reason" not in result:
        result["reason"] = "hidden_information"
    result["proven_actions"] = [{"action": item["action"], "depth": item["depth"]} for item in proofs.values()]
    result.update(nodes=search.nodes, elapsed_ms=round((perf_counter() - search.started) * 1000))
    return result
