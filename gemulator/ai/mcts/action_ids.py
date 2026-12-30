"""Stable policy indices for complete Gemulator turns."""

from gemulator.ai.canonical import canonical_board
from gemulator.ai.mcts.board import _CARD_IDS, _NOBLE_IDS, LEVELS
from gemulator.catalog import COLORS, TOKEN_COLORS
from gemulator.compat import combinations, zip
from gemulator.engine import (
    _CARD_BONUSES,
    _CARD_COSTS,
    _can_pass,
    _can_pay,
    _card_totals,
    _discounted_cost,
    _eligible_noble_ids,
    _token_counts,
    default_payment,
    token_vector_code,
)
from gemulator.rules import _nobles_by_bonus, _payments, _take_options, legal_moves


def _counts(indices, size):
    counts = [0] * size
    for index in indices:
        counts[index] += 1
    return tuple(counts)


def _distributions(colors, count):
    return tuple(
        _counts((index - offset for offset, index in enumerate(indices)), colors)
        for indices in combinations(range(colors + count - 1), count)
    )


_COLORS, _TOKENS = len(COLORS), len(TOKEN_COLORS)
_NOBLE_CHOICES = 4  # No explicit choice, or one of the three initial noble slots.
_BUY_SLOTS = tuple(range(12)) + (27, 28, 29)
_BUY_SLOT = {target: slot for slot, target in enumerate(_BUY_SLOTS)}
_PAYMENTS = tuple(vector for gold in range(6) for vector in _distributions(_COLORS, gold))
_PAYMENT_ID = {bytes(vector): index for index, vector in enumerate(_PAYMENTS)}
_PAYMENT_COUNT = len(_PAYMENTS)
_RESERVE_VARIANTS = 1 + _TOKENS  # No discard, or one token of a specific color.

_PICKUPS = tuple(_counts(indices, _TOKENS) for count in range(1, 4) for indices in combinations(range(_COLORS), count))
_PICKUPS += tuple(_counts((color, color), _TOKENS) for color in range(_COLORS))
_RETURNS_BY_COUNT = tuple(_distributions(_TOKENS, count) for count in range(4))
_EXCHANGES = tuple(
    sorted(
        {
            tuple(a - b for a, b in zip(pickup, returned, strict=True))
            for pickup in _PICKUPS
            for count in range(sum(pickup) + 1)
            for returned in _RETURNS_BY_COUNT[count]
        }
    )
)
# Each net component ranges from -3 to +2, so radix 8 keeps deltas distinct.
_UNITS = {color: 1 << (3 * i) for i, color in enumerate(TOKEN_COLORS)}


def _token_code(tokens):
    code = 0
    for color, amount in tokens.items():
        code += amount * _UNITS[color]
    return code


_RETURNS = tuple(vector for batch in _RETURNS_BY_COUNT[1:] for vector in batch)
_RETURN_ID = {token_vector_code(vector): index for index, vector in enumerate(_RETURNS)}

_RESERVE = len(_BUY_SLOTS) * _PAYMENT_COUNT
_TAKE = _RESERVE + 15 * _RESERVE_VARIANTS
_RETURN = _TAKE + len(_EXCHANGES)
_PASS = _RETURN + len(_RETURNS)
_CHOOSE_NOBLE = (_PASS + 1) * _NOBLE_CHOICES
# All unchanged take/return combinations share the zero-delta action ID.
_TAKE_IDS = {token_vector_code(vector): (_TAKE + index) * _NOBLE_CHOICES for index, vector in enumerate(_EXCHANGES)}
IDLE_TAKE = _TAKE_IDS[0]
_RESERVE_IDS = tuple((_RESERVE + slot * _RESERVE_VARIANTS) * _NOBLE_CHOICES for slot in range(15))
INDEXED_ACTIONS = _CHOOSE_NOBLE + 3
# Order of the checkpoint's noble rows, expressed in BGA IDs.
_NOBLE_ORDER = {nid: index for index, nid in enumerate(("n04", "n02", "n00", "n01", "n03", "n07", "n09", "n08", "n06", "n10"))}


def noble_slots(game, order=None):
    if order is None:
        active = list(game["nobles"]) + [n for player in game["players"] for n in player["nobles"]]
        order = sorted(active, key=_NOBLE_ORDER.__getitem__)
    return {noble: slot for slot, noble in enumerate(order)}


def repeated_takes(view):
    """Return legal take IDs that would reach a position for the third time."""
    history = view.get("take_history", ())
    if len(history) < 3:
        return set()
    actor = view["current_player"]
    players = view["players"]
    other = token_vector_code(_token_counts(players[1 - actor]["tokens"]))
    seen, repeated = set(), set()
    # The opponent moves next and their hand is unaffected by our exchange.
    for seat, hand, target in history:
        if seat == 1 - actor and hand == other:
            if target in seen:
                repeated.add(target)
            seen.add(target)
    if not repeated:
        return set()
    held = _token_counts(players[actor]["tokens"])
    current = token_vector_code(held)
    return {_TAKE_IDS[delta] for _, _, delta in _take_options(view["bank"], held) if current + delta in repeated}


def _card_slots(game, player):
    slots = {
        card: 4 * level + slot for level, tier in enumerate(("1", "2", "3")) for slot, card in enumerate(game["market"][tier])
    }
    for slot, card in enumerate(player["reserved"], 12):
        slots[card] = slot
    return slots


def observable_edges(board, actions, observer):
    """A blind purchase reveals the card and payment, never its rank in a sampled hand."""
    actor = board["current_player"]
    if actor == observer:
        return actions
    player = board["players"][actor]
    hand = player["reserved"]
    public = len(player.get("public_reserved", ()))
    if len(hand) == public:
        return actions
    # Canonical hands are public-first. Keep policy IDs for all observable slots.
    stride = _PAYMENT_COUNT * _NOBLE_CHOICES
    first = (12 + public) * stride
    end = _RESERVE * _NOBLE_CHOICES
    edges = None
    for i, action in enumerate(actions):
        if first <= action < end:
            if edges is None:
                edges = list(actions)
            slot, variant = divmod(action, stride)
            edges[i] = (hand[slot - 12], variant)
    return actions if edges is None else tuple(edges)


def legal_plan_key(game, slots):
    """Inputs to indexed_moves in the action phase, independent of hidden draws."""
    game = canonical_board(game)
    actor = game["current_player"]
    player = game["players"][actor]
    key = bytearray((actor,))
    key.extend(_token_counts(player["tokens"]))
    key.extend(_token_counts(game["bank"]))
    key.extend(_card_totals(tuple(player["cards"]))[0])
    for tier in LEVELS:
        row = game["market"][tier]
        key.append(len(row))
        for cid in row:
            key.append(_CARD_IDS[cid])
        key.append(int(bool(game["decks"][tier])))
    key.append(len(player["reserved"]))
    for cid in player["reserved"]:
        key.append(_CARD_IDS[cid])
    for nid in game["nobles"]:
        key.append(_NOBLE_IDS[nid] * _NOBLE_CHOICES + slots[nid])
    return bytes(key)


def indexed_moves(game, nobles, *, lazy=False):
    """Enumerate plans in canonical board order, optionally deferring non-take dictionaries."""
    game = canonical_board(game)
    actor = game["current_player"]
    player = game["players"][actor]
    owned = _card_totals(tuple(player["cards"]))[0]
    remaining = tuple(game["nobles"])
    if game["phase"] != "action" or len(_eligible_noble_ids(owned, remaining)) > 1:
        # A choice of noble can add followups even to a pickup.
        moves = legal_moves(game)
        return (), moves, action_indices(game, moves, nobles)
    held = _token_counts(player["tokens"])
    takes = tuple(_take_options(game["bank"], held))
    actions = [_TAKE_IDS[delta] for _, _, delta in takes]
    resources = tuple(owned[i] + held[i] for i in range(_COLORS))
    by_bonus = _nobles_by_bonus(owned, remaining) if remaining and max(owned) >= 2 else None
    rows = tuple(game["market"][tier] for tier in LEVELS) + (player["reserved"],)
    for level, row in enumerate(rows):
        for index, cid in enumerate(row):
            if not _can_pay(_CARD_COSTS[cid], resources, held[-1]):
                continue
            base = (4 * level + index) * _PAYMENT_COUNT * _NOBLE_CHOICES
            eligible = by_bonus[_CARD_BONUSES[cid]] if by_bonus else ()
            choices = tuple(1 + nobles[nid] for nid in eligible) if len(eligible) > 1 else (0,)
            for noble in choices:
                actions.append(base + noble)
            if held[-1]:
                # The first payment uses the most ordinary tokens and is implicit.
                payments = _payments(_discounted_cost(owned, cid), held)
                default = payments[0]
                for paid in payments[1:]:
                    variant = _PAYMENT_ID[bytes(default[i] - paid[i] for i in range(_COLORS))]
                    for noble in choices:
                        actions.append(base + variant * _NOBLE_CHOICES + noble)
    if len(player["reserved"]) < 3:
        # Market slots stay four apart even when a deck runs out.
        for level, row in enumerate(rows[:3]):
            start = 4 * level
            actions.extend(_RESERVE_IDS[start : start + len(row)])
        for level, tier in enumerate(LEVELS):
            if game["decks"][tier]:
                actions.append(_RESERVE_IDS[12 + level])
    if not actions and _can_pass(game, player):
        actions.append(_PASS * _NOBLE_CHOICES)
    moves = None if lazy else tuple(non_take_move(game, nobles, action) for action in actions[len(takes) :])
    return takes, moves, tuple(actions)


def non_take_move(game, nobles, action):
    """Decode a selected action-phase ID against the mover's observed board."""
    game = canonical_board(game)
    actor = game["current_player"]
    base, noble = divmod(action, _NOBLE_CHOICES)
    if base < _RESERVE:
        slot, variant = divmod(base, _PAYMENT_COUNT)
        player = game["players"][actor]
        card = game["market"][LEVELS[slot // 4]][slot % 4] if slot < 12 else player["reserved"][slot - 12]
        move = {"action": "buy", "player_id": actor, "card_id": card}
        if variant:
            payment = default_payment(player, card)
            for i, replaced in enumerate(_PAYMENTS[variant]):
                payment[COLORS[i]] -= replaced
                payment["gold"] += replaced
            move["payment"] = payment
        if noble:
            nid = next(nid for nid, slot in nobles.items() if slot == noble - 1)
            move["followups"] = [{"action": "choose_noble", "player_id": actor, "noble_id": nid}]
        return move
    if base < _TAKE:
        # Returning a token is a separate decision after the draw.
        slot = (base - _RESERVE) // _RESERVE_VARIANTS
        if slot < 12:
            return {"action": "reserve", "player_id": actor, "card_id": game["market"][LEVELS[slot // 4]][slot % 4]}
        return {"action": "reserve", "player_id": actor, "level": slot - 11}
    if base == _PASS:
        return {"action": "pass", "player_id": actor}
    raise ValueError("Unexpected non-take action ID.")


def action_indices(game, moves, nobles):
    """Convert legal plans to unique action IDs before the policy is evaluated."""
    game = canonical_board(game)
    player = game["players"][game["current_player"]]
    slots = _card_slots(game, player)
    result = []
    defaults = {}
    for move in moves:
        kind = move["action"]
        if kind == "choose_noble":
            result.append(_CHOOSE_NOBLE + nobles[move["noble_id"]])
            continue
        noble = 0
        for step in move.get("followups", ()):
            if step["action"] == "choose_noble":
                noble = 1 + nobles[step["noble_id"]]
                break
        if kind == "buy":
            card = move["card_id"]
            slot = slots[card]
            variant = 0
            if "payment" in move:
                if card not in defaults:
                    defaults[card] = default_payment(player, card)
                payment = move["payment"]
                replaced = bytes(defaults[card][color] - payment.get(color, 0) for color in COLORS)
                variant = _PAYMENT_ID[replaced]
            base = slot * _PAYMENT_COUNT + variant
        elif kind == "reserve":
            slot = 11 + move["level"] if "level" in move else slots[move["card_id"]]
            returned = move.get("return_tokens")
            variant = next((i for i, color in enumerate(TOKEN_COLORS, 1) if returned.get(color)), 0) if returned else 0
            base = _RESERVE + slot * _RESERVE_VARIANTS + variant
        elif kind == "take":
            delta = _token_code(move["tokens"])
            if "return_tokens" in move:
                delta -= _token_code(move["return_tokens"])
            result.append(_TAKE_IDS[delta] + noble)
            continue
        elif kind == "return_tokens":
            base = _RETURN + _RETURN_ID[_token_code(move["tokens"])]
        elif kind == "pass":
            base = _PASS
        else:
            raise ValueError(f"Cannot index MCTS action {kind}.")
        result.append(base * _NOBLE_CHOICES + noble)
    return tuple(result)
