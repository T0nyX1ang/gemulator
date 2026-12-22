"""Stable policy indices for complete Gemulator turns."""

from gemulator.ai.mcts.board import _CARD_IDS, _NOBLE_IDS, LEVELS
from gemulator.catalog import COLORS, TOKEN_COLORS
from gemulator.compat import combinations, zip
from gemulator.engine import (
    _buyable_cards,
    _can_pass,
    _card_totals,
    _eligible_noble_ids,
    _reservable_cards,
    _token_counts,
    default_payment,
    token_vector_code,
)
from gemulator.rules import _purchase_plans, _take_options, _with_noble_choices, legal_moves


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
ACTION_ENCODING = "gemulator-turns-v1"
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


def legal_plan_key(game, slots):
    """Inputs to indexed_moves in the action phase, independent of hidden draws."""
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


def indexed_moves(game, nobles):
    """Keep the take prefix compact until the search actually follows an edge."""
    actor = game["current_player"]
    player = game["players"][actor]
    owned = _card_totals(tuple(player["cards"]))[0]
    remaining = tuple(game["nobles"])
    if game["phase"] != "action" or len(_eligible_noble_ids(owned, remaining)) > 1:
        # A choice of noble can add followups even to a pickup.
        moves = legal_moves(game)
        return (), moves, action_indices(game, moves, nobles)
    held = _token_counts(player["tokens"])
    takes = _take_options(game["bank"], held)
    actions = [_TAKE_IDS[delta] for _, _, delta in takes]
    slots = _card_slots(game, player)
    purchases = _purchase_plans(actor, _buyable_cards(game, player), owned, held)
    moves = list(_with_noble_choices(purchases, actor, owned, remaining))
    if moves:
        _append_indices(moves, nobles, player, slots, actions)
    # No noble choice or return can be attached to these reservations.
    # Emit their fixed IDs directly, without decoding each new move again.
    for card in _reservable_cards(game, player, "reserve"):
        moves.append({"action": "reserve", "player_id": actor, "card_id": card})
        actions.append(_RESERVE_IDS[slots[card]])
    for level in _reservable_cards(game, player, "reserve_deck"):
        moves.append({"action": "reserve", "player_id": actor, "level": level})
        actions.append(_RESERVE_IDS[11 + level])
    if not actions and _can_pass(game, player):
        moves.append({"action": "pass", "player_id": actor})
        actions.append(_PASS * _NOBLE_CHOICES)
    return takes, tuple(moves), tuple(actions)


def action_indices(game, moves, nobles):
    """Convert legal plans to unique action IDs before the policy is evaluated."""
    player = game["players"][game["current_player"]]
    result = []
    _append_indices(moves, nobles, player, _card_slots(game, player), result)
    return tuple(result)


def _append_indices(moves, nobles, player, slots, result):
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
