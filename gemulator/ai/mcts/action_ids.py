"""Stable policy indices for complete Gemulator turns."""

from gemulator.catalog import COLORS, TOKEN_COLORS
from gemulator.compat import combinations, zip
from gemulator.engine import _token_counts, default_payment, eligible_nobles, token_vector_code
from gemulator.rules import _MOVE_ORDER, _take_options, iter_legal_moves, legal_moves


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
_OTHER_MOVES = tuple(kind for kind in _MOVE_ORDER if kind != "take")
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


def indexed_moves(game, nobles):
    """Keep the take prefix compact until the search actually follows an edge."""
    player = game["players"][game["current_player"]]
    if game["phase"] != "action" or len(eligible_nobles(game)) > 1:
        # A choice of noble can add followups even to a pickup.
        moves = legal_moves(game)
        return (), moves, action_indices(game, moves, nobles)
    takes = _take_options(game["bank"], _token_counts(player["tokens"]))
    moves = tuple(iter_legal_moves(game, order=_OTHER_MOVES))
    actions = tuple(_TAKE_IDS[delta] for _, _, delta in takes) + action_indices(game, moves, nobles)
    return takes, moves, actions


def action_indices(game, moves, nobles):
    """Convert legal plans to unique action IDs before the policy is evaluated."""
    player = game["players"][game["current_player"]]
    market = {
        card: 4 * level + slot for level, tier in enumerate(("1", "2", "3")) for slot, card in enumerate(game["market"][tier])
    }
    reserved = {card: 12 + slot for slot, card in enumerate(player["reserved"])}
    defaults = {}
    result = []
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
            slot = reserved[card] if card in reserved else market[card]
            variant = 0
            if "payment" in move:
                if card not in defaults:
                    defaults[card] = default_payment(player, card)
                payment = move["payment"]
                replaced = bytes(defaults[card][color] - payment.get(color, 0) for color in COLORS)
                variant = _PAYMENT_ID[replaced]
            base = slot * _PAYMENT_COUNT + variant
        elif kind == "reserve":
            slot = 11 + move["level"] if "level" in move else market[move["card_id"]]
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
