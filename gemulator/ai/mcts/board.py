"""Entity inputs, observable positions, and reproducible draws."""

from gemulator.ai.canonical import canonical_board
from gemulator.catalog import CARDS, COLORS, NOBLES, TOKEN_COLORS
from gemulator.compat import lru_cache, zip
from gemulator.engine import _CARD_BONUSES, _CARD_COSTS, _card_totals, _discounted_cost, _token_counts, score

STATE_WIDTH = 324
LEVELS = ("1", "2", "3")
LEVEL_SIZES = (40, 30, 20)
LEVEL_STARTS = (195, 237, 279)
CARD_STARTS = tuple(range(18, 42, 8)) + tuple(range(54, 78, 8)) + tuple(range(78, 174, 8))
COLOR_STARTS = (0, 6, 12, 42, 48)
GLOBAL_INPUTS = (17, 53, 11, 47, 174, 175, 176, 5, 321, 322, 323)
GLOBAL_ENTITY = 0
COLOR_ENTITY = 1
RESERVED_ENTITY = 6
MARKET_ENTITY = 12
NOBLE_ENTITY = 24
DECK_ENTITY = 27
_PHASES = ("action", "return_tokens", "choose_noble", "finished")
_EMPTY_CARD = (0.0,) * 8
_HIDDEN_CARDS = tuple((0.0,) * 7 + (level / 3,) for level in (1, 2, 3))
_EMPTY_NOBLE = (0.0,) * 6
_POINTS = {cid: card["points"] for cid, card in CARDS.items()}
_CARD = {
    cid: (card["points"] / 5,) + tuple(n / 7 for n in _CARD_COSTS[cid]) + (_CARD_BONUSES[cid] / 5, card["level"] / 3)
    for cid, card in CARDS.items()
}
_NOBLE = {nid: (noble["points"] / 3,) + tuple(noble["requirements"][c] / 4 for c in COLORS) for nid, noble in NOBLES.items()}
_CARD_IDS = {cid: int(cid[1:]) + 1 for cid in CARDS}
_NOBLE_IDS = {nid: int(nid[1:]) + 1 for nid in NOBLES}
_MASK = {cid: 1 << (index - 1) for cid, index in _CARD_IDS.items()}
_LEVEL_CARDS = tuple(tuple(cid for cid, card in CARDS.items() if card["level"] == level) for level in (1, 2, 3))


@lru_cache(maxsize=4096)
def _card_mask(cards):
    mask = 0
    for cid in cards:
        mask |= _MASK[cid]
    return mask


def _write_slots(key, ids, slots, capacity):
    key.extend(ids[slot] for slot in slots)
    key.extend(b"\0" * (capacity - len(slots)))


def position_key(game, observer):
    """Encode the root observer's information, or public information when observer is None."""
    game = canonical_board(game)
    key = bytearray(
        (2 if observer is None else observer, game["current_player"], _PHASES.index(game["phase"]), game["final_round"])
    )
    key.extend(game["turn"].to_bytes(4, "little"))
    key.append(sum(1 << seat for seat in game["winners"]))
    key.extend(_token_counts(game["bank"]))

    for tier in LEVELS:
        _write_slots(key, _CARD_IDS, game["market"][tier], 4)
        key.append(len(game["decks"][tier]))
    _write_slots(key, _NOBLE_IDS, game["nobles"], 3)

    for seat, player in enumerate(game["players"]):
        key.extend(player["turns"].to_bytes(4, "little"))
        key.extend(_token_counts(player["tokens"]))
        key.extend(_card_mask(tuple(player["cards"])).to_bytes(12, "little"))
        _write_slots(key, _NOBLE_IDS, player["nobles"], 3)
        reserved = player["reserved"]
        public = player["public_reserved"]
        for cid in reserved:
            if cid in public:
                key.append(_CARD_IDS[cid] | 128)
            elif seat == observer:
                key.append(_CARD_IDS[cid])
            else:
                key.append(240 + CARDS[cid]["level"])
        key.extend(b"\0" * (3 - len(reserved)))
    return bytes(key)


def noble_entities(game, slots):
    """Map stable action IDs to the currently available noble entity rows."""
    game = canonical_board(game)
    rows = [-1, -1, -1]
    for row, nid in enumerate(game["nobles"], NOBLE_ENTITY):
        rows[slots[nid]] = row
    return tuple(rows)


@lru_cache(maxsize=1024)
def _chance(size, matches, draws):
    if not size or not matches or not draws:
        return 0.0
    misses = size - matches
    if misses < draws:
        return 1.0
    none = 1.0
    for i in range(draws):
        none *= (misses - i) / (size - i)
    return 1.0 - none


@lru_cache(maxsize=512)
def _pool_cards(level, mask):
    return tuple(cid for cid in _LEVEL_CARDS[level] if _MASK[cid] & mask)


@lru_cache(maxsize=512)
def _pool_distribution(level, mask):
    bonuses, points = [0] * 5, [0] * 6
    cards = _pool_cards(level, mask)
    for cid in cards:
        bonuses[_CARD_BONUSES[cid]] += 1
        points[_POINTS[cid]] += 1
    size = len(cards) or 1
    return tuple(n / size for n in bonuses + points)


@lru_cache(maxsize=128)
def _discounted_rows(level, bonuses):
    """Discount and prestige efficiency are shared across hands and deck samples."""
    rows = {}
    for cid in _LEVEL_CARDS[level]:
        costs = _discounted_cost(bonuses, cid)
        nonzero = tuple((i, cost) for i, cost in enumerate(costs) if cost)
        rows[cid] = nonzero, min(5.0, _POINTS[cid] / max(1, sum(costs)))
    return rows


@lru_cache(maxsize=1024)
def _reach(level, mask, draws, bonuses, held):
    cards = _pool_cards(level, mask)
    if not cards:
        return (0.0,) * 15
    rows = _discounted_rows(level, bonuses)
    reachable, by_color = [0] * 4, [0] * 5
    missing, efficiency = 0, 0.0
    for cid in cards:
        costs, card_efficiency = rows[cid]
        colored = 0
        for i, cost in costs:
            gap = cost - held[i]
            if gap > 0:
                colored += gap
                by_color[i] += gap
        distance = colored - held[5] if colored > held[5] else 0
        missing += distance
        efficiency += card_efficiency
        if distance < 4:
            reachable[distance] += 1
    for i in range(1, 4):
        reachable[i] += reachable[i - 1]
    count = len(cards)
    distance_scale = 15 * count
    return (
        tuple(n / count for n in reachable)
        + tuple(_chance(count, n, draws) for n in reachable)
        + tuple(n / distance_scale for n in by_color)
        + (missing / distance_scale, efficiency / (5 * count))
    )


def encode_entity_board(game):
    """Encode a sampled engine board using only the acting seat's information."""
    game = canonical_board(game)
    actor = game["current_player"]
    players = (game["players"][actor], game["players"][1 - actor])
    tokens = tuple(_token_counts(player["tokens"]) for player in players)
    discounts = tuple(_card_totals(tuple(player["cards"]))[0] for player in players)
    hidden = [[], [], []]
    state = [game["bank"][c] / 7 for c in TOKEN_COLORS]
    for seat, player in enumerate(players):
        state.extend(n / 10 for n in tokens[seat] + discounts[seat])
        state.append(score(player) / 15)
        for cid in player["reserved"]:
            if seat == 1 and cid not in player["public_reserved"]:
                level = CARDS[cid]["level"]
                hidden[level - 1].append(cid)
                state.extend(_HIDDEN_CARDS[level - 1])
            else:
                state.extend(_CARD[cid])
        state.extend(_EMPTY_CARD * (3 - len(player["reserved"])))
    for tier in LEVELS:
        row = game["market"][tier]
        for cid in row:
            state.extend(_CARD[cid])
        state.extend(_EMPTY_CARD * (4 - len(row)))
    deck_sizes = tuple(len(game["decks"][tier]) for tier in LEVELS)
    state.extend(n / 40 for n in deck_sizes)
    for nid in game["nobles"]:
        state.extend(_NOBLE[nid])
    state.extend(_EMPTY_NOBLE * (3 - len(game["nobles"])))
    for level, tier in enumerate(LEVELS):
        mask = _card_mask(tuple(game["decks"][tier])) | _card_mask(tuple(hidden[level]))
        state.append(len(hidden[level]) / 3)
        state.extend(_pool_distribution(level, mask))
        for seat in range(2):
            state.extend(_reach(level, mask, min(3, deck_sizes[level]), discounts[seat], tokens[seat]))
    state.extend((float(actor), float(game["phase"] == "return_tokens"), float(game["phase"] == "choose_noble")))
    return tuple(state)


def _card_inputs(card):
    cost = card[1:6]
    visible = any(card[:6])
    hue = int(round(card[6] * 5)) if visible else -1
    bonus = tuple(float(i == hue) for i in range(5))
    features = (
        float(bool(card[7])),
        float(visible),
        float(bool(card[7]) and not visible),
        card[0],
        card[7],
        sum(cost) / 2,
        max(cost),
        sum(value > 0 for value in cost) / 5,
    )
    return cost, bonus, features


_CARD_INPUTS = {card: _card_inputs(card) for card in tuple(_CARD.values()) + _HIDDEN_CARDS + (_EMPTY_CARD,)}


def entity_inputs(state):
    """Route the 324 values into shared encoders and their color links."""
    if len(state) != STATE_WIDTH:
        raise ValueError("The entity model expects 324 position features.")
    card_rows = []
    for i in CARD_STARTS:
        card = tuple(state[i : i + 8])
        inputs = _CARD_INPUTS.get(card)
        card_rows.append(_card_inputs(card) if inputs is None else inputs)
    costs, card_bonuses, card_features = zip(*card_rows, strict=True)
    nobles = tuple(state[i : i + 6] for i in range(177, 195, 6))
    requirements = tuple(noble[1:] for noble in nobles)
    color_rows = zip(zip(*costs, strict=True), zip(*card_bonuses, strict=True), zip(*requirements, strict=True), strict=True)
    color_features = tuple(
        tuple(state[start + i] for start in COLOR_STARTS)
        + costs_for_color
        + bonuses_for_color
        + requirements_for_color
        + tuple(state[start + 1 + i] for start in LEVEL_STARTS)
        + tuple(state[start + 20 + i] - state[start + 35 + i] for start in LEVEL_STARTS)
        for i, (costs_for_color, bonuses_for_color, requirements_for_color) in enumerate(color_rows)
    )
    global_features = tuple(state[i] for i in GLOBAL_INPUTS)
    return color_features, card_features, costs, card_bonuses, nobles, requirements, deck_inputs(state), (global_features,)


def deck_inputs(state):
    decks = []
    for level, start in enumerate(LEVEL_STARTS):
        pool = state[start : start + 42]
        count = state[174 + level] * 40
        hidden = pool[0]
        denominator = LEVEL_SIZES[level]
        decks.append(
            ((count + hidden * 3) / denominator, hidden, count / denominator) + pool[6:20] + pool[25:35] + pool[40:42]
        )
    return tuple(decks)


# Partition the card IDs to preserve the seeded draw order within each tier.
_DECK_SLOT = {
    f"c{first + index:02d}": divmod(index, width) for first, width in ((0, 8), (40, 6), (70, 4)) for index in range(5 * width)
}


@lru_cache(maxsize=4096)
def _deck_draw(cards):
    masks = [0] * 5
    for card in cards:
        group, bit = _DECK_SLOT[card]
        masks[group] |= 128 >> bit
    return int.from_bytes(bytes(masks), "little"), tuple(sorted(cards, key=_DECK_SLOT.__getitem__))


def draw_level(game, move):
    """Return the tier from which this action will draw, if any."""
    action, cid = move["action"], move.get("card_id")
    if action == "reserve" and cid is None:
        return str(move["level"])
    if action in ("buy", "reserve") and cid not in game["players"][game["current_player"]]["reserved"]:
        return str(CARDS[cid]["level"])
    return None


def prepare_draw(game, level, seed):
    """Put the sampled card on top without changing the parent deck."""
    if level is None:
        return game
    deck = game["decks"][level]
    if len(deck) <= 1:
        return game
    mask, order = _deck_draw(tuple(deck))
    counter = mask * 4 + int(level) - 1
    card = order[_draw_index(seed, counter, len(deck))]
    return _with_draw_card(game, level, card)


def _with_draw_card(game, level, card):
    """Put a selected draw on top without modifying the parent board."""
    deck = game["decks"][level]
    if card == deck[-1]:
        return game
    decks = game["decks"].copy()
    decks[level] = [c for c in deck if c != card] + [card]
    return dict(game, decks=decks)


def _draw_index(seed, counter, count):
    # SplitMix64 finalization, with the checkpoint's seed/counter convention.
    mask = (1 << 64) - 1
    value = (seed * 0x9E3779B97F4A7C15 + counter) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return (value ^ (value >> 31)) % count
