"""MCTS board encoding, draw simulation, and training symmetries."""

from gemulator.ai.mcts.action_ids import noble_slots, permute_action_indices
from gemulator.catalog import CARDS, COLORS, NOBLES, TOKEN_COLORS
from gemulator.compat import lru_cache
from gemulator.engine import _card_totals

ROWS, COLUMNS = 56, 7
TIERS = ("1", "2", "3")

# Compatibility indices, expressed in Gemulator's existing catalog IDs.
# The checkpoint uses its own deck bit positions, independent of catalog order.
_DECK_IDS = (
    ((15, 13, 14, 11, 12, 9, 10, 16), (39, 37, 38, 35, 36, 33, 34, 40),
     (7, 5, 6, 3, 4, 1, 2, 8), (23, 21, 22, 19, 20, 17, 18, 24), (31, 29, 30, 27, 28, 25, 26, 32)),
    ((47, 48, 51, 49, 50, 52), (65, 66, 69, 68, 67, 70),
     (41, 42, 45, 44, 43, 46), (53, 54, 57, 56, 55, 58), (60, 59, 63, 62, 61, 64)),
    ((75, 76, 77, 78), (87, 88, 89, 90), (71, 72, 73, 74), (79, 80, 81, 82), (83, 84, 85, 86)),
)
_DECK_SLOT = {f"c{number:03d}": (group, bit) for tier in _DECK_IDS
              for group, cards in enumerate(tier) for bit, number in enumerate(cards)}
_COST = {cid: tuple(card["cost"][c] for c in COLORS) for cid, card in CARDS.items()}
_CARD = {cid: bytes(_COST[cid] + (0, 0) + tuple(int(c == card["bonus"]) for c in COLORS) + (0, card["points"]))
         for cid, card in CARDS.items()}
_NOBLE = {nid: bytes(tuple(noble["requirements"][c] for c in COLORS) + (0, noble["points"]))
          for nid, noble in NOBLES.items()}


@lru_cache(maxsize=4096)
def _deck_layout(cards):
    counts, masks = [0] * 7, [0] * 7
    for card in cards:
        group, bit = _DECK_SLOT[card]
        counts[group] += 1
        masks[group] |= 128 >> bit
    return bytes(counts + masks), tuple(sorted(cards, key=lambda cid: _DECK_SLOT[cid]))


def encode_board(game, noble_order=None):
    """Return the checkpoint's signed-int8 56×7 input as 392 packed bytes."""
    noble_indices = noble_slots(game, noble_order)
    board = bytearray(ROWS * COLUMNS)
    players, actor = game["players"], game["current_player"]
    board[:6] = bytes(game["bank"][c] for c in TOKEN_COLORS)
    board[6] = sum(p["turns"] for p in players) % 256
    for tier, level in enumerate(TIERS):
        for slot, card in enumerate(game["market"][level]):
            offset = (1 + 8 * tier + 2 * slot) * COLUMNS
            board[offset:offset + 14] = _CARD[card]
        offset = (25 + 2 * tier) * COLUMNS
        board[offset:offset + 14] = _deck_layout(tuple(game["decks"][level]))[0]
    for nid in game["nobles"]:
        offset = (31 + noble_indices[nid]) * COLUMNS
        board[offset:offset + 7] = _NOBLE[nid]
    for relative, seat in enumerate((actor, 1 - actor)):
        player = players[seat]
        offset = (34 + relative) * COLUMNS
        board[offset:offset + 6] = bytes(player["tokens"][c] for c in TOKEN_COLORS)
        for nid in player["nobles"]:
            offset = (36 + 3 * relative + noble_indices[nid]) * COLUMNS
            board[offset:offset + 7] = _NOBLE[nid]
        owned, points = _card_totals(tuple(player["cards"]))
        offset = (42 + relative) * COLUMNS
        board[offset:offset + 7] = bytes(owned + (0, points))
        for slot, card in enumerate(player["reserved"]):
            offset = (44 + 6 * relative + 2 * slot) * COLUMNS
            board[offset:offset + 14] = _CARD[card]
    return bytes(board)


def prepare_draw(game, move, seed):
    """Put the universe's chosen card where Gemulator will draw it."""
    action, cid = move["action"], move.get("card_id")
    if action == "reserve" and cid is None:
        level = str(move["level"])
    elif action in ("buy", "reserve") and cid not in game["players"][game["current_player"]]["reserved"]:
        level = str(CARDS[cid]["level"])
    else:
        return game
    deck = game["decks"][level]
    if len(deck) <= 1:
        return game
    layout, order = _deck_layout(tuple(deck))
    counter = int.from_bytes(layout[7:12], "little") * 4 + int(level) - 1
    card = order[_draw_index(seed, counter, len(deck))]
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


def symmetries(board, actions):
    """Augment market slots and each seat's reserved-card slots."""
    yield board, actions
    for tier in range(3):
        for order in ((1, 3, 0, 2), (2, 0, 3, 1), (3, 2, 1, 0)):
            start = 4 * tier
            index = {start + old + shift: start + new + shift for new, old in enumerate(order) for shift in (0, 12)}
            yield _permuted(board, 1 + 8 * tier, order), permute_action_indices(actions, index)
    for relative in range(2):
        row = 44 + 6 * relative
        count = sum(any(board[(row + 2 * i) * 7:(row + 2 * i + 1) * 7]) for i in range(3))
        permutations = {2: ((1, 0, 2),), 3: ((1, 2, 0), (2, 0, 1))}
        for order in permutations.get(count, ()):
            index = {27 + old: 27 + new for new, old in enumerate(order)} if relative == 0 else {}
            yield _permuted(board, row, order), permute_action_indices(actions, index)


def _permuted(board, row, order):
    start = row * COLUMNS
    pairs = b"".join(board[start + 14 * i:start + 14 * (i + 1)] for i in order)
    return board[:start] + pairs + board[start + len(pairs):]
