"""Logical state identities, independent of cache encoding and interpreter."""
from ..catalog import TOKEN_COLORS


def position_key(game):
    return (
        game["current_player"], game["phase"], game["final_round"], tuple(game["nobles"]),
        tuple(tuple(game["market"][level]) for level in ("1", "2", "3")),
        tuple(game["bank"][c] for c in TOKEN_COLORS),
        tuple((tuple(p["cards"]), tuple(p["reserved"]), tuple(p["nobles"]),
               tuple(p["tokens"][c] for c in TOKEN_COLORS)) for p in game["players"]),
    )


def search_key(game, position=None):
    # Private sampled futures must remain distinct even on the same public board.
    return (position_key(game) if position is None else position,
            tuple(tuple(deck) for deck in game["decks"].values()),
            tuple(tuple(player.get("public_reserved", ())) for player in game["players"]), game["turn"])


def exchange_key(move):
    """A completed take's net resources and mandatory noble choice."""
    taken, returned = move["tokens"], move.get("return_tokens", {})
    return (tuple(taken.get(c, 0) - returned.get(c, 0) for c in TOKEN_COLORS),
            tuple(followup.get("noble_id") for followup in move.get("followups", ())))
