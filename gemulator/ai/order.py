"""Canonical AI-only order of unordered public and private holdings.

The real table and physical deck order are never changed. Public reservations
precede blind reservations; inside a blind tier a hidden identity may only
break ties between indistinguishable observations.
"""

from gemulator.catalog import CARDS
from gemulator.compat import zip


def _order_row(row, key=None):
    ordered = sorted(row, key=key)
    return row if ordered == row else ordered


def _card_view_id(card):
    return card["id"]


def canonical_view(view):
    """Canonicalize observations before allocating hidden cards to slots."""
    players = []
    for player in view["players"]:
        public = {c["id"] for c in player["public_reserved"]}

        def reserve_key(card, public=public):
            cid = card.get("id")
            return (cid not in public, card["level"], cid or "")

        players.append(
            dict(
                player,
                cards=_order_row(player["cards"], _card_view_id),
                reserved=_order_row(player["reserved"], reserve_key),
                public_reserved=_order_row(player["public_reserved"], _card_view_id),
                nobles=_order_row(player["nobles"], _card_view_id),
            )
        )
    result = view.copy()
    result.update(
        players=players,
        market={tier: _order_row(view["market"][tier], _card_view_id) for tier in ("1", "2", "3")},
        nobles=_order_row(view["nobles"], _card_view_id),
        eligible_nobles=_order_row(view.get("eligible_nobles", [])),
    )
    return result


def canonical_board(board):
    """Copy only changed lists/parents; never change the physical draw order."""
    market = board["market"]
    rows = {tier: _order_row(row) for tier, row in market.items()}
    nobles = _order_row(board["nobles"])
    players = []
    for player in board["players"]:
        public = player.get("public_reserved", [])
        reserve = _order_row(player["reserved"], lambda cid, public=public: (cid not in public, CARDS[cid]["level"], cid))
        owned = _order_row(player["cards"])
        claimed = _order_row(player["nobles"])
        exposed = _order_row(public)
        if reserve is player["reserved"] and owned is player["cards"] and claimed is player["nobles"] and exposed is public:
            players.append(player)
        else:
            players.append(dict(player, reserved=reserve, cards=owned, nobles=claimed, public_reserved=exposed))
    if (
        nobles is board["nobles"]
        and all(rows[t] is row for t, row in market.items())
        and all(a is b for a, b in zip(players, board["players"], strict=True))
    ):
        return board
    result = board.copy()
    result.update(market=rows, nobles=nobles, players=players)
    return result


def ordered_actions(actions):
    """Canonical inference column order and a permutation back to the caller."""
    actions = tuple(actions)
    order = tuple(sorted(range(len(actions)), key=lambda i: actions[i]))
    if all(i == j for i, j in enumerate(order)):
        return actions, None
    return tuple(actions[i] for i in order), order


def restore_priors(priors, order):
    if order is None:
        return priors
    result = [0.0] * len(order)
    for i, j in enumerate(order):
        result[j] = priors[i]
    return tuple(result)
