"""Shared valid game positions for regression checks and manual profilers."""
from gemulator.catalog import CARDS, COLORS, TOKEN_COLORS
from gemulator.engine import affordable, apply_action, new_game


def act(game, action, **kwargs):
    return apply_action(game, {"player_id": game["current_player"], "action": action, **kwargs})


def grant_card(game, player_id, card_id):
    """Move a real component rather than duplicating it in test fixtures."""
    for collection in [*game["market"].values(), *game["decks"].values()]:
        if card_id in collection:
            collection.remove(card_id)
    game["players"][player_id]["cards"].append(card_id)


def give_tokens(game, player_id, tokens):
    for color, count in tokens.items():
        game["bank"][color] -= count
        game["players"][player_id]["tokens"][color] += count


def put_on_market(game, card_id):
    for collection in [*game["market"].values(), *game["decks"].values()]:
        if card_id in collection:
            collection.remove(card_id)
    game["market"][str(CARDS[card_id]["level"])].append(card_id)


def assert_components(game):
    for color in TOKEN_COLORS:
        assert game["bank"][color] >= 0
        assert game["bank"][color] + sum(p["tokens"][color] for p in game["players"]) == (5 if color == "gold" else 4)
    card_ids = [c for row in game["market"].values() for c in row] + [c for deck in game["decks"].values() for c in deck]
    card_ids += [c for p in game["players"] for c in p["cards"] + p["reserved"]]
    assert len(card_ids) == len(set(card_ids)) == 90
    for player in game["players"]:
        assert len(player["reserved"]) <= 3
        assert min(player["tokens"].values()) >= 0
        if game["phase"] != "return_tokens":
            assert sum(player["tokens"].values()) <= 10


def grant(game, player_id, card_id):
    level = str(CARDS[card_id]["level"])
    if card_id in game["market"][level]:
        slot = game["market"][level].index(card_id)
        game["market"][level][slot] = game["decks"][level].pop()
    else:
        game["decks"][level].remove(card_id)
    game["players"][player_id]["cards"].append(card_id)


def expose(game, card_id):
    level = str(CARDS[card_id]["level"])
    if card_id not in game["market"][level]:
        game["decks"][level].remove(card_id)
        game["decks"][level].append(game["market"][level][0])
        game["market"][level][0] = card_id


def recorded_operation(action, *followups):
    return {"step": 1, "through_step": 1 + len(followups), "action": action,
            "followups": list(followups), "complete": True}


def threat_position(actor):
    game = new_game(seed=42)
    game["nobles"] = []
    for card in [c for c, data in CARDS.items() if data["level"] == 1 and data["bonus"] == "blue"][:6]:
        grant(game, actor, card)
    for card in ("c072", "c080", "c084"):
        grant(game, actor, card)
    expose(game, "c052")  # Three points, discounted to zero by six blue bonuses.
    return game


def scarce_position(bank, actor):
    game = new_game(seed=42)
    game["current_player"] = actor
    for color in COLORS:
        missing = 4 - bank.get(color, 0)
        game["players"][0]["tokens"][color] = missing // 2
        game["players"][1]["tokens"][color] = missing - missing // 2
        game["bank"][color] = bank.get(color, 0)
    player = game["players"][actor]
    reserved = [c for c in CARDS if CARDS[c]["level"] == 3 and not affordable(player, c)][:3]
    player["reserved"] = reserved
    player["public_reserved"] = reserved.copy()
    for level in ("1", "2", "3"):
        available = [c for c in CARDS if str(CARDS[c]["level"]) == level and c not in reserved]
        row = [c for c in available if not affordable(player, c)][:4]
        game["market"][level] = row
        game["decks"][level] = [c for c in available if c not in row]
    return game


def mixed_reservation_position(owner=1):
    game = new_game(seed=16)
    if owner == 1:
        game = apply_action(game, {"action": "take", "tokens": {"blue": 2}, "player_id": 0})
    card = game["market"]["1"][0]
    game = apply_action(game, {"action": "reserve", "card_id": card, "player_id": owner})
    game = apply_action(game, {"action": "take", "tokens": {"white": 2}, "player_id": 1 - owner})
    return apply_action(game, {"action": "reserve", "level": 1, "player_id": owner})


def narrow_search_position(actor):
    """A conserved 90-card position with small but nontrivial search width."""
    game = scarce_position({"blue": 1}, actor)
    other = game["players"][1 - actor]
    used = set(game["players"][actor]["reserved"])
    reserved = [card for card in CARDS if CARDS[card]["level"] == 3 and card not in used and not affordable(other, card)][:3]
    for card in reserved:
        row, deck = game["market"]["3"], game["decks"]["3"]
        if card in row:
            row[row.index(card)] = deck.pop()
        else:
            deck.remove(card)
    other["reserved"] = reserved
    other["public_reserved"] = reserved.copy()
    return game


def crowded_game(actor, nobles=True):
    game = new_game(seed=42)
    game["current_player"] = actor
    game["nobles"] = ["n01", "n02"] if nobles else []
    for color in COLORS:
        game["players"][actor]["tokens"][color] = 2
        game["bank"][color] -= 2
    if nobles:
        for color in ("white", "blue", "green"):
            for card in [card for card in CARDS if CARDS[card]["bonus"] == color][:4]:
                grant(game, actor, card)
    return game
