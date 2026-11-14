"""Published base-game component data; see README for source attribution."""


from collections import OrderedDict

COLORS = ("white", "blue", "green", "red", "black")
TOKEN_COLORS = tuple(COLORS) + ('gold',)
COLOR_NAMES = dict(zip(TOKEN_COLORS, ("钻石", "蓝宝石", "祖母绿", "红宝石", "缟玛瑙", "黄金")))


def empty_tokens():
    return dict.fromkeys(TOKEN_COLORS, 0)


# Row fields: level, bonus, points, then costs in COLORS order:
# white, blue, green, red, black. Preserve row order for stable c001..c090 IDs.
_CARD_ROWS = (
    (1, "black", 0, 1, 1, 1, 1, 0),
    (1, "black", 0, 1, 2, 1, 1, 0),
    (1, "black", 0, 2, 2, 0, 1, 0),
    (1, "black", 0, 0, 0, 1, 3, 1),
    (1, "black", 0, 0, 0, 2, 1, 0),
    (1, "black", 0, 2, 0, 2, 0, 0),
    (1, "black", 0, 0, 0, 3, 0, 0),
    (1, "black", 1, 0, 4, 0, 0, 0),
    (1, "blue", 0, 1, 0, 1, 1, 1),
    (1, "blue", 0, 1, 0, 1, 2, 1),
    (1, "blue", 0, 1, 0, 2, 2, 0),
    (1, "blue", 0, 0, 1, 3, 1, 0),
    (1, "blue", 0, 1, 0, 0, 0, 2),
    (1, "blue", 0, 0, 0, 2, 0, 2),
    (1, "blue", 0, 0, 0, 0, 0, 3),
    (1, "blue", 1, 0, 0, 0, 4, 0),
    (1, "white", 0, 0, 1, 1, 1, 1),
    (1, "white", 0, 0, 1, 2, 1, 1),
    (1, "white", 0, 0, 2, 2, 0, 1),
    (1, "white", 0, 3, 1, 0, 0, 1),
    (1, "white", 0, 0, 0, 0, 2, 1),
    (1, "white", 0, 0, 2, 0, 0, 2),
    (1, "white", 0, 0, 3, 0, 0, 0),
    (1, "white", 1, 0, 0, 4, 0, 0),
    (1, "green", 0, 1, 1, 0, 1, 1),
    (1, "green", 0, 1, 1, 0, 1, 2),
    (1, "green", 0, 0, 1, 0, 2, 2),
    (1, "green", 0, 1, 3, 1, 0, 0),
    (1, "green", 0, 2, 1, 0, 0, 0),
    (1, "green", 0, 0, 2, 0, 2, 0),
    (1, "green", 0, 0, 0, 0, 3, 0),
    (1, "green", 1, 0, 0, 0, 0, 4),
    (1, "red", 0, 1, 1, 1, 0, 1),
    (1, "red", 0, 2, 1, 1, 0, 1),
    (1, "red", 0, 2, 0, 1, 0, 2),
    (1, "red", 0, 1, 0, 0, 1, 3),
    (1, "red", 0, 0, 2, 1, 0, 0),
    (1, "red", 0, 2, 0, 0, 2, 0),
    (1, "red", 0, 3, 0, 0, 0, 0),
    (1, "red", 1, 4, 0, 0, 0, 0),
    (2, "black", 1, 3, 2, 2, 0, 0),
    (2, "black", 1, 3, 0, 3, 0, 2),
    (2, "black", 2, 0, 1, 4, 2, 0),
    (2, "black", 2, 0, 0, 5, 3, 0),
    (2, "black", 2, 5, 0, 0, 0, 0),
    (2, "black", 3, 0, 0, 0, 0, 6),
    (2, "blue", 1, 0, 2, 2, 3, 0),
    (2, "blue", 1, 0, 2, 3, 0, 3),
    (2, "blue", 2, 5, 3, 0, 0, 0),
    (2, "blue", 2, 2, 0, 0, 1, 4),
    (2, "blue", 2, 0, 5, 0, 0, 0),
    (2, "blue", 3, 0, 6, 0, 0, 0),
    (2, "white", 1, 0, 0, 3, 2, 2),
    (2, "white", 1, 2, 3, 0, 3, 0),
    (2, "white", 2, 0, 0, 1, 4, 2),
    (2, "white", 2, 0, 0, 0, 5, 3),
    (2, "white", 2, 0, 0, 0, 5, 0),
    (2, "white", 3, 6, 0, 0, 0, 0),
    (2, "green", 1, 3, 0, 2, 3, 0),
    (2, "green", 1, 2, 3, 0, 0, 2),
    (2, "green", 2, 4, 2, 0, 0, 1),
    (2, "green", 2, 0, 5, 3, 0, 0),
    (2, "green", 2, 0, 0, 5, 0, 0),
    (2, "green", 3, 0, 0, 6, 0, 0),
    (2, "red", 1, 2, 0, 0, 2, 3),
    (2, "red", 1, 0, 3, 0, 2, 3),
    (2, "red", 2, 1, 4, 2, 0, 0),
    (2, "red", 2, 3, 0, 0, 0, 5),
    (2, "red", 2, 0, 0, 0, 0, 5),
    (2, "red", 3, 0, 0, 0, 6, 0),
    (3, "black", 3, 3, 3, 5, 3, 0),
    (3, "black", 4, 0, 0, 0, 7, 0),
    (3, "black", 4, 0, 0, 3, 6, 3),
    (3, "black", 5, 0, 0, 0, 7, 3),
    (3, "blue", 3, 3, 0, 3, 3, 5),
    (3, "blue", 4, 7, 0, 0, 0, 0),
    (3, "blue", 4, 6, 3, 0, 0, 3),
    (3, "blue", 5, 7, 3, 0, 0, 0),
    (3, "white", 3, 0, 3, 3, 5, 3),
    (3, "white", 4, 0, 0, 0, 0, 7),
    (3, "white", 4, 3, 0, 0, 3, 6),
    (3, "white", 5, 3, 0, 0, 0, 7),
    (3, "green", 3, 5, 3, 0, 3, 3),
    (3, "green", 4, 0, 7, 0, 0, 0),
    (3, "green", 4, 3, 6, 3, 0, 0),
    (3, "green", 5, 0, 7, 3, 0, 0),
    (3, "red", 3, 3, 5, 3, 0, 3),
    (3, "red", 4, 0, 0, 7, 0, 0),
    (3, "red", 4, 0, 3, 6, 3, 0),
    (3, "red", 5, 0, 0, 7, 3, 0),
)

CARDS = OrderedDict((f"c{index:03}", {'id': f"c{index:03}", 'level': level, 'bonus': bonus, 'points': points, 'cost': dict(zip(COLORS, costs))}) for index, (level, bonus, points, *costs) in enumerate(_CARD_ROWS, 1))

# Cost order: white, blue, green, red, black. Every noble awards 3 points.
_NOBLE_ROWS = (
    (4, 4, 0, 0, 0),
    (0, 4, 4, 0, 0),
    (0, 0, 4, 4, 0),
    (0, 0, 0, 4, 4),
    (4, 0, 0, 0, 4),
    (3, 3, 3, 0, 0),
    (0, 3, 3, 3, 0),
    (0, 0, 3, 3, 3),
    (3, 0, 0, 3, 3),
    (3, 3, 0, 0, 3),
)
NOBLES = OrderedDict((f"n{index:02}", {'id': f"n{index:02}", 'name': f"贵族 {index:02}", 'points': 3, 'requirements': dict(zip(COLORS, row))}) for index, row in enumerate(_NOBLE_ROWS, 1))
