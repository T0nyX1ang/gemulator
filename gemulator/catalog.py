"""Published base-game component data; see README for source attribution."""

from collections import OrderedDict

from gemulator.compat import zip

COLORS = ("white", "blue", "green", "red", "black")
TOKEN_COLORS = tuple(COLORS) + ("gold",)
COLOR_NAMES = dict(zip(TOKEN_COLORS, ("钻石", "蓝宝石", "祖母绿", "红宝石", "缟玛瑙", "黄金"), strict=True))


def empty_tokens():
    return dict.fromkeys(TOKEN_COLORS, 0)


# BGA/KIFU number, level, bonus, prestige, then costs in COLORS order.
_CARD_ROWS = (
    (0, 1, "blue", 0, 0, 0, 0, 0, 3),
    (1, 1, "blue", 0, 1, 0, 0, 0, 2),
    (2, 1, "blue", 0, 0, 0, 2, 0, 2),
    (3, 1, "blue", 0, 1, 0, 2, 2, 0),
    (4, 1, "blue", 0, 0, 1, 3, 1, 0),
    (5, 1, "blue", 0, 1, 0, 1, 1, 1),
    (6, 1, "blue", 0, 1, 0, 1, 2, 1),
    (7, 1, "blue", 1, 0, 0, 0, 4, 0),
    (8, 1, "red", 0, 3, 0, 0, 0, 0),
    (9, 1, "red", 0, 0, 2, 1, 0, 0),
    (10, 1, "red", 0, 2, 0, 0, 2, 0),
    (11, 1, "red", 0, 2, 0, 1, 0, 2),
    (12, 1, "red", 0, 1, 0, 0, 1, 3),
    (13, 1, "red", 0, 1, 1, 1, 0, 1),
    (14, 1, "red", 0, 2, 1, 1, 0, 1),
    (15, 1, "red", 1, 4, 0, 0, 0, 0),
    (16, 1, "black", 0, 0, 0, 3, 0, 0),
    (17, 1, "black", 0, 0, 0, 2, 1, 0),
    (18, 1, "black", 0, 2, 0, 2, 0, 0),
    (19, 1, "black", 0, 2, 2, 0, 1, 0),
    (20, 1, "black", 0, 0, 0, 1, 3, 1),
    (21, 1, "black", 0, 1, 1, 1, 1, 0),
    (22, 1, "black", 0, 1, 2, 1, 1, 0),
    (23, 1, "black", 1, 0, 4, 0, 0, 0),
    (24, 1, "white", 0, 0, 3, 0, 0, 0),
    (25, 1, "white", 0, 0, 0, 0, 2, 1),
    (26, 1, "white", 0, 0, 2, 0, 0, 2),
    (27, 1, "white", 0, 0, 2, 2, 0, 1),
    (28, 1, "white", 0, 3, 1, 0, 0, 1),
    (29, 1, "white", 0, 0, 1, 1, 1, 1),
    (30, 1, "white", 0, 0, 1, 2, 1, 1),
    (31, 1, "white", 1, 0, 0, 4, 0, 0),
    (32, 1, "green", 0, 0, 0, 0, 3, 0),
    (33, 1, "green", 0, 2, 1, 0, 0, 0),
    (34, 1, "green", 0, 0, 2, 0, 2, 0),
    (35, 1, "green", 0, 0, 1, 0, 2, 2),
    (36, 1, "green", 0, 1, 3, 1, 0, 0),
    (37, 1, "green", 0, 1, 1, 0, 1, 1),
    (38, 1, "green", 0, 1, 1, 0, 1, 2),
    (39, 1, "green", 1, 0, 0, 0, 0, 4),
    (40, 2, "blue", 1, 0, 2, 2, 3, 0),
    (41, 2, "blue", 1, 0, 2, 3, 0, 3),
    (42, 2, "blue", 2, 0, 5, 0, 0, 0),
    (43, 2, "blue", 2, 5, 3, 0, 0, 0),
    (44, 2, "blue", 2, 2, 0, 0, 1, 4),
    (45, 2, "blue", 3, 0, 6, 0, 0, 0),
    (46, 2, "red", 1, 2, 0, 0, 2, 3),
    (47, 2, "red", 1, 0, 3, 0, 2, 3),
    (48, 2, "red", 2, 0, 0, 0, 0, 5),
    (49, 2, "red", 2, 3, 0, 0, 0, 5),
    (50, 2, "red", 2, 1, 4, 2, 0, 0),
    (51, 2, "red", 3, 0, 0, 0, 6, 0),
    (52, 2, "black", 1, 3, 2, 2, 0, 0),
    (53, 2, "black", 1, 3, 0, 3, 0, 2),
    (54, 2, "black", 2, 5, 0, 0, 0, 0),
    (55, 2, "black", 2, 0, 0, 5, 3, 0),
    (56, 2, "black", 2, 0, 1, 4, 2, 0),
    (57, 2, "black", 3, 0, 0, 0, 0, 6),
    (58, 2, "white", 1, 0, 0, 3, 2, 2),
    (59, 2, "white", 1, 2, 3, 0, 3, 0),
    (60, 2, "white", 2, 0, 0, 0, 5, 0),
    (61, 2, "white", 2, 0, 0, 0, 5, 3),
    (62, 2, "white", 2, 0, 0, 1, 4, 2),
    (63, 2, "white", 3, 6, 0, 0, 0, 0),
    (64, 2, "green", 1, 2, 3, 0, 0, 2),
    (65, 2, "green", 1, 3, 0, 2, 3, 0),
    (66, 2, "green", 2, 0, 0, 5, 0, 0),
    (67, 2, "green", 2, 0, 5, 3, 0, 0),
    (68, 2, "green", 2, 4, 2, 0, 0, 1),
    (69, 2, "green", 3, 0, 0, 6, 0, 0),
    (70, 3, "blue", 3, 3, 0, 3, 3, 5),
    (71, 3, "blue", 4, 7, 0, 0, 0, 0),
    (72, 3, "blue", 4, 6, 3, 0, 0, 3),
    (73, 3, "blue", 5, 7, 3, 0, 0, 0),
    (74, 3, "red", 3, 3, 5, 3, 0, 3),
    (75, 3, "red", 4, 0, 0, 7, 0, 0),
    (76, 3, "red", 4, 0, 3, 6, 3, 0),
    (77, 3, "red", 5, 0, 0, 7, 3, 0),
    (78, 3, "black", 3, 3, 3, 5, 3, 0),
    (79, 3, "black", 4, 0, 0, 0, 7, 0),
    (80, 3, "black", 4, 0, 0, 3, 6, 3),
    (81, 3, "black", 5, 0, 0, 0, 7, 3),
    (82, 3, "white", 3, 0, 3, 3, 5, 3),
    (83, 3, "white", 4, 0, 0, 0, 0, 7),
    (84, 3, "white", 4, 3, 0, 0, 3, 6),
    (85, 3, "white", 5, 3, 0, 0, 0, 7),
    (86, 3, "green", 3, 5, 3, 0, 3, 3),
    (87, 3, "green", 4, 0, 7, 0, 0, 0),
    (88, 3, "green", 4, 3, 6, 3, 0, 0),
    (89, 3, "green", 5, 0, 7, 3, 0, 0),
)

CARDS = OrderedDict(
    (
        f"c{number:02d}",
        {
            "id": f"c{number:02d}",
            "level": level,
            "bonus": bonus,
            "points": points,
            "cost": dict(zip(COLORS, costs, strict=True)),
        },
    )
    for number, level, bonus, points, *costs in _CARD_ROWS
)

# BGA/KIFU number, then requirements in COLORS order. The base game omits 5 and 11.
_NOBLE_ROWS = (
    (0, 0, 0, 4, 4, 0),
    (1, 0, 0, 0, 4, 4),
    (2, 0, 4, 4, 0, 0),
    (3, 4, 0, 0, 0, 4),
    (4, 4, 4, 0, 0, 0),
    (6, 3, 0, 0, 3, 3),
    (7, 3, 3, 3, 0, 0),
    (8, 0, 0, 3, 3, 3),
    (9, 0, 3, 3, 3, 0),
    (10, 3, 3, 0, 0, 3),
)
NOBLES = OrderedDict(
    (
        f"n{number:02d}",
        {
            "id": f"n{number:02d}",
            "name": f"贵族 {number:02d}",
            "points": 3,
            "requirements": dict(zip(COLORS, requirements, strict=True)),
        },
    )
    for number, *requirements in _NOBLE_ROWS
)
