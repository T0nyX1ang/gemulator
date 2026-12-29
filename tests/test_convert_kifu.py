import unittest

from gemulator.api import RECORD_SCHEMA
from gemulator.catalog import COLORS
from gemulator.engine import new_game
from scripts.convert_kifu import render_kifu
from tests.scenarios import crowded_game, give_tokens


def _show(game, card_id):
    row, deck = game["market"]["1"], game["decks"]["1"]
    source = row if card_id in row else deck
    source[source.index(card_id)], row[0] = row[0], card_id


class KifuConversionTests(unittest.TestCase):
    def test_player_names_follow_the_same_rules_even_for_custom_positions(self):
        game = new_game(seed=42)
        record = {"schema": RECORD_SCHEMA, "initial": game, "actions": []}
        game["players"][0]["name"] = "　甲 乙 "
        self.assertIn("Player0: 甲 乙\n", render_kifu(record))
        game["players"][0]["name"] = "  "
        with self.assertRaises(ValueError):
            render_kifu(record, strict=False)

    def test_exports_bga_ids_reveals_separate_reservation_return_and_exact_payment(self):
        game = new_game(seed=42)
        game["nobles"] = ["n00", "n02", "n10"]
        _show(game, "c34")
        deck = game["decks"]["1"]
        for cid in ("c06", "c01"):
            if cid in game["market"]["1"]:
                slot = game["market"]["1"].index(cid)
                game["market"]["1"][slot] = deck.pop(0)
            else:
                deck.remove(cid)
            deck.append(cid)
        hidden = game["decks"]["2"].pop()
        game["players"][1]["reserved"] = [hidden]
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        actions = [
            {"action": "reserve", "card_id": "c34", "return_tokens": {"black": 1}},
            {"action": "reserve", "level": 1},
            {"action": "buy", "card_id": "c34", "payment": {"blue": 1, "red": 2, "gold": 1}},
        ]

        record = {"schema": RECORD_SCHEMA, "initial": game, "actions": actions}
        with self.assertRaises(ValueError):
            render_kifu(record)
        text = render_kifu(record, strict=False)
        legacy = render_kifu(dict(record, schema=3), strict=False)
        self.assertEqual(
            legacy, text.replace("SourceBuild: Gemulator schema gemulator-record-3", "SourceBuild: Gemulator schema 3")
        )
        self.assertIn("nobles:[0,2,10]", text)
        self.assertIn(f"reserved:[?C{int(hidden[1:])}]", text)
        self.assertIn(
            "1. P0 reserve:C34 # reveal:C1\n2. P0 return:K\n3. P1 reserve:L1 # reveal:C6\n4. P0 buy:C34/pay:W0U1G0R2K0D1\n",
            text,
        )
        self.assertIn("Result: ONGOING\nFinalScores: P0=0 P1=0\nTotalTurns: 1\n", text)

    def test_normalizes_both_take_return_forms_and_keeps_noble_choice(self):
        game = crowded_game(0)
        game["nobles"].append("n01")
        take = {"action": "take", "tokens": {"white": 1, "blue": 1, "green": 1}}
        returned = {"red": 2, "black": 1}
        noble = {"action": "choose_noble", "noble_id": "n02"}
        separate = [take, {"action": "return_tokens", "tokens": returned}, noble]
        combined = [dict(take, return_tokens=returned), noble]
        record = {"schema": RECORD_SCHEMA, "initial": game}
        text = render_kifu(dict(record, actions=separate), strict=False)
        self.assertEqual(text, render_kifu(dict(record, actions=combined), strict=False))
        self.assertIn("1. P0 take:WUG/return:RRK\n2. P0 noble:N2\n", text)
        self.assertIn("FinalScores: P0=3 P1=0", text)
