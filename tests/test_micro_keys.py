"""MicroPython cache identities remain exact even when hash stamps collide."""
from copy import deepcopy
from contextlib import contextmanager
from itertools import product
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from gemulator import engine
from gemulator.ai import core as ai, micro, keys
from gemulator.ai.params import DEFAULT_AI_PARAMS, player_params
from gemulator.compat import bounded_cache
from tests.scenarios import crowded_game, mixed_reservation_position, threat_position


@contextmanager
def micro_runtime():
    with patch.multiple(ai, cache_key=micro.cache_key, cache_key_value=micro.cache_key_value,
                        _position_key=micro.position_key, _search_key=micro.search_key,
                        _exchange_key=micro.exchange_key, root_moves=micro.root_moves,
                        sort_by=micro.sort_by, BATCH_PLAYER_EVALUATION=True, COMPACT_SEARCH_CACHES=True):
        yield


class CollidingTuple(tuple):
    def __hash__(self):
        return 3


class MicroKeyTests(unittest.TestCase):
    def test_text_cache_keeps_equal_repr_keys_distinct_through_fifo_eviction(self):
        class Value:
            def __init__(self, number):
                self.number = number

            def __repr__(self):
                return "same representation"

            def __eq__(self, other):
                return type(other) is type(self) and self.number == other.number

            def __hash__(self):
                return 0

        calls = []
        with patch.object(bounded_cache, "_MICRO", True):
            @bounded_cache.lru_cache(maxsize=2)
            def score(value):
                calls.append(value.number)
                return value.number * 3

            self.assertEqual([score(Value(n)) for n in (1, 2, 1, 3, 2)], [3, 6, 3, 9, 6])
            self.assertEqual(calls, [1, 2, 3])
            self.assertEqual(score.cache_info().currsize, 2)
            self.assertEqual(score.cache_info().hits, 2)
            self.assertEqual(score(Value(1)), 3)
            self.assertEqual(calls, [1, 2, 3, 1])
            for number in range(4, 16):
                self.assertEqual(score(Value(number)), number * 3)
                self.assertEqual(score(Value(number)), number * 3)
            self.assertEqual(calls, [1, 2, 3, 1] + list(range(4, 16)))
            self.assertEqual(score.cache_info().currsize, 2)

            @bounded_cache.lru_cache(maxsize=2)
            def buffer(number):
                return [number]

            previous = buffer(0)
            for number in range(1, 16):
                current = buffer(number)
                # Rehashing must retain mutable ETA buffers, not recompute or
                # copy them when the queue wraps around.
                self.assertIs(buffer(number - 1), previous)
                previous = current
            score.cache_clear()
            self.assertEqual(score.cache_info().currsize, 0)

    def test_search_sort_computes_keys_once_and_preserves_stable_ties(self):
        values = [{"priority": i % 5, "index": i} for i in range(96)]
        before = deepcopy(values)

        for reverse, items in product((False, True), (values, [], [values[0]])):
            with self.subTest(reverse=reverse, count=len(items)):
                calls = []
                def key(item):
                    calls.append(id(item))
                    return item["priority"]
                result = micro.sort_by(iter(items), key=key, reverse=reverse)
                self.assertEqual(result, sorted(items, key=lambda item: item["priority"], reverse=reverse))
                self.assertEqual(calls, [id(item) for item in items])
        self.assertEqual(values, before)

    def test_browser_batch_values_match_both_seat_policies_without_enlarging_search_tables(self):
        best = json.loads((Path(__file__).resolve().parents[1] / "config/ai_params_best.json").read_text(encoding="utf-8-sig"))
        policies = (DEFAULT_AI_PARAMS,) + tuple(player_params(best))
        games = [engine.new_game(seed=42), crowded_game(0), crowded_game(1),
                 mixed_reservation_position(0), mixed_reservation_position(1),
                 threat_position(0), threat_position(1)]
        for root, policy, game in product((0, 1), policies, games):
            with self.subTest(root=root, policy=policy.fingerprint, turn=game["turn"]):
                expected = ai.Search(root, ai.LEVELS["extreme"], None, params=policy).evaluate(game)
                with micro_runtime(), \
                        patch.object(ai, "_player_value_cached", side_effect=AssertionError("Use shared prepared values")), \
                        patch.object(ai, "_player_value_fast_cached", side_effect=AssertionError("Use shared prepared values")):
                    search = ai.Search(root, ai.LEVELS["extreme"], None, params=policy)
                    search.configure_workload(20, game)
                    self.assertFalse(search.large_search)
                    self.assertEqual(search.transposition_capacity, 32768)
                    self.assertEqual(search.evaluate(game), expected)
                    self.assertIsNone(search.deadline)
                    self.assertIsNone(search.max_nodes)

    def test_compact_exchange_keys_preserve_conserved_color_vectors_and_nobles(self):
        colors = ("white", "blue", "green", "red", "black", "gold")
        moves = [{"action": "take", "tokens": {c: n for c, n in zip(colors, values) if n > 0},
                  "return_tokens": {c: -n for c, n in zip(colors, values) if n < 0}}
                 for values in product((-1, 0, 1), repeat=6) if sum(values) == 0]
        self.assertEqual(len({micro.exchange_key(move) for move in moves}), len(moves))
        first = moves[0]
        with_noble = dict(first, followups=[{"action": "choose_noble", "noble_id": "n01"}])
        self.assertNotEqual(micro.exchange_key(first), micro.exchange_key(with_noble))
        for amount in (-4, 4, 10):
            move = {"tokens": {"white": amount}}
            self.assertEqual(micro.cache_key_value(micro.exchange_key(move)), keys.exchange_key(move))

    def test_forced_stamp_and_tuple_hash_collisions_keep_distinct_cached_values(self):
        calls = []
        values = [CollidingTuple((1, 2)), CollidingTuple((2, 1)), CollidingTuple((0, 3))]
        with patch.object(bounded_cache, "_MICRO", True), \
                patch.object(bounded_cache, "hash", return_value=0, create=True):
            @bounded_cache.lru_cache(maxsize=3)
            def score(tokens):
                calls.append(tokens)
                return tokens[0] * 2 + tokens[1] * 3

            for _ in range(2):
                self.assertEqual([score(tokens) for tokens in values], [8, 7, 9])
            self.assertEqual(score.cache_info().hits, 3)
            self.assertEqual(len(calls), 3)
            score(CollidingTuple((3, 0)))
            self.assertEqual(score(values[0]), 8)
            self.assertEqual(score.cache_info().currsize, 3)
            self.assertEqual(len(calls), 5)

    def test_policy_hashing_does_not_render_the_full_parameter_record(self):
        class Policy:
            _fingerprint = "immutable-policy"

            def __repr__(self):
                raise AssertionError("Do not stringify dozens of policy fields per lookup")

        policy = Policy()
        key = ((0, 1, 2), policy)
        encoded = bounded_cache._micro_key(key)
        self.assertIs(encoded[1], key)
        self.assertEqual(encoded, bounded_cache._micro_key(key))

    def test_private_search_key_keeps_deck_order_while_public_position_stays_equal(self):
        first = engine.new_game(seed=42)
        second = deepcopy(first)
        deck = second["decks"]["1"]
        deck[-1], deck[-2] = deck[-2], deck[-1]
        with micro_runtime():
            self.assertEqual(ai._position_key(first), ai._position_key(second))
            self.assertNotEqual(ai._search_key(first), ai._search_key(second))
            self.assertEqual(micro.cache_key_value(ai._search_key(first))[0], keys.position_key(first))

    def test_interned_futures_survive_transitions_eviction_and_stamp_collisions(self):
        first = engine.new_game(seed=42)
        other_future = deepcopy(first)
        deck = other_future["decks"]["1"]
        deck[-1], deck[-2] = deck[-2], deck[-1]
        micro._deck_keys.clear()
        try:
            before = micro.search_key(first)
            take = {"action": "take", "player_id": 0, "tokens": {"white": 1, "blue": 1, "green": 1}}
            quiet = engine.apply_action(first, take, simulate=True, record_log=False)
            self.assertIs(micro.search_key(quiet)[1][1], before[1][1])
            self.assertIs(quiet["_ai_material"], first["_ai_material"])
            reserve = {"action": "reserve", "player_id": 0, "card_id": first["market"]["1"][0]}
            refilled = engine.apply_action(first, reserve, simulate=True, record_log=False)
            self.assertNotEqual(micro.search_key(refilled)[1][1], before[1][1])
            self.assertIsNot(refilled["_ai_material"], first["_ai_material"])
            self.assertEqual(micro.cache_key_value(micro.search_key(refilled)), keys.search_key(refilled))
            # Eviction changes reuse, never the identity of an equal future.
            for index in range(140):
                micro._deck_key(((f"c{index:03}",), (), ()))
            self.assertLessEqual(len(micro._deck_keys), 128)
            first.pop("_ai_keys")
            self.assertEqual(micro.search_key(first), before)

            micro._deck_keys.clear()
            first.pop("_ai_keys")
            quiet.pop("_ai_keys")
            refilled.pop("_ai_keys")
            # All hash stamps can collide; full states still remain separate.
            with patch.object(micro, "hash", return_value=0, create=True), \
                    patch.object(micro, "cache_key", side_effect=lambda value: (0, value)):
                encoded = [micro.search_key(game) for game in (first, quiet, refilled, other_future)]
                self.assertTrue(all(key[0] == 0 for key in encoded))
                self.assertEqual(len(dict.fromkeys(encoded)), 4)
                for key, game in zip(encoded, (first, quiet, refilled, other_future)):
                    self.assertEqual(micro.cache_key_value(key), keys.search_key(game))
            for amount in (-1, 256):
                artificial = engine.new_game(seed=42)
                artificial["bank"]["white"] = amount
                self.assertEqual(micro.cache_key_value(micro.search_key(artificial)), keys.search_key(artificial))
        finally:
            micro._deck_keys.clear()

        # A quiet move can still claim a noble. Its inherited material stamp
        # must then change, just like a fresh reconstruction of the same node.
        for actor in (0, 1):
            game = crowded_game(actor, nobles=True)
            game["nobles"] = engine.eligible_nobles(game)[:1]
            self.assertEqual(len(game["nobles"]), 1)
            micro.search_key(game)
            move = next(move for move in ai.Search(actor, ai.LEVELS["extreme"], None).candidates(game)
                        if move["action"] == "take")
            after = engine.apply_action(game, move, simulate=True, record_log=False)
            self.assertEqual(after["nobles"], [])
            rebuilt = deepcopy(after)
            for name in ("_ai_keys", "_ai_material", "_ai_decks"):
                rebuilt.pop(name, None)
            self.assertEqual(micro.search_key(after), micro.search_key(rebuilt))
            self.assertIsNot(after["_ai_material"], game["_ai_material"])

    def test_micro_key_paths_preserve_every_replay_action_score(self):
        view = engine.snapshot(engine.new_game(seed=42), 0)
        reference = ai.analyze_position(view, "standard", seed=7)
        with micro_runtime():
            actual = ai.analyze_position(view, "standard", seed=7)
        for field in ("actions", "recommendation", "cards", "decks", "take_options"):
            self.assertEqual(actual[field], reference[field], field)
        self.assertEqual(actual["stats"]["nodes"], reference["stats"]["nodes"])


if __name__ == "__main__":
    unittest.main()
