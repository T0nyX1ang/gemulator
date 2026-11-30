from tests.scenarios import grant, expose, recorded_operation, threat_position, scarce_position, mixed_reservation_position, narrow_search_position
from copy import deepcopy
from itertools import product
import json
import random
import unittest
from unittest.mock import patch

from gemulator.ai.core import LEVELS, Search, _analysis_belief, _card_potential, _payment_counts, _public_seed, _return_options, analyze_position, choose_action, public_position_key, sample_position
from gemulator.catalog import CARDS, COLORS, TOKEN_COLORS
from gemulator.engine import apply_action, new_game, score, snapshot


class AITests(unittest.TestCase):
    def test_cooperative_scout_keeps_bounds_out_of_exact_sample_results(self):
        from gemulator.ai import cooperative
        from gemulator.ai.core import _combine_world_values
        worlds = [dict(current_player=0, sample=index) for index in range(6)]
        for values in ([-60.0]*6, [10.0]*6, [-60.0, 80.0, -20.0, 90.0, 20.0, 100.0]):
            def score(game, *args, alpha=-float('inf'), beta=float('inf'), **kwargs):
                value = values[game['sample']]
                if beta < float('inf'):
                    return min(alpha, value+0.5) if value < alpha else max(beta, value-0.5) if value > beta else value
                return value

            def steps(search, *args, **kwargs):
                yield None
                return score(*args, **kwargs)

            search = Search(0, LEVELS['extreme'], None)
            samples = []
            with patch.object(search, 'transition_cost', return_value=0), \
                    patch.object(cooperative, 'minimax_steps', side_effect=steps):
                generator = cooperative.root_value_steps(search, worlds, worlds, 4, 10.0, scout=True, sample_values=samples)
                while True:
                    try:
                        next(generator)
                    except StopIteration as stopped:
                        result = stopped.value
                        break
            if search.root_scout_cutoffs:
                self.assertEqual(samples, [])
                self.assertLess(_combine_world_values(values), 10.0)
            else:
                self.assertFalse(search.root_was_pruned)
                self.assertEqual(samples, values)
                self.assertAlmostEqual(result, _combine_world_values(values), places=9)

    def test_root_scout_only_discards_proven_losers_and_keeps_mixed_world_winners(self):
        from gemulator.ai.core import _combine_world_values
        from gemulator.ai.params import AIParams
        cases = (([-60.0] * 6, 10.0), ([10.0] * 6, 10.0), ([50.0] * 6, 10.0),
                 ([10.0 - 1e-10] * 6, 10.0),
                 ([-60.0, 80.0, -20.0, 90.0, 20.0, 100.0], 10.0),
                 ([100000.0, -100000.0] * 3, 0.0))
        for (values, best), scale in product(cases, (60, 1e8)):
            with self.subTest(values=values, best=best, scale=scale):
                worlds = [dict(current_player=0, sample=index) for index in range(6)]
                search = Search(0, LEVELS['extreme'], None, params=AIParams(world_value_scale=scale))
                def bounded_score(game, *args, alpha=-float('inf'), beta=float('inf'), **kwargs):
                    value = values[game['sample']]
                    if beta < float('inf'):
                        if value < alpha:
                            return min(alpha, value + 0.5)
                        if value > beta:
                            return max(beta, value - 0.5)
                    return value
                with patch.object(search, 'transition_cost', return_value=0), \
                        patch.object(search, 'minimax', side_effect=bounded_score):
                    actual = search.root_value(worlds, worlds, 4, best, scout=True)
                wanted = _combine_world_values(values, search.params)
                if search.root_was_pruned:
                    self.assertLess(wanted, best)
                else:
                    self.assertAlmostEqual(actual, wanted, places=9)
                self.assertEqual(search.root_scouts, 1)
                if values == [-60.0] * 6:
                    self.assertEqual(search.root_scout_cutoffs, 1)
                else:
                    self.assertFalse(search.root_was_pruned)

    def test_root_compression_floor_keeps_equal_scores_eligible(self):
        from gemulator.ai.core import _combine_world_values
        worlds = [dict(current_player=0) for _ in range(6)]
        best = _combine_world_values([-1000.0] * 6)
        for scout in (False, True):
            search = Search(0, LEVELS['extreme'], None)
            with patch.object(search, 'transition_cost', return_value=0), \
                    patch.object(search, 'minimax', return_value=-1200.0):
                value = search.root_value(worlds, worlds, 4, best, scout=scout)
            self.assertFalse(search.root_was_pruned)
            self.assertEqual(value, best)
            self.assertEqual(search.root_scouts, 0)

    def test_terminal_incumbent_prunes_losing_samples_without_pruning_winning_ties(self):
        from gemulator.ai import core, cooperative
        from gemulator.ai.params import AIParams
        worlds = [new_game(seed=i) for i in range(3)]
        for cooperative_mode in (False, True):
            for scores, scale, pruned in (([0, 100000, 100000], 60, True),
                                          ([100010, 100020, 100030], 60, False),
                                          ([0, 100000, 100000], 1e9, False)):
                search = Search(0, LEVELS['fast'], None, params=AIParams(world_value_scale=scale))
                remaining = iter(scores)

                def fake_steps(*args, **kwargs):
                    if False:
                        yield None
                    return next(remaining)

                with patch.object(search, 'transition_cost', return_value=0), \
                     patch.object(search, 'minimax', side_effect=scores) as direct, \
                     patch.object(cooperative, 'minimax_steps', side_effect=fake_steps):
                    if cooperative_mode:
                        generator = cooperative.root_value_steps(search, worlds, worlds, 4, 100020)
                        try:
                            while True:
                                next(generator)
                        except StopIteration as finished:
                            value = finished.value
                    else:
                        value = search.root_value(worlds, worlds, 4, 100020)
                        self.assertEqual(direct.call_count, 1 if pruned else 3)
                self.assertEqual(search.root_was_pruned, pruned)
                if not pruned:
                    self.assertAlmostEqual(value, core._combine_world_values(scores, search.params))

    def test_frontier_cache_reuses_public_results_but_keeps_refill_dependent_results_private(self):
        from gemulator.ai import core
        game = threat_position(1)
        game['current_player'] = 1
        changed = deepcopy(game)
        changed['decks']['2'].reverse()
        search = Search(1, dict(LEVELS['fast'],worlds=12), None)
        value = search.frontier_value(game)
        probes = search.tactical_probes
        self.assertEqual(search.frontier_value(changed), value)
        self.assertEqual(search.tactical_probes, probes)
        self.assertEqual(search.public_frontier_hits, 1)
        game = threat_position(0)
        changed = deepcopy(game)
        changed['decks']['2'][-1], changed['decks']['2'][-2] = changed['decks']['2'][-2], changed['decks']['2'][-1]
        marker = game['decks']['2'][-1]
        search = Search(0, dict(LEVELS['fast'],worlds=12), None)
        with patch.object(search, '_last_reply_value', side_effect=lambda board: 100000 if marker in board['market']['2'] else -100000):
            self.assertGreaterEqual(search.frontier_value(game), 90000)
            self.assertLess(search.frontier_value(changed), 90000)
        self.assertEqual(len(search.frontier_cache), 2)

    def test_prepared_reservation_cost_uses_its_search_core_helper(self):
        from gemulator.ai import core
        from gemulator.ai.leaf import prepared_value
        from gemulator.ai.params import AIParams

        holdings = ((0, 0, 0, 0, 0), 0)
        reserved = ('c001', 'c071', 'c072')
        tokens, bank = (0, 0, 0, 0, 0, 0), (4, 4, 4, 4, 4)
        base = core._player_value_cached(holdings, holdings, (), reserved, (), tokens, bank, AIParams())
        with patch.object(core, 'full_reserve_cost', return_value=3.25) as cost:
            search = Search(0, LEVELS['fast'], None, params=AIParams(reserve_full_penalty=8))
        self.assertIs(search.leaf_helpers['reserve_cost'], cost)
        evaluator = prepared_value(search, holdings, holdings, (), reserved, ())
        self.assertAlmostEqual(evaluator(tokens, bank), base - 3.25)
        cost.assert_called_once()

    def test_full_reservation_exemption_spends_at_most_one_held_gold(self):
        from gemulator.ai import core
        from gemulator.ai.leaf import prepared_value
        from gemulator.ai.params import AIParams

        base, pressured = AIParams(), AIParams(reserve_full_penalty=8)
        reserved = ('c001', 'c071', 'c072')
        bank = (4,) * 5
        for needed, held in ((0, 0), (1, 1), (2, 2), (3, 3), (1, 0)):
            owned = ((0, 0, 0, 0, 0), 0)
            ordinary = [CARDS['c001']['cost'][c] for c in COLORS]
            for index in [i for i, n in enumerate(ordinary) if n][:needed]:
                ordinary[index] -= 1
            tokens = tuple(ordinary) + (held,)
            args = (owned, owned, (), reserved, (), tokens, bank)
            actual = core._player_value_cached(*args, pressured)
            cost = core._player_value_cached(*args, base) - actual
            with self.subTest(needed=needed, held=held):
                if needed <= 1 and held >= needed:
                    self.assertAlmostEqual(cost, 0)
                elif needed >= 2:
                    self.assertAlmostEqual(cost, 4)
                else:
                    self.assertGreater(cost, 0)
                self.assertAlmostEqual(core._player_value_fast_cached(*args, pressured), actual)
                search = Search(0, LEVELS['fast'], None, params=pressured)
                search.compact_caches = True
                self.assertAlmostEqual(prepared_value(search, owned, owned, (), reserved, ())(tokens, bank), actual)
        owned = ((1, 1, 1, 1, 1), 0)
        args = (owned, owned, (), reserved, (), (0, 0, 0, 0, 0, 3), bank)
        self.assertAlmostEqual(core._player_value_cached(*args, base), core._player_value_cached(*args, pressured))

    def test_full_reservation_pressure_matches_every_evaluation_path(self):
        from gemulator.ai import core
        from gemulator.ai.leaf import prepared_value
        from gemulator.ai.params import AIParams

        base, pressured = AIParams(), AIParams(reserve_full_penalty=8)
        self.assertEqual(AIParams.from_dict(pressured.to_dict()), pressured)
        for invalid in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                AIParams(reserve_full_penalty=invalid)
        game = new_game(seed=42)
        cards = tuple(game['decks']['1'][-3:])
        market = tuple(c for row in game['market'].values() for c in row)
        nobles = tuple(game['nobles'])
        holdings = ((0, 0, 0, 0, 0), 0)
        bank = (4,) * 5
        for count, ready in ((2, False), (3, False), (3, True)):
            with self.subTest(count=count, ready=ready):
                reserved = cards[:count]
                tokens = tuple(CARDS[cards[0]]['cost'][c] if ready else 0 for c in COLORS) + (0,)
                etas = [core._eta_cached(holdings[0], tokens, card, bank, pressured) for card in reserved]
                expected = 8 * (1 - 1 / min(etas)) if count == 3 else 0
                if count == 3 and not ready:
                    self.assertGreater(expected, 0)
                else:
                    self.assertEqual(expected, 0)
                args = (holdings, holdings, market, reserved, nobles, tokens, bank)
                reference = core._player_value_cached(*args, base)
                value = core._player_value_cached(*args, pressured)
                self.assertAlmostEqual(reference - value, expected)
                self.assertAlmostEqual(core._player_value_fast_cached(*args, pressured), value)
                for compact in (False, True):
                    search = Search(0, LEVELS['fast'], None, params=pressured)
                    search.compact_caches = compact
                    evaluator = prepared_value(search, holdings, holdings, market, reserved, nobles)
                    self.assertAlmostEqual(evaluator(tokens, bank), value)

    def test_deferred_ordering_materializes_exact_boards_without_double_counting(self):
        from tests.scenarios import crowded_game
        for actor, root in product((0, 1), (0, 1)):
            game = crowded_game(actor, nobles=False)
            reference = Search(root, LEVELS["extreme"], None)
            expected = reference.ordered_children(game)
            search = Search(root, LEVELS["extreme"], None)
            pending = search.ordered_children(game, defer=True)
            self.assertEqual([(row[0], row[1]) for row in pending], [(row[0], row[1]) for row in expected])
            self.assertTrue(any(row[2] is search.deferred_marker for row in pending))
            nodes = search.nodes
            complete = search.ordered_children(game)
            self.assertEqual([(row[0], row[1], row[2]) for row in complete], expected)
            self.assertEqual(search.nodes, nodes)
            self.assertEqual(search.nodes, reference.nodes)
            self.assertEqual(search.materialized_children, search.deferred_children)
            default_buy = next(move for move in search.candidates(game) if move["action"] == "buy")
            from gemulator.engine import default_payment
            explicit = dict(default_buy, payment=default_payment(game["players"][actor], default_buy["card_id"]))
            left, right = Search(root, LEVELS["extreme"], None), Search(root, LEVELS["extreme"], None)
            a, b = left.transition(game, explicit), right.transition(game, explicit)
            from gemulator.ai.core import _search_key
            expected = left.expanded_children(game, left.candidates(game), [(left.score_after(game, a), explicit, a)], {_search_key(a)})
            pending = right.expanded_children(game, right.candidates(game), [(right.score_after(game, b), explicit, b)], {_search_key(b)}, defer=True)
            self.assertEqual([(row[0], row[1]) for row in pending], [(row[0], row[1]) for row in expected])
            self.assertEqual(right.nodes, left.nodes)

    def test_deferred_search_preserves_exact_scores_and_bounds_for_both_seats(self):
        for actor, root in product((0, 1), (0, 1)):
            game = narrow_search_position(actor)
            for alpha, beta in ((-float("inf"), float("inf")), (-2, 2), (100, 101)):
                reference = Search(root, LEVELS["extreme"], None)
                reference.defer_children = False
                search = Search(root, LEVELS["extreme"], None)
                self.assertEqual(search.minimax(game, 3, alpha, beta), reference.minimax(game, 3, alpha, beta))
                self.assertEqual(search.nodes, reference.nodes)

    def test_bulk_completion_preserves_all_ordered_commands_and_noble_branches(self):
        from tests.scenarios import crowded_game
        for actor, nobles, empty_gold in product((0, 1), (False, True), (False, True)):
            game = crowded_game(actor, nobles=nobles)
            if empty_gold:
                game["players"][1-actor]["tokens"]["gold"] = game["bank"]["gold"]
                game["bank"]["gold"] = 0
            reference = Search(actor, LEVELS["extreme"], None)
            reference.complete_candidates = lambda board, moves: [plan for move in moves for plan in reference.complete_moves(board, move)]
            expected = reference.candidates(game)
            actual = Search(actor, LEVELS["extreme"], None)
            commands = actual.candidates(game)
            self.assertEqual(commands, expected)
            self.assertEqual(actual.nodes, reference.nodes)
            self.assertIs(actual.candidates(game), commands)
            saved = deepcopy(commands)
            for command in commands:
                child = actual.transition(game, command)
                self.assertNotIn(child["phase"], ("return_tokens", "choose_noble"))
            self.assertEqual(commands, saved)

    def test_interior_dedup_keeps_first_equivalent_turn_and_full_review_choices(self):
        from gemulator.ai import core
        from tests.scenarios import crowded_game
        for actor, nobles in product((0, 1), (False, True)):
            game = crowded_game(actor, nobles=nobles)
            search = Search(actor, LEVELS["extreme"], None)
            all_commands = search.candidates(game)
            first, expected = set(), []
            for move in all_commands:
                if move["action"] == "take":
                    key = core._exchange_key(move)
                    if key in first:
                        continue
                    first.add(key)
                expected.append(move)
            distinct = search.candidates(game, distinct=True)
            self.assertEqual(distinct, expected)
            self.assertLess(len(distinct), len(all_commands))
            self.assertIs(search.candidates(game), all_commands)
            self.assertIs(search.candidates(game, distinct=True), distinct)
            self.assertGreater(search.deduplicated_moves, 0)
            changed = deepcopy(game)
            changed["market"]["1"].reverse()
            expected_changed = Search(actor, LEVELS["extreme"], None).candidates(changed, distinct=True)
            self.assertEqual(search.candidates(changed, distinct=True), expected_changed)
            self.assertGreater(search.take_cache_hits, 0)
            # Cached coin plans still acquire the current noble choices and
            # may never carry a previous material's mandatory followup.
            changed["nobles"] = []
            expected_changed = Search(actor, LEVELS["extreme"], None).candidates(changed, distinct=True)
            self.assertEqual(search.candidates(changed, distinct=True), expected_changed)
            self.assertLessEqual(search.cached_take_moves, 6000)
            changed["phase"] = "finished"
            self.assertEqual(search.candidates(changed, distinct=True), [])

    def test_prepared_values_preserve_policy_resources_and_cache_eviction(self):
        from pathlib import Path
        from gemulator.ai import core
        from gemulator.ai.leaf import prepared_value
        from gemulator.ai.params import DEFAULT_AI_PARAMS, player_params
        from tests.scenarios import crowded_game
        best = json.loads((Path(__file__).resolve().parents[1] / "config/ai_params_best.json").read_text(encoding="utf-8"))
        rng = random.Random(94)
        for params in (DEFAULT_AI_PARAMS,) + tuple(player_params(best)):
            search = Search(0, LEVELS["extreme"], None, params=params)
            search.compact_caches = True
            game = crowded_game(0, nobles=False)
            market = tuple(card for row in game["market"].values() for card in row)
            for reserved in ((), (market[-1],), market[-2:]):
                holdings = ((2, 1, 3, 1, 2), 7)
                other = ((1, 3, 0, 2, 2), 9)
                prepared = prepared_value(search, holdings, other, market, reserved, ("n01", "n03"))
                self.assertIs(prepared, prepared_value(search, holdings, other, market, reserved, ("n01", "n03")))
                samples = [(tuple(rng.randrange(5) for _ in range(5)) + (rng.randrange(6),),
                            tuple(rng.randrange(5) for _ in range(5))) for _ in range(400)]
                samples.extend([((256, 1, 2, 0, 0, 0), (0, 4, 0, 1, 0)), ((-1, 1, 2, 0, 0, 0), (0, 4, 0, 1, 0)), ((13, 0, 0, 0, 0, 0), (1, 1, 1, 1, 1)), ((14, 0, 0, 0, 0, 0), (1, 1, 1, 1, 1)), samples[0]])
                for tokens, bank in samples:
                    expected = core._player_value_cached(holdings, other, market, reserved, ("n01", "n03"), tokens, bank, params)
                    self.assertEqual(prepared(tokens, bank), expected)
            distances, order, _ = search.leaf_distances[holdings[0]]
            self.assertLessEqual(len(distances), 1024)
            self.assertEqual(set(order), set(distances))
            changed = params.to_dict()
            changed["gold_value"] += 1.75
            second = Search(0, LEVELS["extreme"], None, params=changed)
            altered = prepared_value(second, holdings, other, market, reserved, ("n01", "n03"))
            self.assertNotEqual(altered((1, 1, 1, 1, 1, 2), (1, 1, 1, 1, 1)),
                                prepared((1, 1, 1, 1, 1, 2), (1, 1, 1, 1, 1)))
        from gemulator.ai import native
        import sys
        alternate = native._load(core.__file__, "gemulator.ai._leaf_test_core")
        original_features = alternate._strategic_features
        def changed_features(*args):
            base, features = original_features(*args)
            return base + 19, features
        alternate._strategic_features = changed_features
        try:
            isolated = alternate.Search(0, LEVELS["extreme"], None)
            own_source = prepared_value(isolated, holdings, other, market, reserved, ("n01", "n03"))
            tokens, bank = (1, 1, 1, 1, 1, 2), (1, 1, 1, 1, 1)
            self.assertEqual(own_source(tokens, bank), alternate._player_value_fast_cached(
                holdings, other, market, reserved, ("n01", "n03"), tokens, bank))
        finally:
            sys.modules.pop(alternate.__name__, None)

    def test_direct_frontier_matches_rules_for_payments_reserves_returns_and_repetition(self):
        from gemulator.ai.leaf import direct_leaf
        from tests.scenarios import crowded_game
        for actor, root, empty_deck in product((0, 1), (0, 1), (False, True)):
            game = crowded_game(actor, nobles=False)
            player = game["players"][actor]
            player["tokens"]["white"] -= 2
            player["tokens"]["gold"] += 2
            game["bank"]["white"] += 2
            game["bank"]["gold"] -= 2
            player["reserved"] = [game["decks"]["1"].pop()]
            player["public_reserved"] = player["reserved"].copy()
            if empty_deck:
                game["decks"]["1"] = []
            search = Search(root, LEVELS["extreme"], None)
            moves = search.candidates(game)
            history = []
            for kind in ("take", "buy", "reserve"):
                move = next(move for move in moves if move["action"] == kind)
                child = search.transition(game, move)
                history.extend([(child["current_player"], public_position_key(child))] * 2)
            search = Search(root, LEVELS["extreme"], None, recent_positions=history)
            evaluate = direct_leaf(search, game)
            saved = deepcopy(game)
            kinds, blind, variants, returns = set(), 0, 0, 0
            for move in moves:
                actual = evaluate(move)
                if actual is None:
                    continue
                child = search.transition(game, move)
                expected = search.frontier_value(child) - search.transition_cost(game, child) * (1 if actor == root else -1)
                self.assertEqual(actual, expected, move)
                kinds.add(move["action"])
                blind += int("level" in move)
                variants += int("payment" in move)
                returns += int("return_tokens" in move)
            self.assertEqual(kinds, {"take", "buy", "reserve"})
            self.assertTrue(blind and variants and returns)
            self.assertEqual(game, saved)

    def test_shared_leaf_preparations_keep_sampled_draws_and_visibility_separate(self):
        from gemulator.ai.leaf import direct_leaf
        from tests.scenarios import crowded_game
        for actor, root in product((0, 1), (0, 1)):
            game = crowded_game(actor, nobles=False)
            game['players'][actor]['reserved'] = [game['decks']['1'].pop()]
            changed = deepcopy(game)
            for deck in changed['decks'].values():
                deck.reverse()
            search = Search(root, LEVELS['extreme'], None)
            first, second = direct_leaf(search, game), direct_leaf(search, changed)
            self.assertEqual(search.leaf_context_hits, 1)
            different = False
            for move in search.candidates(game):
                values = []
                for board, evaluate in ((game, first), (changed, second)):
                    actual = evaluate(move)
                    if actual is not None:
                        after = search.transition(board, move)
                        expected = search.frontier_value(after) - search.transition_cost(board, after) * (1 if actor == root else -1)
                        self.assertAlmostEqual(actual, expected, places=9, msg=str(move))
                    values.append(actual)
                different |= values[0] != values[1]
            self.assertTrue(different)
            changed['players'][actor]['public_reserved'] = changed['players'][actor]['reserved'].copy()
            direct_leaf(search, changed)
            self.assertEqual(search.leaf_context_hits, 1)
            resources = deepcopy(game)
            resources['players'][actor]['tokens']['white'] -= 1
            resources['players'][actor]['tokens']['gold'] += 1
            resources['bank']['white'] += 1
            resources['bank']['gold'] -= 1
            evaluate = direct_leaf(search, resources)
            self.assertEqual(search.leaf_context_hits, 2)
            for move in search.candidates(resources):
                actual = evaluate(move)
                if actual is not None:
                    after = search.transition(resources, move)
                    expected = search.frontier_value(after) - search.transition_cost(resources, after) * (1 if actor == root else -1)
                    self.assertAlmostEqual(actual, expected, places=9, msg=str(move))

    def test_shared_leaf_preparations_do_not_hide_a_dangerous_new_market_card(self):
        from gemulator.ai.leaf import direct_leaf
        for actor in (0, 1):
            game = threat_position(1 - actor)
            game['current_player'] = actor
            # Leave only a quiet market card; the opponent's discounted winning
            # target is an unseen replacement rather than a current threat.
            for level, row in game['market'].items():
                game['decks'][level].extend(row)
                row.clear()
            game['decks']['1'].remove('c001')
            game['market']['1'] = ['c001']
            game['decks']['2'].remove('c052')
            game['decks']['2'].append('c052')
            # A level-two public reservation is needed to expose that top.
            quiet = next(card for card in game['decks']['2'] if CARDS[card]['points'] == 1)
            game['decks']['2'].remove(quiet)
            game['market']['2'] = [quiet]
            safe = deepcopy(game)
            safe['decks']['2'][-1], safe['decks']['2'][0] = safe['decks']['2'][0], safe['decks']['2'][-1]
            search = Search(actor, LEVELS['extreme'], None)
            evaluate_safe, evaluate_danger = direct_leaf(search, safe), direct_leaf(search, game)
            self.assertIsNotNone(evaluate_safe)
            self.assertEqual(search.leaf_context_hits, 1)
            move = dict(action='reserve', player_id=actor, card_id=quiet)
            self.assertIsNotNone(evaluate_safe(move))
            self.assertIsNone(evaluate_danger(move))
            opponent = game['players'][1 - actor]
            bonus = next(card for card in opponent['cards'] if CARDS[card]['level'] == 1 and CARDS[card]['bonus'] == 'blue')
            opponent['cards'].remove(bonus)
            game['decks']['1'].append(bonus)
            funded = deepcopy(game)
            funded['players'][1 - actor]['tokens']['blue'] += 1
            funded['bank']['blue'] -= 1
            search = Search(actor, LEVELS['extreme'], None)
            evaluate_unfunded, evaluate_funded = direct_leaf(search, game), direct_leaf(search, funded)
            self.assertEqual(search.leaf_context_hits, 1)
            self.assertIsNotNone(evaluate_unfunded(move))
            self.assertIsNone(evaluate_funded(move))


    def test_direct_frontier_keeps_noble_terminal_tactical_and_search_bounds(self):
        from gemulator.ai.leaf import direct_leaf
        from tests.scenarios import crowded_game
        for actor in (0, 1):
            quiet = new_game(seed=42)
            quiet["current_player"] = actor
            for card in [c for c in CARDS if CARDS[c]["level"] == 3 and CARDS[c]["points"] == 4][:2]:
                grant(quiet, 1 - actor, card)
            high_score = Search(actor, LEVELS["extreme"], None)
            fast = direct_leaf(high_score, quiet)
            self.assertIsNotNone(fast)  # Eight points alone do not imply a forcing purchase.
            take = next(move for move in high_score.candidates(quiet) if move["action"] == "take")
            child = high_score.transition(quiet, take)
            self.assertEqual(fast(take), high_score.frontier_value(child) - high_score.transition_cost(quiet, child))
            for root in (0, 1):
                game = crowded_game(actor, nobles=False)
                for alpha, beta in ((-float("inf"), float("inf")), (-2, 2), (100, 101)):
                    original = Search(root, LEVELS["extreme"], None)
                    original.direct_leaves = False
                    optimized = Search(root, LEVELS["extreme"], None)
                    self.assertEqual(optimized.minimax(game, 1, alpha, beta), original.minimax(game, 1, alpha, beta))
                    self.assertEqual(optimized.nodes, original.nodes)
                    self.assertGreater(optimized.direct_leaf_nodes, 0)
                game["final_round"] = True
                self.assertIsNone(direct_leaf(optimized, game))
                self.assertIsNone(direct_leaf(optimized, crowded_game(actor, nobles=True)))
            game = threat_position(actor)
            game["current_player"] = actor
            search = Search(actor, LEVELS["extreme"], None)
            evaluate = direct_leaf(search, game)
            winning = next(move for move in search.candidates(game) if move.get("card_id") == "c052" and move["action"] == "buy")
            self.assertIsNone(evaluate(winning))
            game["current_player"] = 1 - actor
            tactical = direct_leaf(search, game)
            if tactical is not None:
                take = next(move for move in search.candidates(game) if move["action"] == "take")
                self.assertIsNone(tactical(take))

    def decide(self, game, **kwargs):
        return choose_action(snapshot(game, game["current_player"]), "fast", time_limit=0.15, **kwargs)


    def test_all_modes_use_the_requested_depth_without_a_deadline_or_width_cap(self):
        self.assertEqual({level: settings["depth"] for level, settings in LEVELS.items()},
                         {"fast": 1, "standard": 2, "strong": 3, "extreme": 4})
        self.assertEqual({level: settings["worlds"] for level, settings in LEVELS.items()},
                         {"fast": 12, "standard": 12, "strong": 12, "extreme": 12})
        for level, settings in LEVELS.items():
            with self.subTest(level=level):
                self.assertIsNone(settings["seconds"])
                self.assertIsNone(settings["roots"])
                self.assertIsNone(settings["beam"])
                search = Search(0, settings, settings["seconds"])
                with patch("gemulator.ai.core.perf_counter", return_value=1e20):
                    search.check()
                self.assertIsNone(search.deadline)
                self.assertIsNone(search.max_nodes)
                self.assertTrue(search.full_width)
                children = search.ordered_children(new_game(seed=42))
                self.assertEqual(len(children), 30)


    def test_equal_reservations_prefer_real_card_potential_in_both_seats_and_candidate_orders(self):
        for seat, level, reverse in product((0, 1), LEVELS, (False, True)):
            with self.subTest(seat=seat, level=level, reverse=reverse):
                game = new_game(seed=42)
                game["current_player"] = seat
                cards = sorted(game["market"]["1"], key=lambda card: _card_potential(game, seat, card))
                worse, better = cards[0], cards[-1]
                self.assertLess(_card_potential(game, seat, worse), _card_potential(game, seat, better))
                moves = [{"action": "reserve", "card_id": card, "player_id": seat} for card in (worse, better)]
                if reverse:
                    moves.reverse()
                with patch.object(Search, "candidates", return_value=moves), \
                        patch.object(Search, "score_after", return_value=7), \
                        patch.object(Search, "frontier_value", return_value=0):
                    live = choose_action(snapshot(game, seat), level, max_nodes=1, seed=7)
                    review = analyze_position(snapshot(game, seat), level, max_nodes=1, seed=7)
                self.assertEqual(live.action["card_id"], better)
                self.assertEqual(review["recommendation"]["action"], live.action)


    def test_full_payment_enumeration_matches_exhaustive_gold_allocations(self):
        rng = random.Random(56)
        for _ in range(40):
            cost = tuple(rng.randrange(4) for _ in COLORS)
            tokens = tuple(rng.randrange(4) for _ in TOKEN_COLORS)
            expected = {(*paid, sum(cost) - sum(paid))
                        for paid in product(*(range(min(need, held) + 1) for need, held in zip(cost, tokens)))
                        if sum(cost) - sum(paid) <= tokens[-1]}
            self.assertEqual(set(_payment_counts(cost, tokens)), expected)
        game = new_game(seed=42)
        expose(game, "c001")
        for color in COLORS:
            game["players"][0]["tokens"][color] = 1
            game["bank"][color] -= 1
        game["players"][0]["tokens"]["gold"] = 3
        game["bank"]["gold"] -= 3
        for level, settings in LEVELS.items():
            with self.subTest(level=level):
                search = Search(0, settings, None)
                payments = [move for move in search.candidates(game) if move.get("card_id") == "c001" and move["action"] == "buy"]
                self.assertEqual(len(payments), 15)
                for move in payments:
                    apply_action(game, move)

    def test_full_search_keeps_every_legal_take_return(self):
        game = new_game(seed=42)
        for color in COLORS:
            game["players"][0]["tokens"][color] = 2
            game["bank"][color] -= 2
        tokens = {"white": 1, "blue": 1, "green": 1}
        taken = deepcopy(game["players"][0])
        for color, count in tokens.items():
            taken["tokens"][color] += count
        for level, settings in LEVELS.items():
            with self.subTest(level=level):
                search = Search(0, settings, None)
                plans = search.take_plans(game, tokens)
                self.assertEqual(len(plans), len(_return_options(taken)))
                self.assertGreater(len(plans), 6)
                for move in plans:
                    after = apply_action(game, move)
                    self.assertEqual(sum(after["players"][0]["tokens"].values()), 10)

    def test_full_reservations_branch_over_all_returns_and_nobles_in_the_same_turn(self):
        game = new_game(seed=42)
        game["nobles"] = ["n01", "n02"]
        for color in ("white", "blue", "green"):
            for card in [card for card in CARDS if CARDS[card]["bonus"] == color][:4]:
                grant(game, 0, card)
        for color in COLORS:
            game["players"][0]["tokens"][color] = 2
            game["bank"][color] -= 2
        target = game["market"]["1"][0]
        move = {"action": "reserve", "card_id": target, "player_id": 0}
        pending = apply_action(game, move)
        for level, settings in LEVELS.items():
            with self.subTest(level=level):
                search = Search(0, settings, None)
                plans = [candidate for candidate in search.candidates(game) if candidate.get("card_id") == target and candidate["action"] == "reserve"]
                self.assertEqual(len(plans), len(_return_options(pending["players"][0])) * 2)
                for plan in plans:
                    self.assertEqual(sum(plan["return_tokens"].values()), 1)
                    self.assertEqual([followup["action"] for followup in plan["followups"]], ["choose_noble"])
                    after = search.transition(game, plan)
                    self.assertNotEqual(after["current_player"], 0)
                    self.assertIn(plan["followups"][-1]["noble_id"], after["players"][0]["nobles"])
                    legacy = {key: value for key, value in plan.items() if key not in ("return_tokens", "followups")}
                    legacy["followups"] = [{"action": "return_tokens", "tokens": plan["return_tokens"], "player_id": 0}, *plan["followups"]]
                    sequential = search.transition(game, legacy)
                    for key in ("players", "bank", "market", "decks", "nobles", "phase", "turn", "current_player"):
                        self.assertEqual(after[key], sequential[key])


    def test_real_full_width_search_matches_replay_at_each_depth_for_both_seats(self):
        for seat, (level, depth) in product((0, 1), (("fast", 1), ("standard", 2), ("strong", 3), ("extreme", 4))):
            game = narrow_search_position(seat)
            before = deepcopy(game)
            view = snapshot(game, seat)
            decision = choose_action(view, level)
            review = analyze_position(view, level)
            self.assertEqual(decision.stats["depth"], depth)
            self.assertEqual(review["stats"]["depth"], depth)
            self.assertTrue(decision.stats["full_width"])
            self.assertIsNone(decision.stats["budget_seconds"])
            self.assertEqual(decision.stats["samples"], 12)
            self.assertEqual(len(review["actions"]), len(Search(seat, LEVELS[level], None).candidates(game)))
            self.assertEqual({record["depth"] for record in review["actions"]}, {depth})
            self.assertEqual(review["recommendation"]["action"], decision.action)
            self.assertEqual(review["recommendation"]["score"], decision.stats["value"])
            self.assertEqual(decision.stats["value"], max(item["score"] for item in review["actions"]))
            self.assertEqual(game, before)

    def test_sampling_seed_ignores_observer_prices_names_and_display_fields(self):
        game = new_game(seed=42)
        for tokens in ({"white": 2}, {"blue": 2}):
            game = apply_action(game, {"action": "take", "tokens": tokens, "player_id": game["current_player"]})
        actor = snapshot(game, 0)
        observer = snapshot(game, 1)
        before = deepcopy(observer)
        belief = _analysis_belief(observer)
        self.assertEqual(observer, before)
        self.assertNotEqual(actor["market"], observer["market"])
        self.assertEqual(_public_seed(actor), _public_seed(belief))
        decorated = deepcopy(actor)
        decorated["players"][0]["name"] = "another display name"
        decorated["market"]["1"][0].update(affordable=True, discounted_cost={"white": 99}, suggested_payment={"gold": 99})
        self.assertEqual(_public_seed(actor), _public_seed(decorated))
        moved = apply_action(game, {"action": "take", "tokens": {"red": 2}, "player_id": 0})
        self.assertNotEqual(_public_seed(actor), _public_seed(snapshot(moved, 1)))

    def test_mixed_known_and_hidden_reservations_conserve_cards_and_match_public_beliefs(self):
        for owner, reversed_hand in product((0, 1), (False, True)):
            game = mixed_reservation_position(owner)
            if reversed_hand:
                game["players"][owner]["reserved"].reverse()
            actor = game["current_player"]
            own = snapshot(game, actor)
            belief = _analysis_belief(snapshot(game, owner))
            self.assertEqual(_public_seed(own), _public_seed(belief))
            public = game["players"][owner]["public_reserved"][0]
            for seed in range(5):
                world = sample_position(belief, random.Random(seed))
                self.assertEqual(world, sample_position(own, random.Random(seed)))
                cards = [c for row in world["market"].values() for c in row] + [c for deck in world["decks"].values() for c in deck]
                cards += [c for p in world["players"] for c in p["cards"] + p["reserved"]]
                self.assertEqual(len(cards), 90)
                self.assertEqual(set(cards), set(CARDS))
                self.assertEqual(cards.count(public), 1)
                self.assertEqual({level: len(deck) for level, deck in world["decks"].items()}, own["deck_counts"])


    def test_full_hand_take_plans_include_returns_and_avoid_unchanged_boards(self):
        game = scarce_position({"blue": 1}, 1)
        self.assertEqual(sum(game["players"][1]["tokens"].values()), 10)
        view = snapshot(game, 1)
        for level in LEVELS:
            with self.subTest(level=level):
                decision = choose_action(view, level, time_limit=0.03, max_nodes=120)
                self.assertEqual(decision.action["action"], "take")
                self.assertEqual(sum(decision.action["return_tokens"].values()), 1)
                after = apply_action(game, decision.action)
                self.assertEqual(after["phase"], "action")
                self.assertEqual(sum(after["players"][1]["tokens"].values()), 10)
                self.assertNotEqual(public_position_key(game), public_position_key(after))
        search = Search(1, LEVELS["fast"], 1)
        plans = search.candidates(game)
        self.assertGreaterEqual(len({tuple(sorted(move["return_tokens"].items())) for move in plans}), 2)
        no_change = apply_action(game, {"action": "take", "tokens": {"blue": 1}, "return_tokens": {"blue": 1}, "player_id": 1})
        self.assertLess(search.score_after(game, no_change), search.evaluate(no_change))


    def test_take_winning_purchase_as_first_or_second_player(self):
        for seat in (0, 1):
            with self.subTest(seat=seat):
                game = threat_position(seat)
                game["current_player"] = seat
                decision = self.decide(game)
                after = apply_action(game, decision.action)
                self.assertEqual(decision.action["action"], "buy")
                self.assertGreaterEqual(score(after["players"][seat]), 15)
                if seat == 1:
                    self.assertEqual(after["winners"], [1])

    def test_reserve_blocks_opponents_immediate_winning_purchase(self):
        game = threat_position(1)
        decision = self.decide(game)
        self.assertEqual(decision.action["action"], "reserve")
        self.assertEqual(decision.action["card_id"], "c052")
        after = apply_action(game, decision.action)
        self.assertIn("c052", after["players"][0]["reserved"])


    def test_actual_purchase_uses_real_payment_instead_of_best_card_score(self):
        game = new_game(seed=42)
        expose(game, "c001")
        for color in COLORS:
            game["players"][0]["tokens"][color] = 1
            game["bank"][color] -= 1
        game["players"][0]["tokens"]["gold"] = 4
        game["bank"]["gold"] -= 4
        move = {"action": "buy", "card_id": "c001", "payment": {"gold": 4}, "player_id": 0}
        search = Search(0, LEVELS["fast"], 1)
        self.assertTrue(any(option.get("card_id") == "c001" and option.get("payment", {}).get("gold") == 4 for option in search.candidates(game)))
        view = snapshot(game, 0)
        before = deepcopy(view)
        analysis = analyze_position(view, "fast", time_limit=2, max_nodes=1, seed=7, actual_operation=recorded_operation(move))
        actual = analysis["actual_operation"]
        self.assertEqual(actual["status"], "scored")
        self.assertEqual(actual["action"]["payment"], {"gold": 4})
        record = next(item for item in analysis["actions"] if item["action"].get("card_id") == "c001" and item["action"].get("payment", {}).get("gold") == 4)
        self.assertEqual(actual["score"], record["score"])
        self.assertLess(actual["score"], analysis["cards"]["c001"]["alternatives"]["buy"]["score"])
        self.assertEqual(view, before)


    def test_analysis_cannot_see_real_blind_cards_or_draw_order(self):
        game = new_game(seed=10)
        game["current_player"] = 1
        game = apply_action(game, {"action": "reserve", "level": 1, "player_id": 1})
        changed = deepcopy(game)
        secret = changed["players"][1]["reserved"][0]
        replacement = changed["decks"]["1"][0]
        changed["players"][1]["reserved"][0] = replacement
        changed["decks"]["1"][0] = secret
        for deck in changed["decks"].values():
            deck.reverse()
        self.assertEqual(public_position_key(game), public_position_key(changed))
        self.assertEqual(public_position_key(game), public_position_key(snapshot(game, 0)))
        for actor in (0, 1):
            game["current_player"] = changed["current_player"] = actor
            first = analyze_position(snapshot(game, 0), time_limit=2, max_nodes=120, seed=7)
            second = analyze_position(snapshot(changed, 0), time_limit=2, max_nodes=120, seed=7)
            for key in ("cards", "decks", "actions", "recommendation", "hidden_reserved", "take_options"):
                self.assertEqual(first[key], second[key], (actor, key))
            self.assertNotIn(secret, json.dumps(first))
            self.assertNotIn(replacement, json.dumps(first))
            self.assertEqual(first["hidden_reserved"][0]["count"], 1)


if __name__ == "__main__":
    unittest.main()
