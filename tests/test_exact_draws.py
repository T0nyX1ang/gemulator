"""Chance enumeration and its bounds agree with unpruned expectation."""
import math
import unittest

from gemulator import engine
from gemulator.ai.params import AIParams
from scripts.benchmark_exact_draws import ExactDrawSearch, beliefs


class ExactDrawTests(unittest.TestCase):
    def game(self):
        game = engine.new_game(seed=42)
        game['nobles'] = []
        game['market'] = {'1': ['c001'], '2': [], '3': []}
        game['decks'] = {'1': ['c002', 'c003', 'c004'], '2': [], '3': []}
        return game

    def test_draws_cover_every_card_and_do_not_replace_consumed_cards(self):
        game = self.game()
        search = ExactDrawSearch(0, AIParams())
        children = search.successors(game, dict(action='reserve', level=1, player_id=0))
        self.assertEqual({c['players'][0]['reserved'][-1] for c in children}, set(game['decks']['1']))
        for child in children:
            drawn = child['players'][0]['reserved'][-1]
            grandchildren = search.successors(child, dict(action='reserve', level=1, player_id=1))
            self.assertEqual(len(grandchildren), 2)
            self.assertTrue(all(drawn not in g['players'][1]['reserved'] for g in grandchildren))
        refills = search.successors(game, dict(action='reserve', card_id='c001', player_id=0))
        self.assertEqual({c['market']['1'][0] for c in refills}, set(game['decks']['1']))
        self.assertEqual(game['decks']['1'], ['c002', 'c003', 'c004'])

    def test_pruning_and_warm_bound_cache_match_brute_force(self):
        game = self.game()
        params = AIParams()
        reference = ExactDrawSearch(0, params)

        def brute(board, depth, offset=0):
            if depth == 0 or board['phase'] == 'finished':
                return math.tanh((reference.search.evaluate(board)-offset)/params.world_value_scale)
            sign = 1 if board['current_player'] == 0 else -1
            values = []
            for move in reference.search.candidates(board):
                children = reference.successors(board, move)
                values.append(sum(brute(c, depth-1, offset+sign*reference.search.transition_cost(board,c)) for c in children)/len(children))
            return (max if sign == 1 else min)(values)

        expected = brute(game, 2)
        search = ExactDrawSearch(0, params)
        search.value(game, 2, alpha=0.8, beta=0.9)
        self.assertAlmostEqual(search.value(game, 2), expected, places=12)
        self.assertGreater(search.cutoffs, 0)
        game['players'][0]['reserved']=['c071','c072','c073']
        game['players'][1]['reserved']=['c074','c075','c076']
        self.assertAlmostEqual(ExactDrawSearch(0,params,events='blind').value(game,2),brute(game,2),places=12)
        game.update(final_round=True, current_player=1)
        self.assertAlmostEqual(ExactDrawSearch(0,params).value(game,4), brute(game,1), places=12)

    def test_initial_beliefs_depend_only_on_visible_information(self):
        game = engine.new_game(seed=42)
        game = engine.apply_action(game, dict(action='reserve', level=1, player_id=0))
        view = engine.snapshot(game, 1)
        all_beliefs = beliefs(view)
        self.assertEqual(len(all_beliefs), 36)
        self.assertAlmostEqual(sum(w for _,w in all_beliefs), 1)
        cards = {b['players'][0]['reserved'][0] for b,_ in all_beliefs}
        visible = {c['id'] for c in view['market']['1']}
        self.assertFalse(cards & visible)

