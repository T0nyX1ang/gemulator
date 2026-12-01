"""Score calibration reuses replay search and never changes move selection."""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gemulator.ai import core
from gemulator.ai.params import AIParams, player_params
from gemulator.api import Application, RequestError, validate_position
from gemulator.engine import affordable, new_game, snapshot
from gemulator.storage import GameStore
from scripts.calibrate_win_rate import CALIBRATION_BOUNDS, FIELDS, fit_coefficients
from tests.scenarios import assert_components, grant_card, narrow_search_position, scarce_position
from training.training import Gene, TrainingConfig, initialize


class WinRateTests(unittest.TestCase):
    def test_conversion_is_monotone_coherent_and_reuses_existing_scale(self):
        policy = AIParams(win_rate_advantage_weight=4, win_rate_score_bias=-0.3,
                          win_rate_draw_margin=0.1, world_value_scale=40)
        previous = -1
        for score in (-1e6, -40, 0, 40, 1e6):
            first = core.score_win_rate(score, 0, policy)
            second = core.score_win_rate(score, 1, policy)
            self.assertEqual(first['probabilities'], [second['probabilities'][1], second['probabilities'][0], second['probabilities'][2]])
            self.assertAlmostEqual(sum(first['probabilities']), 1)
            self.assertGreater(first['probabilities'][2], 0)
            self.assertNotIn('draw_probability', first)
            self.assertGreaterEqual(first['probabilities'][0], previous)
            self.assertTrue(all(0 <= p <= 1 for p in first['probabilities']))
            previous = first['probabilities'][0]
        expected = 1 / (1 + math.exp(-(4 * math.tanh(1) - 0.3 - 0.1)))
        self.assertAlmostEqual(core.score_win_rate(40, 0, policy)['probabilities'][0], expected)
        neutral = core.score_win_rate(0, 0, AIParams(win_rate_score_bias=0))
        self.assertEqual(neutral['probabilities'][0], neutral['probabilities'][1])
        for bias in (-1e6, 1e6):
            result = core.score_win_rate(1e6, 1, AIParams(win_rate_score_bias=bias))
            self.assertAlmostEqual(sum(result['probabilities']), 1)

    def test_new_fields_validate_and_terminal_analysis_needs_no_search(self):
        policy = AIParams(win_rate_score_bias=-0.7)
        self.assertEqual(AIParams.from_dict(policy.to_dict()), policy)
        self.assertEqual(Application(policy).request('/api/ai-params'), AIParams().to_dict())
        for config in ({'win_rate_advantage_weight': 0}, {'win_rate_advantage_weight': -1},
                       {'win_rate_draw_margin': -1}, {'win_rate_score_bias': True},
                       {'win_rate_score_bias': float('nan')}, {'win_rate_draw_margin': float('inf')}):
            with self.assertRaises(ValueError):
                AIParams(**config)
        game = new_game(seed=42)
        for winners, probabilities, draw in (([0], [1, 0], 0), ([1], [0, 1], 0), ([0, 1], [0, 0], 1)):
            game.update(phase='finished', winners=winners)
            with patch.object(core, '_search_position', side_effect=AssertionError('Unexpected search')):
                result = core.analyze_position(snapshot(game, 0))['win_rate']
            self.assertEqual(result['method'], 'terminal')
            self.assertEqual(result['probabilities'], probabilities + [draw])

    def test_calibration_does_not_change_decisions_and_automatic_analysis_searches_once(self):
        view = snapshot(narrow_search_position(0), 0)
        before = deepcopy(view)
        base = AIParams()
        calibrated = AIParams(win_rate_advantage_weight=3.5, win_rate_score_bias=-0.7,
                              win_rate_draw_margin=0.02)
        a = core.choose_action(view, 'standard', params=base)
        b = core.choose_action(view, 'standard', params=calibrated)
        self.assertEqual(a.action, b.action)
        self.assertEqual(a.stats['value'], b.stats['value'])
        with patch.object(core, '_search_position', wraps=core._search_position) as search:
            result = core.analyze_position(view, 'standard', params=calibrated)
        self.assertEqual(search.call_count, 1)
        self.assertTrue(search.call_args.kwargs['all_roots'])
        self.assertEqual(result['win_rate'], core.symmetric_win_rate(view, player_params(calibrated)))
        self.assertEqual(view, before)
        with self.assertRaises(core.SearchStopped):
            core.analyze_position(view, 'standard', params=calibrated, cancelled=lambda: True)

    def test_cache_hit_and_eviction_use_only_portable_ordered_mapping_operations(self):
        store = GameStore()
        # MicroPython OrderedDict lacks move_to_end and keyword popitem.
        store._analysis_cache = {(i, 0, 'fast'): {'stats': {}} for i in range(128)}
        _, _, cached = store.begin_analysis(level='fast')
        self.assertTrue(cached['cached'])
        job, _, _ = store.begin_analysis(level='standard')
        store.complete_analysis(job['id'], {'win_rate': {}})
        self.assertEqual(len(store._analysis_cache), 128)
        self.assertIn((0, 0, 'fast'), store._analysis_cache)
        self.assertNotIn((1, 0, 'fast'), store._analysis_cache)
        store._analysis_cancelled = {str(i): True for i in range(128)}
        store.cancel_analysis(0, 0, store._game['id'], store._session_id, 'fast', request_id='new')
        self.assertEqual(len(store._analysis_cancelled), 128)
        self.assertNotIn('0', store._analysis_cancelled)

    def test_actions_api_includes_win_rate_and_rejects_removed_mode(self):
        args = validate_position({'mode': ['actions']}, analysis=True)
        self.assertEqual(args['level'], 'extreme')
        self.assertEqual(args, validate_position({}, analysis=True))
        store = GameStore(ai_params=[{'win_rate_score_bias': 0.4}, {'win_rate_score_bias': -0.7}])
        store._game = narrow_search_position(0)
        store._start_history()
        app = Application(store=store)
        query = {'mode': ['actions'], 'level': ['fast']}
        job = app.begin_analysis(query)
        self.assertEqual(store._analysis_job['key'], (0, 0, 'fast'))
        self.assertEqual(job['params']['win_rate_score_bias'], 0.4)
        self.assertEqual([p['win_rate_score_bias'] for p in job['player_policies']], [0.4, -0.7])
        result = core.analyze_position(**{key: value for key, value in job.items() if key != 'id'})
        self.assertIsNotNone(result['win_rate'])
        self.assertTrue(result['actions'])
        self.assertEqual(result['win_rate']['method'], 'symmetric_score_conversion')
        self.assertEqual(result['win_rate']['information_scope'], 'public')
        self.assertEqual(len(result['win_rate']['scores']), 2)
        app.complete_analysis(job['id'], result)
        self.assertTrue(app.begin_analysis(query)['cached']['cached'])
        self.assertEqual(app.begin_analysis({'level': ['fast']})['cached']['win_rate'], result['win_rate'])
        for query in ({'mode': ['invalid']}, {'mode': ['win_rate']},
                      {'mode': ['win_rate'], 'samples': ['16']}, {'samples': ['8']}):
            with self.assertRaises(RequestError):
                validate_position(query, analysis=True)

    def test_public_view_estimates_hidden_purchases_without_disclosing_the_card(self):
        game = scarce_position({}, 0)
        player = game['players'][0]
        hidden = next(card for card in game['decks']['1'] if affordable(player, card))
        game['decks']['1'].remove(hidden)
        game['decks']['3'].append(player['reserved'][0])
        player['reserved'][0] = hidden
        player['public_reserved'] = player['reserved'][1:]
        # Every possible blind card is affordable, but the public market and
        # public reservations are not. Neither takes nor further reserves fit.
        for card in list(game['decks']['1']):
            if not affordable(player, card):
                grant_card(game, 1, card)
        assert_components(game)
        known = core.analyze_position(snapshot(game, 0), 'fast')
        self.assertIsNotNone(known['win_rate'])
        public = core.analyze_position(snapshot(game, 1), 'fast')
        self.assertEqual(public['status'], 'limited')
        self.assertIsNone(public['recommendation'])
        self.assertIsNotNone(public['win_rate'])
        self.assertEqual(known['win_rate'], public['win_rate'])
        self.assertAlmostEqual(sum(public['win_rate']['probabilities']), 1)
        self.assertEqual(public['actions'], [])
        replacement = game['decks']['1'][0]
        game['decks']['1'][0] = hidden
        player['reserved'][0] = replacement
        changed = core.analyze_position(snapshot(game, 1), 'fast')
        self.assertEqual(public['win_rate'], changed['win_rate'])

    def test_public_probabilities_use_both_policies_and_ignore_view_and_review_depth(self):
        from tests.scenarios import mixed_reservation_position
        game = mixed_reservation_position()
        policies = player_params([{'world_value_scale': 38, 'win_rate_score_bias': 0.6},
                                  {'world_value_scale': 62, 'win_rate_score_bias': -0.8, 'gold_value': 4}])
        store = GameStore(ai_params=policies)
        store._game = game
        store._start_history()
        first = store.analysis(viewer=0, level='fast')['win_rate']
        second = store.analysis(viewer=1, level='standard')['win_rate']
        self.assertEqual(first, second)
        self.assertEqual(first['samples'], 12)
        v0, v1 = first['scores']
        signal = (math.tanh(v0 / 38) - math.tanh(v1 / 62)) / 2
        self.assertEqual(first['signal'], signal)
        z = policies[0].win_rate_advantage_weight * signal + policies[0].win_rate_score_bias
        d = policies[0].win_rate_draw_margin
        self.assertEqual(first['probabilities'], core._outcome_probabilities(z, d))
        self.assertEqual(core._outcome_probabilities(-z, d),
                         [first['probabilities'][1], first['probabilities'][0], first['probabilities'][2]])

    def test_blind_reservation_already_has_an_action_score_and_win_rate(self):
        result = core.analyze_position(snapshot(new_game(seed=42), 0), 'fast')
        self.assertIsNotNone(result['win_rate'])
        self.assertTrue(all(result['decks'][str(level)]['kind'] == 'action' for level in (1, 2, 3)))
        self.assertTrue(any(a['action'].get('level') == 1 for a in result['actions']))

    def test_public_search_endgame_is_an_estimate_and_respects_information_scope(self):
        from tests.scenarios import mixed_reservation_position

        policies = player_params()
        game = new_game(seed=42)
        stats = dict(full_width=True, depth=4, depth_limit=4, value=100030.0, samples=12)
        for actor in (0, 1):
            game['current_player'] = actor
            first, second = (core.symmetric_win_rate(snapshot(game, viewer), policies, search_stats=stats)
                             for viewer in (0, 1))
            self.assertEqual(first, second)
            self.assertEqual(first['method'], 'sampled_endgame')
            self.assertEqual(first['samples'], 12)
            self.assertGreater(first['probabilities'][actor], 0.98)
            self.assertLess(first['probabilities'][actor], 1)
        view = snapshot(game, 0)
        base = core.symmetric_win_rate(view, policies)
        self.assertEqual(core.symmetric_win_rate(view, policies, search_stats=dict(stats, depth=3)), base)
        self.assertEqual(core.symmetric_win_rate(view, policies, search_stats=dict(stats, samples=1)), base)
        hidden = mixed_reservation_position()
        rates = [core.symmetric_win_rate(snapshot(hidden, viewer), policies, search_stats=stats) for viewer in (0, 1)]
        self.assertEqual(rates[0], rates[1])
        self.assertEqual(rates[0]['method'], 'symmetric_score_conversion')

    def test_public_endgame_checks_every_refill_before_claiming_a_certain_outcome(self):
        from gemulator.engine import apply_action
        from tests.scenarios import threat_position

        policies = player_params()
        game = threat_position(0)
        view = snapshot(game, 1)
        rate = core.symmetric_win_rate(view, policies)
        self.assertEqual(rate['method'], 'forced_result')
        self.assertEqual(rate['probabilities'], [1, 0, 0])
        counterexample = game['decks']['2'][0]
        with patch.object(core.Search, '_last_reply_value',
                          side_effect=lambda board: -100000 if counterexample in board['market']['2'] else 100000):
            self.assertIsNone(core._public_last_round_winners(view))
        after = apply_action(game, dict(action='buy', player_id=0, card_id='c052'))
        for viewer in (0, 1):
            rate = core.symmetric_win_rate(snapshot(after, viewer), policies)
            self.assertEqual(rate['method'], 'forced_result')
            self.assertEqual(rate['probabilities'], [1, 0, 0])

    def test_calibration_fields_are_absent_from_default_space_and_ignored_in_legacy_space(self):
        root = Path(__file__).resolve().parents[1]
        space = json.loads((root / 'training/config/ai_training_space.json').read_text(encoding='utf-8'))
        self.assertEqual(len(space), 43)
        self.assertTrue(set(FIELDS).isdisjoint(row['path'] for row in space))
        genes = [Gene(name, *bounds) for name, bounds in CALIBRATION_BOUNDS.items()]
        with tempfile.TemporaryDirectory() as directory:
            manifest, _ = initialize(Path(directory) / 'run', TrainingConfig(generations=1),
                                     initial=AIParams(win_rate_score_bias=-0.7),
                                     space=(Gene('gold_value', 0.4, 4), *genes))
        self.assertEqual([g['path'] for g in manifest['space']], ['gold_value'])
        self.assertEqual(manifest['initial']['params'][0]['win_rate_score_bias'], -0.7)

    def test_records_without_calibration_use_configured_seats_and_keep_strategy_weights(self):
        source = Application([{'gold_value': 1}, {'gold_value': 3}])
        record = source.export_session()
        for policy in record['ai_params']:
            for name in FIELDS:
                policy.pop(name)
        original = deepcopy(record)
        app = Application([{'win_rate_score_bias': 0.4}, {'win_rate_score_bias': -0.7}])
        state = app.restore_session(record)
        self.assertEqual([p['gold_value'] for p in state['ai_params']], [1, 3])
        self.assertEqual([p['win_rate_score_bias'] for p in state['ai_params']], [0.4, -0.7])
        self.assertEqual(record, original)
        record['ai_params'] = dict(record['ai_params'][0], win_rate_score_bias=0.9)
        state = app.restore_session(record)
        self.assertEqual([p['win_rate_score_bias'] for p in state['ai_params']], [0.9, 0.9])

    def test_dependency_free_fit_recovers_known_three_outcome_probabilities(self):
        expected = AIParams(win_rate_advantage_weight=3, win_rate_score_bias=-0.4, win_rate_draw_margin=0.1)
        rows = []
        for signal in (-0.8, -0.4, 0, 0.4, 0.8):
            result = core.score_win_rate(expected.world_value_scale * math.atanh(signal), 0, expected)
            probabilities = (result['probabilities'][0], result['probabilities'][2], result['probabilities'][1])
            rows.extend((signal, outcome, p) for outcome, p in enumerate(probabilities))
        fitted = fit_coefficients(rows, ((0.05, 16), (-8, 8), (0, 4)))
        for name in FIELDS:
            self.assertAlmostEqual(fitted[name], getattr(expected, name), places=3)
        clipped = fit_coefficients(rows, ((0.05, 1), (-8, 8), (0, 4)))
        self.assertLessEqual(clipped['win_rate_advantage_weight'], 1)
