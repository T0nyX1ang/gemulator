"""Offline MCTS extensions for self-play and candidate evaluation."""

import math
from collections import namedtuple

from gemulator.ai.mcts.search import MCTSSearch, _distribution, _root_priors
from gemulator.ai.training import TrainingSearchSettings
from gemulator.compat import make_rng
from gemulator.engine import score

TrainingSearchResult = namedtuple("TrainingSearchResult", ("decision", "policy_target", "q", "full_search", "action_specs"))


def terminal_winners(game, limit=0):
    if game["phase"] == "finished":
        return tuple(game["winners"])
    if limit and game["phase"] == "action" and game["turn"] > limit:
        turns = sum(player["turns"] for player in game["players"])
        if turns >= limit and turns % 2 == 0:
            ranks = [(score(player), -len(player["cards"])) for player in game["players"]]
            return tuple(seat for seat, rank in enumerate(ranks) if rank == max(ranks))
    return ()


def _training_root_priors(priors, settings, rng):
    # Legacy labels normalize even at unit temperature when noise is on.
    if settings.prior_temperature == 1 and settings.dirichlet_alpha and settings.dirichlet_epsilon:
        priors = _distribution(priors)
    return _root_priors(priors, settings, rng)


def _pruned_counts(node, settings, choices):
    counts = node.counts(choices)
    if not node.n:
        return counts
    best = max(range(len(counts)), key=lambda i: counts[i])
    exploration = settings.cpuct * math.sqrt(node.n)
    best_index, best_prior = choices[best]
    target = node.edge_q[best_index] + exploration * best_prior / (counts[best] + 1)
    for i, (index, prior) in enumerate(choices):
        count = counts[i]
        gap = target - node.edge_q[index]
        if count and i != best and gap > 0:
            force_count = int(math.sqrt(settings.forced_playouts_k * prior * node.n))
            minimum = math.ceil(exploration * prior / gap - 1)
            counts[i] = min(count, max(count - force_count, minimum, 0))
    counts = [count if count > 1 else 0 for count in counts]
    return counts if any(counts) else node.counts(choices)


class TrainingMCTSSearch(MCTSSearch):
    """Reuse the same tree and PUCT while extending offline search policies.

    selfplay=False retains the evaluation arena's full budget, independent root
    noise stream, and optional sampled action temperature.
    """

    @staticmethod
    def validate_settings(settings):
        if not isinstance(settings, TrainingSearchSettings):
            raise TypeError("Offline search requires TrainingSearchSettings.")

    def __init__(self, model, *, settings=None, seed=0, selfplay=True, noble_order=None, zero_sum_values=False, rng=None):
        if settings is None:
            settings = (
                TrainingSearchSettings() if selfplay else TrainingSearchSettings(prior_temperature=1, dirichlet_epsilon=0)
            )
        super().__init__(model, settings=settings, noble_order=noble_order, zero_sum_values=zero_sum_values)
        self.rng = make_rng(seed) if rng is None else rng
        self.selfplay = selfplay

    def search(self, view, *, temperature=None, greedy=False, **options):
        self._temperature = temperature
        self._greedy = greedy
        return super().search(view, **options)

    def _search_budget(self, view):
        temperature = self._temperature
        if temperature is None:
            temperature = self.settings.selfplay_temperature(view["turn"]) if self.selfplay else 0
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Action temperature must be finite and nonnegative.")
        self._action_temperature = temperature
        self._full_search = not self.selfplay or self.rng.random() < self.settings.full_probability
        self._forced = self.selfplay and self._full_search and self.settings.forced_playouts
        return (
            self.settings.simulations if self._full_search else max(1, self.settings.simulations // self.settings.full_ratio)
        )

    def _prior_context(self, root_choices, opening_seed, apply_root_prior):
        if self.selfplay:
            return apply_root_prior and self._full_search, None
        return super()._prior_context(root_choices, opening_seed, apply_root_prior)

    def _reset_root(self):
        return self.selfplay and self._full_search

    def _transform_root(self, priors, position, view, visible_key, opening_seed, noisy):
        if self.selfplay:
            return _training_root_priors(priors, self.settings, self.rng)
        return super()._transform_root(priors, position, view, visible_key, opening_seed, noisy)

    def _terminal_winners(self, board):
        return terminal_winners(board, self.settings.max_turns)

    def _pick_root(self, node, choices):
        if not self._forced:
            return super()._pick_root(node, choices)
        quota = self.settings.forced_playouts_k * (node.n + node.in_flight + 1)

        def priority(index, prior, count):
            if count < int(math.sqrt(prior * quota)):
                return 1e6 + prior
            return None

        return node.pick(self.settings, True, choices, priority=priority)

    def _root_counts(self, choices, excluded):
        if self._forced and not excluded:
            return _pruned_counts(self._root, self.settings, choices)
        return super()._root_counts(choices, excluded)

    def _choose_root(self, position, choices, counts, excluded):
        if self._greedy:
            return super()._choose_root(position, choices, counts, excluded)
        if excluded or self._action_temperature <= 0.02:
            top = max(counts)
            indices = [i for i, visits in enumerate(counts) if visits == top]
            return indices[int(self.rng.random() * len(indices))]
        weights = _distribution(counts, self._action_temperature)
        return self.rng.choices(range(len(weights)), weights)[0]

    def _make_result(self, decision, position, choices, counts):
        policy = _distribution(counts)
        if len(choices) != len(position.actions):
            probabilities = {edge: probability for (edge, _), probability in zip(choices, policy, strict=True)}
            policy = tuple(probabilities.get(edge, 0.0) for edge, _ in position.choices)
        return TrainingSearchResult(decision, policy, self._root.q, self._full_search, position.actions)
