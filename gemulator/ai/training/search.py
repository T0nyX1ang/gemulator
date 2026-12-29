"""Training seeds, search settings, and offline MCTS for self-play and evaluation."""

import math
from collections import namedtuple
from enum import IntEnum

from gemulator.ai.mcts.board import _with_draw_card
from gemulator.ai.mcts.search import MCTSSearch, SearchSettings, _distribution, _root_priors
from gemulator.compat import dataclass, make_rng
from gemulator.engine import score


def run_seed(seed, saved=None):
    if seed is None:
        seed = saved
    if seed is None:
        return make_rng().getrandbits(64)
    if type(seed) is not int or seed < 0:
        raise ValueError("Training seeds must be nonnegative integers.")
    return seed


class SeedStream(IntEnum):
    # Keep IDs stable when adding new streams so existing runs remain reproducible.
    DISTILL = 1
    DEEP = 2
    REPLAY = 3
    ADAPTER = 4
    ARENA_PLAYER = 5
    SELFPLAY_PLAYER = 6
    ROUND_GAMES = 7
    ROUND_FIT = 8
    ROUND_ARENA = 9

    def derive(self, seed, index=0):
        """Pack the parent seed, 32-bit seat or round index, and 8-bit stream ID."""
        if type(seed) is not int or seed < 0 or type(index) is not int or not 0 <= index < 2**32:
            raise ValueError("Invalid parent seed or stream index.")
        return (seed << 40) | (index << 8) | self.value


@dataclass(frozen=True, slots=True)
class TrainingSearchSettings(SearchSettings):
    """Extend common search parameters with self-play and evaluation controls."""

    prior_temperature: float = 1.1
    dirichlet_epsilon: float = 0.25
    chance_alpha: float = 0.35
    forced_playouts: bool = True
    forced_playouts_k: float = 1.5
    full_probability: float = 0.25
    full_ratio: int = 5
    temperature_start: float = 1.25
    temperature_end: float = 0.8
    temperature_half_life: int = 6
    arena_temperature_turns: int = -1
    max_turns: int = 124

    def __post_init__(self):
        SearchSettings.__post_init__(self)
        if not math.isfinite(self.chance_alpha) or not 0 <= self.chance_alpha <= 1:
            raise ValueError("Invalid chance widening exponent.")
        integers = (self.full_ratio, self.temperature_half_life, self.arena_temperature_turns, self.max_turns)
        if (
            any(type(n) is not int for n in integers)
            or self.full_ratio < 1
            or self.temperature_half_life == 0
            or self.arena_temperature_turns < -1
            or self.max_turns < 0
            or self.max_turns % 2
        ):
            raise ValueError("Invalid training search ratio, temperature schedule, or even turn limit.")
        values = (self.forced_playouts_k, self.full_probability, self.temperature_start, self.temperature_end)
        if (
            any(not math.isfinite(x) for x in values)
            or self.forced_playouts_k < 0
            or not 0 <= self.full_probability <= 1
            or min(self.temperature_start, self.temperature_end) < 0
        ):
            raise ValueError("Invalid forced exploration, full-search probability, or action temperature.")

    def as_play(self, **overrides):
        """Project shared values into an ordinary play configuration."""
        values = {name: getattr(self, name) for name in SearchSettings.__annotations__}
        values.update(overrides)
        return SearchSettings(**values)

    def selfplay_temperature(self, ply):
        half = self.temperature_half_life
        if half < 0:
            return self.temperature_start if ply <= -half else self.temperature_end
        return self.temperature_end + (self.temperature_start - self.temperature_end) * 0.5 ** (ply / half)

    def arena_temperature(self, ply):
        if self.arena_temperature_turns >= 0:
            return 0.5 if ply <= self.arena_temperature_turns else 0.0
        return 0.5 * 0.5 ** (ply / abs(self.temperature_half_life))


def _upgrade_training_priors(saved):
    """Interpret old evolution/arena manifests with their original training semantics."""
    if "dirichlet_epsilon" not in saved:
        if not saved.get("dirichlet_alpha", 0.3):
            # Previously alpha=0 also disabled temperature.
            saved["prior_temperature"] = 1.0
            saved["dirichlet_epsilon"] = 0.0
        else:
            saved["dirichlet_epsilon"] = 0.25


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


class _Chance:
    """Sampled outcomes for one concrete parent and action, never shared across worlds."""

    __slots__ = ("move", "level", "remaining", "outcomes", "visits")

    def __init__(self, move, level, prepared, first):
        self.move = move
        self.level = level
        self.remaining = prepared["decks"][level][:-1]
        self.outcomes = [first]
        self.visits = 0


class OfflineMCTSSearch(MCTSSearch):
    """Use play's selection and terminal rules with optional offline draw widening."""

    @staticmethod
    def validate_settings(settings):
        if not isinstance(settings, TrainingSearchSettings):
            raise TypeError("Offline search requires TrainingSearchSettings.")

    def _root_identity(self, board, observer, root_choices, excluded):
        identity = super()._root_identity(board, observer, root_choices, excluded)
        if self.settings.chance_alpha:
            # Isolate chance draws from play temperature, noise and the real deck.
            self._chance_rng = make_rng(int.from_bytes(identity[0], "big"))
        return identity + (self.settings.chance_alpha,)

    def _new_branch(self, node, board, position, edge, seed, observer):
        return super()._new_branch(
            node,
            board,
            position,
            edge,
            seed,
            observer,
            wrap=self._wrap_branch if self.settings.chance_alpha else None,
        )

    @staticmethod
    def _wrap_branch(move, level, prepared, first):
        if level is not None and len(prepared["decks"][level]) > 1:
            return _Chance(move, level, prepared, first)
        return first

    def _sample_outcome(self, branch, node, board, action, seed, observer):
        # A batch collision retries the logical simulation after backup. Preserve
        # its draw if the same concrete branch is selected again; an abandoned
        # path must not publish its tentative expansion.
        sampled = self._chance_choices.get(branch)
        if sampled is not None:
            return sampled[0]
        outcomes = branch.outcomes
        if branch.remaining and len(outcomes) < int((branch.visits + 1) ** self.settings.chance_alpha):
            # Uniform without replacement on expansion, uniform reuse otherwise.
            index = self._chance_rng.randrange(len(branch.remaining))
            card = branch.remaining[index]
            prepared = _with_draw_card(board, branch.level, card)
            after, revealed = self._transition(prepared, branch.move, branch.level, observer)
            entry = self._child(node, action, after, revealed)
        else:
            index = None
            entry = outcomes[0] if len(outcomes) == 1 else self._chance_rng.choice(outcomes)
        self._chance_choices[branch] = entry, index
        return entry

    def _run_simulation(self, world, seed, observer, cancelled, choices, opening, pending, predict_batch):
        if not self.settings.chance_alpha:
            return super()._run_simulation(world, seed, observer, cancelled, choices, opening, pending, predict_batch)
        # One transaction per logical simulation, including retries.
        self._chance_choices = {}
        try:
            return super()._run_simulation(world, seed, observer, cancelled, choices, opening, pending, predict_batch)
        finally:
            self._chance_choices.clear()

    def _simulate(self, world, seed, observer, cancelled, choices, opening, pending):
        if not self.settings.chance_alpha:
            return super()._simulate(world, seed, observer, cancelled, choices, opening, pending)
        chances = []

        def resolve(branch, node, board, position, edge, seed, observer):
            if not isinstance(branch, _Chance):
                return branch
            chances.append(branch)
            action = position.actions[position.indices[edge]]
            return self._sample_outcome(branch, node, board, action, seed, observer)

        if not super()._simulate(world, seed, observer, cancelled, choices, opening, pending, resolve=resolve):
            return False
        # Count scheduled leaves as visits, but not retries after a batch collision.
        for branch in chances:
            entry, index = self._chance_choices[branch]
            if index is not None:
                branch.remaining.pop(index)
                branch.outcomes.append(entry)
            branch.visits += 1
        return True


class TrainingMCTSSearch(OfflineMCTSSearch):
    """Reuse the same tree and PUCT while extending offline search policies.

    selfplay=False retains the evaluation arena's full budget, independent root
    noise stream, and optional sampled action temperature.
    """

    def __init__(self, model, *, settings=None, seed=0, selfplay=True, noble_order=None, zero_sum_values=False, rng=None):
        if settings is None:
            settings = (
                TrainingSearchSettings()
                if selfplay
                else TrainingSearchSettings(prior_temperature=1, dirichlet_epsilon=0, chance_alpha=0)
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
