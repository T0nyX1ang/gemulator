"""Training seeds, search settings, and offline MCTS for self-play and evaluation."""

import math
from collections import namedtuple
from enum import IntEnum

from gemulator.ai.mcts.board import _with_draw_card
from gemulator.ai.mcts.search import MCTSSearch, SearchSettings
from gemulator.ai.mcts.search import _distribution as _normalize
from gemulator.compat import asdict, dataclass, make_rng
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
    """Offline evaluation controls, disabled exploration by default."""

    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.0
    prior_temperature: float = 1.0
    chance_alpha: float = 0.0
    max_turns: int = 124

    def __post_init__(self):
        SearchSettings.__post_init__(self)
        priors = (self.dirichlet_alpha, self.dirichlet_epsilon, self.prior_temperature)
        if any(not math.isfinite(x) for x in priors) or self.prior_temperature <= 0 or not 0 <= self.dirichlet_epsilon <= 1:
            raise ValueError("Invalid training prior setting.")
        if not math.isfinite(self.chance_alpha) or not 0 <= self.chance_alpha <= 1:
            raise ValueError("Invalid chance widening exponent.")
        if type(self.max_turns) is not int or self.max_turns < 0 or self.max_turns % 2:
            raise ValueError("Invalid even turn limit.")

    def with_overrides(self, **overrides):
        return type(self)(**(asdict(self) | overrides))

    def as_play(self, **overrides):
        """Project shared values into an ordinary play configuration."""
        values = {name: getattr(self, name) for name in SearchSettings.__annotations__}
        values.update(overrides)
        return SearchSettings(**values)


@dataclass(frozen=True, slots=True)
class SelfPlaySearchSettings(TrainingSearchSettings):
    """Self-play exploration, budget sampling and action sampling controls."""

    dirichlet_epsilon: float = 0.25
    prior_temperature: float = 1.1
    chance_alpha: float = 0.35
    forced_playouts: bool = True
    forced_playouts_k: float = 1.5
    full_probability: float = 0.25
    full_ratio: int = 5
    temperature_start: float = 1.25
    temperature_end: float = 0.8
    temperature_half_life: int = 6

    def __post_init__(self):
        TrainingSearchSettings.__post_init__(self)
        if type(self.forced_playouts) is not bool:
            raise TypeError("forced_playouts must be a bool.")
        integers = (self.full_ratio, self.temperature_half_life)
        if any(type(n) is not int for n in integers) or self.full_ratio < 1 or self.temperature_half_life == 0:
            raise ValueError("Invalid self-play search ratio or temperature schedule.")
        values = (self.forced_playouts_k, self.full_probability, self.temperature_start, self.temperature_end)
        if (
            any(not math.isfinite(x) for x in values)
            or self.forced_playouts_k < 0
            or not 0 <= self.full_probability <= 1
            or min(self.temperature_start, self.temperature_end) < 0
        ):
            raise ValueError("Invalid forced exploration, full-search probability, or action temperature.")

    def selfplay_temperature(self, ply):
        half = self.temperature_half_life
        if half < 0:
            return self.temperature_start if ply <= -half else self.temperature_end
        return self.temperature_end + (self.temperature_start - self.temperature_end) * 0.5 ** (ply / half)


def _upgrade_training_priors(saved):
    """Interpret old evolution/arena manifests with their original training semantics."""
    if "dirichlet_epsilon" not in saved:
        if not saved.get("dirichlet_alpha", 0.3):
            # Previously alpha=0 also disabled temperature.
            saved["prior_temperature"] = 1.0
            saved["dirichlet_epsilon"] = 0.0
        else:
            saved["dirichlet_epsilon"] = 0.25


def terminal_winners(game, limit=0):
    if game["phase"] == "finished":
        return tuple(game["winners"])
    if limit and game["phase"] == "action" and game["turn"] > limit:
        turns = sum(player["turns"] for player in game["players"])
        if turns >= limit and turns % 2 == 0:
            ranks = [(score(player), -len(player["cards"])) for player in game["players"]]
            return tuple(seat for seat, rank in enumerate(ranks) if rank == max(ranks))
    return ()


def _distribution(weights, temperature=1.0):
    if temperature == 1:
        return _normalize(weights)
    top = max(weights)
    if not top:
        return (1 / len(weights),) * len(weights)
    scaled = [(weight / top) ** (1 / temperature) for weight in weights]
    total = sum(scaled)
    return tuple(weight / total for weight in scaled)


def _root_noise_rng(actions, view, visible_key, opening_seed):
    from hashlib import sha256

    if opening_seed is None:
        # Offline evaluation without opening seeds shares the visible-board stream across revisions.
        key = visible_key + repr(tuple(actions)).encode()
    else:
        # Preserve the experimental paired-opening seed protocol.
        key = repr(
            (
                opening_seed,
                view["current_player"],
                view["turn"],
                view["revision"],
                view["phase"],
                tuple(actions),
                0,
            )
        ).encode()
    return make_rng(int.from_bytes(sha256(key).digest(), "big"))


def _root_priors(priors, settings, rng=None):
    """Apply temperature and Dirichlet mixing using an explicit noise stream."""
    if len(priors) <= 1 and rng is None:
        return priors
    alpha, epsilon = settings.dirichlet_alpha, settings.dirichlet_epsilon
    noisy = bool(alpha and epsilon)
    if noisy:
        if alpha < 0:  # Adaptive concentration.
            alpha = 10 / len(priors)
        if rng is None:
            raise ValueError("A noise RNG is required when Dirichlet mixing is enabled.")

        noise = tuple(rng.gammavariate(alpha, 1.0) for _ in priors)

    if settings.prior_temperature != 1:
        priors = _distribution(priors, settings.prior_temperature)
    if not noisy:
        return priors
    return tuple((1 - epsilon) * prior + epsilon * weight for prior, weight in zip(priors, _distribution(noise), strict=True))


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


class TrainingMCTSSearch(MCTSSearch):
    """Evaluate with deterministic selection, optional root priors, draw widening and a turn cap."""

    def __init__(self, model, *, settings=None, noble_order=None, zero_sum_values=False):
        if settings is None:
            settings = TrainingSearchSettings(max_turns=0)
        super().__init__(model, settings=settings, noble_order=noble_order, zero_sum_values=zero_sum_values)

    @staticmethod
    def validate_settings(settings):
        if type(settings) is not TrainingSearchSettings:
            raise TypeError("Offline evaluation requires TrainingSearchSettings.")

    def _terminal_winners(self, board):
        return terminal_winners(board, self.settings.max_turns)

    def search(self, view, *, opening_seed=None, apply_root_prior=True, **options):
        if opening_seed is not None and (type(opening_seed) is not int or opening_seed < 0):
            raise ValueError("Expected a nonnegative opening seed or None.")
        self._opening_seed = opening_seed
        self._apply_root_prior = apply_root_prior
        return super().search(view, **options)

    def _prior_context(self, root_choices, opening_seed, apply_root_prior):
        return apply_root_prior and root_choices is None, opening_seed

    def _root_identity(self, board, observer, root_choices, excluded, view):
        identity = super()._root_identity(board, observer, root_choices, excluded, view)
        settings = self.settings
        if settings.chance_alpha:
            # Isolate chance draws from play temperature, noise and the real deck.
            self._chance_rng = make_rng(int.from_bytes(identity[0], "big"))
        identity += (settings.chance_alpha, settings.max_turns)
        transform, self._prior_seed = self._prior_context(root_choices, self._opening_seed, self._apply_root_prior)
        self._noisy = bool(settings.dirichlet_alpha and settings.dirichlet_epsilon)
        self._transform = transform and (settings.prior_temperature != 1 or self._noisy)
        self._visible_key = identity[0]
        if self._transform:
            seed = self._prior_seed if self._noisy else None
            revision = view["revision"] if seed is not None else None
            identity += (settings.prior_temperature, settings.dirichlet_alpha, settings.dirichlet_epsilon, seed, revision)
        return identity

    def _predict_root(self, position, view):
        priors, values = super()._predict_root(position, view)
        if self._transform:
            priors = self._transform_root(priors, position, view, self._visible_key, self._prior_seed, self._noisy)
        return priors, values

    def _transform_root(self, priors, position, view, visible_key, opening_seed, noisy):
        rng = _root_noise_rng(position.actions, view, visible_key, opening_seed) if noisy and len(priors) > 1 else None
        return _root_priors(priors, self.settings, rng)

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
            action = position.edge_keys[position.indices[edge]]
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


SelfPlaySearchResult = namedtuple("SelfPlaySearchResult", ("decision", "policy_target", "q", "full_search", "action_specs"))


class SelfPlayMCTSSearch(TrainingMCTSSearch):
    """Sample budgets and moves, explore the root and emit training targets."""

    def __init__(self, model, *, settings=None, seed=0, noble_order=None, zero_sum_values=False, rng=None):
        if settings is None:
            settings = SelfPlaySearchSettings()
        super().__init__(model, settings=settings, noble_order=noble_order, zero_sum_values=zero_sum_values)
        self.rng = make_rng(seed) if rng is None else rng

    @staticmethod
    def validate_settings(settings):
        if type(settings) is not SelfPlaySearchSettings:
            raise TypeError("Self-play search requires SelfPlaySearchSettings.")

    def _search_budget(self, view):
        self._action_temperature = self.settings.selfplay_temperature(view["turn"])
        self._full_search = self.rng.random() < self.settings.full_probability
        self._forced = self._full_search and self.settings.forced_playouts
        return (
            self.settings.simulations if self._full_search else max(1, self.settings.simulations // self.settings.full_ratio)
        )

    def _prior_context(self, root_choices, opening_seed, apply_root_prior):
        return apply_root_prior and self._full_search, None

    def _reset_root(self):
        return self._full_search

    def _transform_root(self, priors, position, view, visible_key, opening_seed, noisy):
        return _training_root_priors(priors, self.settings, self.rng)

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
        return SelfPlaySearchResult(decision, policy, self._root.q, self._full_search, position.actions)
