"""Offline self-play, optimization, and evaluation tools."""

from math import isfinite

from gemulator.ai.mcts.search import SearchSettings
from gemulator.compat import dataclass

__all__ = ("TrainingSearchSettings",)


@dataclass(frozen=True, slots=True)
class TrainingSearchSettings(SearchSettings):
    """Extend common search parameters with self-play and evaluation controls."""

    prior_temperature: float = 1.1
    dirichlet_epsilon: float = 0.25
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
            any(not isfinite(x) for x in values)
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
