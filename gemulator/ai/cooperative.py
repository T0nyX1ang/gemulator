"""Suspend browser search at real node boundaries without restarting a subtree.

The generators preserve the recursive search's windows, iterators and cache
bounds. The native hot loop stays synchronous; differential tests verify the
resumed path against it. Returning to JavaScript allows WebAssembly to collect
temporary objects while all unfinished frames remain reachable generators.
"""
import math

from ..compat import INF
from .core import _combine_world_values, _search_key, public_position_key, sort_by


def minimax_steps(self, game, depth, alpha=-INF, beta=INF, path=()):
    if self.nodes >= self._next_slice:
        yield None
        self._next_slice = self.nodes + self._slice_steps
    if depth <= 1 or game["phase"] == "finished" or (game["final_round"] and game["current_player"] == 1):
        return self.minimax(game, depth, alpha, beta, path)
    self.check()
    if depth <= 0 or game["phase"] == "finished" or (game["final_round"] and game["current_player"] == 1):
        return self.frontier_value(game)
    key = None if self.full_width else (game["current_player"], public_position_key(game))
    if not self.full_width and key in path:
        cost = self.params.path_cycle_penalty * (1 + path.count(key))
        return self.evaluate(game) + (cost if game["current_player"] == self.root else -cost)
    maximizing = game["current_player"] == self.root
    value = -INF if maximizing else INF
    search_key = _search_key(game)
    table_key = (depth, search_key)
    entry = self.transpositions.get(table_key) if self.use_transpositions else None
    if entry is not None:
        self.transposition_hits += 1
        cached, bound, _ = entry
        if bound == "exact":
            self.transposition_cutoffs += 1
            return cached
        if bound == "lower":
            alpha = max(alpha, cached)
        else:
            beta = min(beta, cached)
        if alpha >= beta:
            self.transposition_cutoffs += 1
            return cached
    original_alpha, original_beta = alpha, beta
    preferred = entry[2] if entry is not None else self.principal.get(search_key)
    probes = ()
    if self.full_width and (beta < INF if maximizing else alpha > -INF):
        probes = tuple(move for move in (preferred,) + tuple(self.killers.get((depth, game['current_player']), ())) if move is not None)
    if self.full_width:
        children = self.ordered_children(game, lazy=self.lazy_leaf and depth == 1, probes=probes, defer=depth > 1)
    else:
        children = self.ordered_children(game)
    if not children:
        return self.evaluate(game)
    if preferred is not None and not probes and not (self.lazy_leaf and depth == 1):
        children = sort_by(children, key=lambda item: item[1] != preferred)
    best_move = None
    for record in children:
        _, move, child = record
        if child is self.deferred_marker:
            child = record[2] = self.transition(game, move, count_node=False)
            self.materialized_children += 1
        cost = self.transition_cost(game, child) * (1 if maximizing else -1)
        if depth <= 2:
            candidate = self.minimax(child, depth - 1, alpha + cost, beta + cost,
                                     path if self.full_width else path + (key,)) - cost
        else:
            candidate = (yield from minimax_steps(
                self, child, depth - 1, alpha + cost, beta + cost,
                path if self.full_width else path + (key,))) - cost
        if best_move is None or (candidate > value if maximizing else candidate < value):
            best_move = move
        value = max(value, candidate) if maximizing else min(value, candidate)
        if maximizing:
            alpha = max(alpha, value)
        else:
            beta = min(beta, value)
        if self.nodes >= self._next_slice:
            yield None
            self._next_slice = self.nodes + self._slice_steps
        if beta <= alpha:
            self.cutoffs += 1
            if self.full_width:
                killer_key = (depth, game["current_player"])
                self.killers[killer_key] = [move] + list([prior for prior in self.killers.get(killer_key, ()) if prior != move])[:self.params.killer_move_count]
                if move in probes:
                    self.probe_cutoffs += 1
            break
    if best_move is None:
        return self.evaluate(game)
    if len(self.principal) >= 4096:
        self.principal.clear()
    self.principal[search_key] = best_move
    if self.use_transpositions:
        # Bounds from a cut-off are never cached as exact evaluations.
        bound = "upper" if value <= original_alpha else "lower" if value >= original_beta else "exact"
        if table_key not in self.transpositions:
            if len(self.transpositions) >= self.transposition_capacity:
                if self.shallow_transposition_order:
                    removed = self.shallow_transposition_order.popleft()
                elif depth == 1:
                    return value
                else:
                    removed = self.transposition_order.popleft()
                del self.transpositions[removed]
            (self.shallow_transposition_order if depth == 1 else self.transposition_order).append(table_key)
        self.transpositions[table_key] = (value, bound, best_move)
    return value


def root_value_steps(self, worlds, children, depth, best=-INF, *, sample_values=None, scout=False):
    """Share the incumbent across roots without pruning review scores.

    For multiple worlds, transform the incumbent to the same bounded
    utility used by aggregation. Unsearched worlds optimistically contribute
    +1. A root that cannot beat the incumbent needs only an upper bound.
    A winning terminal incumbent requires every sample of a competing root
    to win. Other terminal-only windows retain their exact score scale.
    A small margin keeps floating-point ties on the exact path.
    """
    self.root_was_pruned = False
    values = [] if sample_values is None else sample_values
    signal = 0.0
    count = len(worlds)
    threshold, scale = self.params.terminal_threshold, self.params.world_value_scale
    clip_bound = scale * math.atanh(0.999999)
    bounded = (count > 1 and -threshold < best < threshold
               and -clip_bound + 1e-6 < best < clip_bound - 1e-6)
    if scout and depth >= 4 and count >= 6 and self.full_width and bounded:
        self.root_scouts += 1
        upper_signal = 0.0
        target = count * math.tanh((best - 1e-8) / scale)
        for index, (world, child) in enumerate(zip(worlds, children)):
            charge = self.transition_cost(world, child)
            alpha = best + charge
            beta = alpha + 1e-4
            if not alpha < beta:
                break
            value = (yield from minimax_steps(self, child, depth - 1, alpha=alpha, beta=beta)) - charge
            # These are bounds, not exact sample scores: keep them out of the
            # root-score cache and preserve every unfinished generator frame.
            if value < best - 1e-6:
                upper = value + 1e-7
                upper_signal += 1.0 if upper >= threshold else -1.0 if upper <= -threshold else math.tanh(upper / scale)
            else:
                upper_signal += 1.0
            if upper_signal + count - index - 1 < target - 1e-10:
                self.root_was_pruned = True
                self.root_cutoffs += 1
                self.root_scout_cutoffs += 1
                self.root_samples_skipped += count - index - 1
                return best
        self.root_scout_researches += 1
    terminal_incumbent = (count > 1 and best >= threshold
                          and scale * math.atanh(0.999999) < threshold)
    # Retain every tie at the ranking precision, including a tiny numeric
    # margin, so secondary preferences use exact values rather than bounds.
    target = count * math.tanh((best - 1e-8) / scale) if bounded else None
    for index, (world, child) in enumerate(zip(worlds, children)):
        alpha = threshold - 1e-8 if terminal_incumbent else best - 1e-8 if count == 1 else -INF
        if bounded:
            required = target - signal - (count - index - 1) - 1e-12
            if required >= 1:
                self.root_cutoffs += 1
                self.root_samples_skipped += count - index
                self.root_was_pruned = True
                return best
            if required > -1:
                alpha = scale * math.atanh(required)
        charge = self.transition_cost(world, child)
        path = () if self.full_width else ((world["current_player"], public_position_key(world)),)
        value = (yield from minimax_steps(self, child, depth - 1, alpha=alpha + charge, path=path)) - charge
        if alpha != -INF and value <= alpha:
            self.root_cutoffs += 1
            self.root_samples_skipped += count - index - 1
            self.root_was_pruned = True
            return best
        values.append(value)
        if bounded:
            signal += 1.0 if value >= threshold else -1.0 if value <= -threshold else math.tanh(value / scale)
    return _combine_world_values(values, self.params)


def root_score_steps(search, world, move, depth):
    child = search.transition(world, move)
    value = yield from minimax_steps(search, child, depth - 1)
    return value - search.transition_cost(world, child)
