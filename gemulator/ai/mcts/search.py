"""PUCT over complete turns and reproducibly sampled hidden cards."""

import math
from collections import namedtuple

from gemulator.ai.mcts.action_ids import IDLE_TAKE, action_indices, indexed_moves, noble_slots
from gemulator.ai.mcts.board import position_key, prepare_draw
from gemulator.compat import dataclass, perf_counter, random, zip
from gemulator.engine import RuleError, score
from gemulator.rules import _take_move, advance, describe, public_view, reservations, sample_position

SIMULATIONS = {"standard": 400, "strong": 800, "extreme": 1600}
WORLD_SEEDS = (31416, 1, 14142, 42, 27183, 2, 16180, 7, 22361, 13, 17321, 17)


class SearchStopped(Exception):
    pass


def check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise SearchStopped()


@dataclass(frozen=True, slots=True)
class SearchSettings:
    __annotations__ = {
        "simulations": int,
        "worlds": int,
        "cpuct": float,
        "fpu": float,
        "fpu_root": float,
        "dirichlet_alpha": float,
        "prior_temperature": float,
        "forced_playouts": bool,
        "forced_playouts_k": float,
        "full_probability": float,
        "full_ratio": int,
        "temperature_start": float,
        "temperature_end": float,
        "temperature_half_life": int,
        "arena_temperature_turns": int,
        "max_turns": int,
        "trim_tree": bool,
        "leaf_batch_size": int,
    }
    _record_fields = tuple(__annotations__)
    simulations = SIMULATIONS["strong"]
    worlds = 3
    cpuct = 0.8
    fpu = 0.0593
    fpu_root = 0.0593
    dirichlet_alpha = 0.3
    prior_temperature = 1.1
    forced_playouts = True
    forced_playouts_k = 1.5
    full_probability = 0.25
    full_ratio = 5
    temperature_start = 1.25
    temperature_end = 0.8
    temperature_half_life = 6
    arena_temperature_turns = -1
    max_turns = 124  # A self-play training safeguard. Zero disables it.
    trim_tree = True
    leaf_batch_size = 8

    def __init__(
        self,
        simulations=simulations,
        worlds=worlds,
        cpuct=cpuct,
        fpu=fpu,
        fpu_root=fpu_root,
        dirichlet_alpha=dirichlet_alpha,
        prior_temperature=prior_temperature,
        forced_playouts=forced_playouts,
        forced_playouts_k=forced_playouts_k,
        full_probability=full_probability,
        full_ratio=full_ratio,
        temperature_start=temperature_start,
        temperature_end=temperature_end,
        temperature_half_life=temperature_half_life,
        arena_temperature_turns=arena_temperature_turns,
        max_turns=max_turns,
        trim_tree=trim_tree,
        leaf_batch_size=leaf_batch_size,
    ):
        values = locals()
        for name in self._record_fields:
            object.__setattr__(self, name, values[name])
        self.__post_init__()

    def __post_init__(self):
        integers = (
            self.simulations,
            self.worlds,
            self.full_ratio,
            self.temperature_half_life,
            self.arena_temperature_turns,
            self.max_turns,
            self.leaf_batch_size,
        )
        if (
            any(type(n) is not int for n in integers)
            or min(self.simulations, self.full_ratio, self.leaf_batch_size) < 1
            or not 0 <= self.worlds <= len(WORLD_SEEDS)
            or self.temperature_half_life == 0
            or self.arena_temperature_turns < -1
            or self.max_turns < 0
            or self.max_turns % 2
        ):
            raise ValueError("Invalid search budget, leaf batch size, world count, temperature half-life, or even turn limit.")
        values = (
            self.cpuct,
            self.fpu,
            self.fpu_root,
            self.dirichlet_alpha,
            self.prior_temperature,
            self.forced_playouts_k,
            self.full_probability,
            self.temperature_start,
            self.temperature_end,
        )
        if (
            any(not math.isfinite(x) for x in values)
            or self.cpuct <= 0
            or self.prior_temperature <= 0
            or self.forced_playouts_k < 0
            or not 0 <= self.full_probability <= 1
            or min(self.temperature_start, self.temperature_end) < 0
        ):
            raise ValueError("Invalid search exploration or temperature setting.")

    def selfplay_temperature(self, ply):
        half = self.temperature_half_life
        if half < 0:
            return self.temperature_start if ply <= -half else self.temperature_end
        return self.temperature_end + (self.temperature_start - self.temperature_end) * 0.5 ** (ply / half)

    def arena_temperature(self, ply):
        if self.arena_temperature_turns >= 0:
            return 0.5 if ply <= self.arena_temperature_turns else 0.0
        return 0.5 * 0.5 ** (ply / abs(self.temperature_half_life))


@dataclass
class Decision:
    __annotations__ = {"action": dict, "explanation": str, "stats": dict}
    _record_fields = ("action", "explanation", "stats")

    def __init__(self, action, explanation, stats):
        self.action = action
        self.explanation = explanation
        self.stats = stats


SearchResult = namedtuple("SearchResult", ("decision", "policy_target", "q", "full_search", "action_specs"))


def terminal_winners(game, limit=0):
    if game["phase"] == "finished":
        return tuple(game["winners"])
    if limit and game["phase"] == "action" and game["turn"] > limit:
        turns = sum(player["turns"] for player in game["players"])
        if turns >= limit and turns % 2 == 0:
            ranks = [(score(player), -len(player["cards"])) for player in game["players"]]
            return tuple(seat for seat, rank in enumerate(ranks) if rank == max(ranks))
    return ()


def outcome(winners, actor):
    if len(winners) == 2:
        return 0.01, 0.01
    return (1.0, -1.0) if actor in winners else (-1.0, 1.0)


def _distribution(weights, temperature=1.0):
    top = max(weights)
    if not top:
        return (1 / len(weights),) * len(weights)
    scaled = [weight / top if temperature == 1 else (weight / top) ** (1 / temperature) for weight in weights]
    total = sum(scaled)
    return tuple(weight / total for weight in scaled)


class _Node:
    __slots__ = (
        "board",
        "actor",
        "takes",
        "other_moves",
        "actions",
        "priors",
        "q",
        "visits",
        "edge_q",
        "children",
        "n",
        "virtual",
        "in_flight",
    )

    def __init__(self, board, moves, actions, priors, values):
        if len(priors) != len(actions):
            raise ValueError("Expected one prior per legal move.")
        self.board = board
        self.actor = board["current_player"]
        self.takes, self.other_moves = moves
        self.actions, self.priors, self.q = actions, priors, values
        self.visits = [0] * len(actions)
        self.edge_q = [0.0] * len(actions)
        self.children = {}
        self.n = 0
        self.virtual = None
        self.in_flight = 0

    def move(self, index):
        if index < len(self.takes):
            taken, returned, _ = self.takes[index]
            return _take_move(self.actor, taken, returned)
        return self.other_moves[index - len(self.takes)]

    @property
    def moves(self):
        return tuple(_take_move(self.actor, taken, returned) for taken, returned, _ in self.takes) + self.other_moves

    def reserve(self, index):
        if self.virtual is None:
            self.virtual = {}
        self.virtual[index] = self.virtual.get(index, 0) + 1
        self.in_flight += 1

    def release(self, index):
        virtual = self.virtual
        if virtual is None:
            raise RuntimeError("Cannot release a search edge without a pending visit.")
        self.in_flight -= 1
        if self.in_flight == 0:
            self.virtual = None
        elif virtual[index] == 1:
            del virtual[index]
        else:
            virtual[index] -= 1

    def pick(self, settings, force, root, iteration, choices=None):
        fpu = self.q[0] - (settings.fpu_root if root else settings.fpu)
        visits = self.n + self.in_flight
        explore = settings.cpuct * math.sqrt(visits)
        explore_fpu = settings.cpuct * math.sqrt(visits + 1e-8)
        forced = settings.forced_playouts_k * iteration
        best, highest = 0, -math.inf
        counts, values, virtual = self.visits, self.edge_q, self.virtual
        entries = enumerate(self.priors) if choices is None else choices
        best_unvisited = -math.inf
        for i, prior in entries:
            count = counts[i]
            if virtual is not None and i in virtual:
                pending = virtual[i]
                estimate = (values[i] if count else fpu) - pending / (count + pending)
                count += pending
            elif count:
                estimate = values[i]
            elif not force:
                # Unvisited edges share the same FPU and positive exploration
                # scale. A lower or equal prior cannot beat an earlier one.
                if prior <= best_unvisited:
                    continue
                best_unvisited = prior
            if force and count < int(math.sqrt(prior * forced)):
                urgency = 1e6 + prior
            elif count:
                urgency = estimate + explore * prior / (count + 1)
            else:
                urgency = fpu + explore_fpu * prior
            if urgency > highest:
                best, highest = i, urgency
        return best

    def backup(self, index, values):
        count = self.visits[index]
        self.edge_q[index] += (values[0] - self.edge_q[index]) / (count + 1)
        self.visits[index] = count + 1
        first, second = self.q
        total = self.n + 2
        self.q = first + (values[0] - first) / total, second + (values[1] - second) / total
        self.n += 1

    def counts(self, settings, prune):
        counts = self.visits.copy()
        if not prune or not self.n:
            return counts
        best = max(range(len(counts)), key=lambda i: counts[i])
        exploration = settings.cpuct * math.sqrt(self.n)
        target = self.edge_q[best] + exploration * self.priors[best] / (counts[best] + 1)
        for i, count in enumerate(counts):
            gap = target - self.edge_q[i]
            if count and i != best and gap > 0:
                force_count = int(math.sqrt(settings.forced_playouts_k * self.priors[i] * self.n))
                minimum = math.ceil(exploration * self.priors[i] / gap - 1)
                counts[i] = min(count, max(count - force_count, minimum, 0))
        return [count if count > 1 else 0 for count in counts]


class MCTSSearch:
    """Search a reusable tree with an injected model's priors and two seat values.

    A model provides predict_position(board, actions, slots). It can also
    provide predict_batch(positions), with results returned in request order.
    """

    def __init__(self, model, *, settings=None, seed=0, selfplay=False, noble_order=None, zero_sum_values=False, rng=None):
        self.model = model
        self.settings = SearchSettings() if settings is None else settings
        self.rng = random.Random(seed) if rng is None else rng
        self.selfplay = selfplay
        self.noble_order = noble_order
        self.zero_sum_values = zero_sum_values
        self.nodes = {}
        self.last_cleaning = 0
        self.game = None
        self.roots = []

    def _node(self, board):
        key = position_key(board)
        node = self.nodes.get(key)
        if node is not None:
            return node, False
        winners = terminal_winners(board, self.settings.max_turns)
        if winners:
            return self._terminal_node(key, board, winners), True
        moves, actions, slots = self._move_specs(board)
        priors, values = self.model.predict_position(board, actions, slots)
        return self._store_node(key, board, moves, actions, priors, values), True

    def _move_specs(self, board):
        slots = noble_slots(board, self.noble_order)
        takes, moves, actions = indexed_moves(board, slots)
        return (takes, moves), actions, slots

    def _terminal_node(self, key, board, winners):
        return self._store_node(key, board, ((), ()), (), (), outcome(winners, board["current_player"]))

    def _store_node(self, key, board, moves, actions, priors, values):
        if self.zero_sum_values:
            value = (values[0] - values[1]) / 2
            values = (value, -value)
        node = _Node(board, moves, actions, priors, values)
        self.nodes[key] = node
        return node

    def _noise(self, root):
        alpha = self.settings.dirichlet_alpha
        if not alpha:
            return
        if alpha < 0:
            alpha = 10 / len(root.actions)
        noise = tuple(self.rng.gammavariate(alpha, 1) for _ in root.actions)
        priors = _distribution(root.priors, self.settings.prior_temperature)
        root.priors = tuple(0.75 * prior + 0.25 * weight for prior, weight in zip(priors, _distribution(noise), strict=True))

    def _simulate(self, root, universe, forced, iteration, cancelled, root_choices, opening, pending):
        path, node, expanded = [], root, False
        while node.actions and not expanded:
            check_cancelled(cancelled)
            index = (
                opening
                if not path and opening is not None
                else node.pick(self.settings, forced and not path, not path, iteration, root_choices if not path else None)
            )
            path.append((node, index))
            seed = 0
            if index >= len(node.takes):
                move = node.other_moves[index - len(node.takes)]
                kind = move["action"]
                if kind == "reserve" or (
                    kind == "buy" and move["card_id"] not in node.board["players"][node.actor]["reserved"]
                ):
                    seed = universe
            key = (index, seed)
            child = node.children.get(key)
            if child is None:
                move = node.move(index)
                board = advance(prepare_draw(node.board, move, seed), move)
                if pending is None:
                    child, expanded = self._node(board)
                else:
                    position = position_key(board)
                    child = self.nodes.get(position)
                    if child is None:
                        if position in pending:
                            # Flush before revisiting an unevaluated position through either path.
                            return False
                        winners = terminal_winners(board, self.settings.max_turns)
                        if not winners:
                            pending[position] = (board, path, key)
                            for parent, edge in path:
                                parent.reserve(edge)
                            return True
                        child, expanded = self._terminal_node(position, board, winners), True
                node.children[key] = child
            node = child
        self._backup(path, node)
        return True

    @staticmethod
    def _backup(path, node):
        actor, values = node.actor, node.q
        for parent, index in reversed(path):
            if parent.actor != actor:
                values = values[1], values[0]
            parent.backup(index, values)
            actor = parent.actor

    @staticmethod
    def _release_pending(pending):
        for _, path, _ in pending.values():
            for node, index in path:
                node.release(index)
        pending.clear()

    def _flush(self, pending, predict_batch, cancelled):
        specs, positions = [], []
        for board, _, _ in pending.values():
            check_cancelled(cancelled)
            moves, actions, slots = self._move_specs(board)
            specs.append((moves, actions))
            positions.append((board, actions, slots))
        results = predict_batch(positions)
        check_cancelled(cancelled)
        if len(results) != len(pending):
            raise ValueError("Expected one prediction per pending MCTS leaf.")
        for i, (position, (board, path, key)) in enumerate(pending.items()):
            moves, actions = specs[i]
            priors, values = results[i]
            node = self._store_node(position, board, moves, actions, priors, values)
            path[-1][0].children[key] = node
            self._backup(path, node)
        self._release_pending(pending)

    def root_value(self):
        """Mean value from the acting seat, including each distinct root expansion."""
        roots = {id(root): root for _, root in self.roots}.values()
        return sum((root.n + 1) * root.q[0] for root in roots) / sum(root.n + 1 for root in roots)

    def root_action_values(self):
        """Return action ID to (visits, Q) for root moves with completed visits."""
        totals = {}
        for root in {id(root): root for _, root in self.roots}.values():
            for action, count, value in zip(root.actions, root.visits, root.edge_q, strict=True):
                if count:
                    visits, total = totals.get(action, (0, 0.0))
                    totals[action] = visits + count, total + count * value
        return {action: (visits, total / visits) for action, (visits, total) in totals.items()}

    def search(
        self, view, *, temperature=None, cancelled=None, greedy=False, details=True, root_choices=None, root_visit_floor=None
    ):
        """Search with optional root restrictions or a visit floor for one legal plan."""
        if view["phase"] == "finished" or view["viewer"] != view["current_player"]:
            raise RuleError("需要从行动方视角分析尚未结束的对局。")
        check_cancelled(cancelled)
        start = perf_counter()
        actor, turn = view["current_player"], view["turn"]
        if temperature is None:
            temperature = self.settings.selfplay_temperature(turn) if self.selfplay else 0
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Action temperature must be finite and nonnegative.")
        full = not self.selfplay or self.rng.random() < self.settings.full_probability
        # Only actual completed turns trigger a fresh, restricted root. Leave
        # hypothetical continuations and proven winning choices untouched.
        avoid_idle = (
            root_choices is None
            and view.get("idle_takes", 0) >= 2
            and view["phase"] == "action"
            and not view.get("eligible_nobles")
        )
        view = public_view(view, keep_actor=True)
        if view["id"] != self.game or (full and self.selfplay) or avoid_idle:
            self.nodes.clear()
            self.last_cleaning = 0
            self.game = view["id"]
        budget = self.settings.simulations if full else max(1, self.settings.simulations // self.settings.full_ratio)
        forced = full and self.settings.forced_playouts
        opening_plan, minimum = (None, 0) if root_visit_floor is None else root_visit_floor
        if not 0 <= minimum <= budget:
            raise ValueError("Root visit floor exceeds the simulation budget.")
        seeds = WORLD_SEEDS[: min(self.settings.worlds, max(1, budget - minimum))] or (-1,)
        worlds = []
        # Spread forced visits across draw seeds even when several share a root.
        visits_by_world = [minimum // len(seeds) + int(slot < minimum % len(seeds)) for slot in range(len(seeds))]
        hidden_actor = any(cid is None for _, cid in reservations(view["players"][actor]))
        hidden = hidden_actor or any(cid is None for _, cid in reservations(view["players"][1 - actor]))
        common = None if hidden else sample_position(view, random.Random(seeds[0]))
        initial_nodes = len(self.nodes)
        predict_batch = getattr(self.model, "predict_batch", None)
        batch_size = self.settings.leaf_batch_size
        pending = {} if predict_batch is not None and batch_size > 1 else None
        try:
            for step in range(budget):
                check_cancelled(cancelled)
                slot = step % len(seeds)
                seed = seeds[slot]
                if slot == len(worlds):
                    position = sample_position(view, random.Random(seed)) if hidden else common
                    root, expanded = self._node(position)
                    if full and self.selfplay and expanded and root.actions:
                        self._noise(root)
                    choices, opening = None, None
                    allowed = root_choices
                    if avoid_idle and len(root.actions) > 1:
                        # A spectator's sampled private hand can change the legal indices per world.
                        allowed = tuple(i for i, action in enumerate(root.actions) if action != IDLE_TAKE)
                    if allowed is not None:
                        weights = _distribution(tuple(root.priors[i] for i in allowed))
                        choices = tuple((index, weights[i]) for i, index in enumerate(allowed))
                    if visits_by_world[slot]:
                        (action,) = action_indices(position, (opening_plan,), noble_slots(position, self.noble_order))
                        if action in root.actions:
                            index = root.actions.index(action)
                            if allowed is None or index in allowed:
                                opening = index
                    worlds.append((root, choices, opening))
                    if expanded:
                        continue
                else:
                    root, choices, opening = worlds[slot]
                if not visits_by_world[slot]:
                    opening = None
                while not self._simulate(
                    root, seed, forced, root.n + 1 if hidden else step, cancelled, choices, opening, pending
                ):
                    self._flush(pending, predict_batch, cancelled)
                if pending and len(pending) == batch_size:
                    self._flush(pending, predict_batch, cancelled)
                if opening is not None:
                    visits_by_world[slot] -= 1
            if pending:
                self._flush(pending, predict_batch, cancelled)
        finally:
            if pending:
                self._release_pending(pending)

        world_roots = [root for root, _, _ in worlds]
        self.roots = list(zip(seeds, world_roots, strict=True))
        first = world_roots[0]
        if not first.actions:
            raise RuleError("没有合法行动。")
        # The actor's hidden hand can differ only in a spectator analysis.
        # Its public recommendations are assembled from the sampled roots separately.
        distinct = [first] if hidden_actor else list({id(root): root for root in world_roots}.values())
        prune = forced and not avoid_idle
        counts = tuple(map(sum, zip(*(root.counts(self.settings, prune) for root in distinct), strict=True)))
        choices = worlds[0][1]
        candidates = range(len(counts)) if choices is None else tuple(i for i, _ in choices)
        counts = tuple(counts[i] for i in candidates) if choices is not None else counts
        policy = _distribution(counts)
        if choices is not None:
            probabilities = {index: policy[i] for i, index in enumerate(candidates)}
            policy = tuple(probabilities.get(i, 0.0) for i in range(len(first.actions)))
        q = tuple(sum(values) / len(world_roots) for values in zip(*(root.q for root in world_roots), strict=True))
        if avoid_idle or temperature <= 0.02:
            top = max(counts)
            indices = [i for i, visits in enumerate(counts) if visits == top]
            chosen = indices[0] if greedy else indices[int(self.rng.random() * len(indices))]
        else:
            choices = _distribution(counts, temperature)
            chosen = (
                max(range(len(choices)), key=lambda i: choices[i])
                if greedy
                else self.rng.choices(range(len(choices)), choices)[0]
            )
        chosen = candidates[chosen]
        plan = first.move(chosen)
        nodes = len(self.nodes) - initial_nodes
        if self.settings.trim_tree and turn > self.last_cleaning + 20:
            self.nodes = {key: node for key, node in self.nodes.items() if node.board["turn"] >= turn - 5}
            self.last_cleaning = turn
        visits = sum(root.visits[chosen] for root in distinct)
        value = sum(root.edge_q[chosen] * root.visits[chosen] for root in distinct) / visits if visits else q[0]
        stats = {
            "method": "mcts",
            "backend": getattr(self.model, "backend", "custom"),
            "value": value,
            "nodes": nodes,
            "root_candidates": len(candidates) if avoid_idle else len(first.actions),
            "simulations": budget,
            "samples": len(seeds),
            "elapsed_ms": round((perf_counter() - start) * 1000),
        }
        if minimum and not any(visits_by_world):
            stats["played_visit_floor"] = minimum
        return SearchResult(
            Decision(plan, describe(plan, first.board) if details else "", stats),
            policy,
            q,
            full,
            first.actions,
        )
