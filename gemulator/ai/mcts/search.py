"""PUCT over complete turns and reproducibly sampled hidden cards."""

import math
from collections import namedtuple

from gemulator.ai.canonical import canonical_board, canonical_view
from gemulator.ai.mcts.action_ids import (
    IDLE_TAKE,
    action_indices,
    indexed_moves,
    legal_plan_key,
    noble_slots,
    non_take_move,
    observable_edges,
    repeated_takes,
)
from gemulator.ai.mcts.board import draw_level, position_key, prepare_draw
from gemulator.compat import OrderedDict, Record, dataclass, make_rng, perf_counter, zip
from gemulator.engine import RuleError, _advance_generated_take
from gemulator.rules import _take_move, advance, describe, legal_moves, public_view, reservations, sample_position

SIMULATIONS = {"fast": 400, "standard": 800, "strong": 1600, "extreme": 3200}
WORLD_SEEDS = (31416, 1, 14142, 42, 27183, 2, 16180, 7, 22361, 13, 17321, 17)


class SearchStopped(Exception):
    pass


def check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise SearchStopped()


@dataclass(frozen=True, slots=True)
class SearchSettings(Record):
    """Parameters shared by live play, replay, and training search."""

    # MicroPython needs an ordered mapping to bind positional arguments.
    __annotations__ = OrderedDict(
        (
            ("simulations", int),
            ("worlds", int),
            ("cpuct", float),
            ("fpu", float),
            ("fpu_root", float),
            ("trim_tree", bool),
            ("leaf_batch_size", int),
        )
    )
    simulations = SIMULATIONS["standard"]
    worlds = 3
    cpuct = 0.8
    fpu = 0.0593
    fpu_root = 0.0593
    trim_tree = True
    leaf_batch_size = 8

    def __post_init__(self):
        # This slot used to take a numeric noise parameter in positional calls.
        if type(self.trim_tree) is not bool:
            raise TypeError("trim_tree must be a bool. Pass search settings by keyword after fpu_root.")
        integers = (self.simulations, self.worlds, self.leaf_batch_size)
        if (
            any(type(n) is not int for n in integers)
            or min(self.simulations, self.leaf_batch_size) < 1
            or not 0 <= self.worlds <= len(WORLD_SEEDS)
        ):
            raise ValueError("Invalid search budget, leaf batch size, or world count.")
        values = (
            self.cpuct,
            self.fpu,
            self.fpu_root,
        )
        if any(not math.isfinite(x) for x in values) or self.cpuct <= 0:
            raise ValueError("Invalid search exploration setting.")


@dataclass
class Decision(Record):
    __annotations__ = OrderedDict((("action", dict), ("explanation", str), ("stats", dict)))


SearchResult = namedtuple("SearchResult", ("decision", "q"))


def terminal_winners(game):
    return tuple(game["winners"]) if game["phase"] == "finished" else ()


def outcome(winners, actor):
    if len(winners) == 2:
        return 0.0, 0.0
    return (1.0, -1.0) if actor in winners else (-1.0, 1.0)


def _distribution(weights):
    top = max(weights)
    if not top:
        return (1 / len(weights),) * len(weights)
    scaled = [weight / top for weight in weights]
    total = sum(scaled)
    return tuple(weight / total for weight in scaled)


class _Position:
    """Legal plans and policy for one acting-seat observation."""

    __slots__ = ("board", "takes", "other_moves", "actions", "edge_keys", "slots", "choices", "indices", "by_prior")

    def __init__(self, board, moves, nobles, observer):
        self.board = board
        self.slots = nobles
        self.takes, self.other_moves, self.actions = moves
        self.edge_keys = observable_edges(board, self.actions, observer)
        self.choices = []
        self.indices = range(len(self.actions))
        self.by_prior = None

    def move(self, index):
        if index < len(self.takes):
            taken, returned, _ = self.takes[index]
            return _take_move(self.board["current_player"], taken, returned)
        if self.other_moves is None:
            return non_take_move(self.board, self.slots, self.actions[index])
        return self.other_moves[index - len(self.takes)]

    @property
    def moves(self):
        return tuple(self.move(index) for index in range(len(self.actions)))


class _Node:
    """Shared statistics for one path of events visible to the root observer."""

    __slots__ = (
        "actor",
        "_actions",
        "_edges",
        "visits",
        "edge_q",
        "children",
        "q",
        "n",
        "evaluations",
        "virtual",
        "in_flight",
        "_active",
    )

    def __init__(self, actor):
        self.actor = actor
        self._actions = ()
        self._edges = None
        self.visits = []
        self.edge_q = []
        self.children = {}
        self.q = (0.0, 0.0)
        self.n = self.evaluations = self.in_flight = 0
        self.virtual = None
        self._active = None

    @property
    def edges(self):
        # Most nodes see just one legal list. Only build the reverse mapping
        # for root lookups or when another private hand changes that list.
        if self._edges is None:
            self._edges = {action: i for i, action in enumerate(self._actions)}
        return self._edges

    def bind_policy(self, position, priors):
        actions = position.edge_keys
        if len(priors) != len(actions):
            raise ValueError("Expected one prior per legal move.")
        if not self.evaluations:
            self._actions = actions
            self.visits = [0] * len(actions)
            self.edge_q = [0.0] * len(actions)
        if actions == self._actions:
            position.choices = list(enumerate(priors))
            return

        edges = self.edges
        indices = {}
        for local, action in enumerate(actions):
            index = edges.get(action)
            if index is None:
                index = edges[action] = len(self.visits)
                self.visits.append(0)
                self.edge_q.append(0.0)
            position.choices.append((index, priors[local]))
            indices[index] = local
        position.indices = indices

    def reserve(self, index):
        if self._active is not None:
            self._active.add(index)
        if self.virtual is None:
            self.virtual = {}
        self.virtual[index] = self.virtual.get(index, 0) + 1
        self.in_flight += 1

    def scheduled_visits(self, index):
        """Completed visits plus leaves already queued for backup on this edge."""
        pending = self.virtual.get(index, 0) if self.virtual is not None else 0
        return self.visits[index] + pending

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

    def _candidates(self, position, fpu, scale):
        # Only unvisited edges without virtual loss share the same FPU.
        # A different private hand may have a remapped or partial edge list.
        choices = position.choices
        if len(choices) != len(self.visits) or not isinstance(position.indices, range):
            return choices
        if self._active is None:
            self._active = {i for i, count in enumerate(self.visits) if count}
            if self.virtual:
                self._active.update(self.virtual)
        active = self._active
        if len(active) * 3 >= len(choices):
            return choices
        if position.by_prior is None:
            position.by_prior = sorted(choices, key=lambda pair: pair[1], reverse=True)
        indices = list(active)
        first = None
        for i, prior in position.by_prior:
            if i in active:
                continue
            if first is None:
                first = fpu + scale * prior
            elif fpu + scale * prior < first:
                break
            indices.append(i)
        # Include floating-point ties and preserve the original scan order.
        indices.sort()
        return [choices[i] for i in indices]

    def pick(self, settings, root, choices, position=None, *, priority=None):
        fpu = self.q[0] - (settings.fpu_root if root else settings.fpu)
        visits = self.n + self.evaluations - 1 + self.in_flight
        explore = settings.cpuct * math.sqrt(visits)
        explore_fpu = settings.cpuct * math.sqrt(visits + 1e-8)
        if position is not None and self.n >= 3 and len(choices) >= 32:
            choices = self._candidates(position, fpu, explore_fpu)
        best, highest = 0, -math.inf
        counts, values, virtual = self.visits, self.edge_q, self.virtual
        best_unvisited = -math.inf
        if priority is None and virtual is None:
            for i, prior in choices:
                count = counts[i]
                if count:
                    urgency = values[i] + explore * prior / (count + 1)
                elif prior > best_unvisited:
                    best_unvisited = prior
                    urgency = fpu + explore_fpu * prior
                else:
                    continue
                if urgency > highest:
                    best, highest = i, urgency
            return best

        for i, prior in choices:
            count = counts[i]
            if virtual is not None and i in virtual:
                pending = virtual[i]
                estimate = (values[i] if count else fpu) - pending / (count + pending)
                count += pending
            elif count:
                estimate = values[i]
            elif priority is None:
                # Unvisited edges share the same FPU and positive exploration
                # scale. A lower or equal prior cannot beat an earlier one.
                if prior <= best_unvisited:
                    continue
                best_unvisited = prior
            override = priority(i, prior, count) if priority is not None else None
            if override is not None:
                urgency = override
            elif count:
                urgency = estimate + explore * prior / (count + 1)
            else:
                urgency = fpu + explore_fpu * prior
            if urgency > highest:
                best, highest = i, urgency
        return best

    def backup(self, index, values):
        count = self.visits[index]
        if not count and self._active is not None:
            self._active.add(index)
        self.edge_q[index] += (values[0] - self.edge_q[index]) / (count + 1)
        self.visits[index] = count + 1
        self.n += 1
        self.update_value(values)

    def update_value(self, values):
        first, second = self.q
        total = self.n + self.evaluations
        self.q = first + (values[0] - first) / total, second + (values[1] - second) / total

    def counts(self, choices):
        return [self.visits[index] for index, _ in choices]


class MCTSSearch:
    """Search a reusable tree with an injected model's priors and two seat values.

    A model provides predict_position(board, actions, slots). It can also
    provide predict_batch(positions), with results returned in request order.
    """

    @staticmethod
    def validate_settings(settings):
        if type(settings) is not SearchSettings:
            raise TypeError("Live play and replay require SearchSettings; project training settings with as_play().")

    def __init__(self, model, *, settings=None, noble_order=None, zero_sum_values=False):
        self.model = model
        self.settings = SearchSettings() if settings is None else settings
        self.validate_settings(self.settings)
        self.noble_order = noble_order
        self.zero_sum_values = zero_sum_values
        self.game = None
        self._trees = {}
        self._root_position = None
        self._observer = None
        self._legal_cache = {}

    @property
    def root(self):
        position = self._root_position
        if position is None:
            raise RuntimeError("Search has no completed root position.")
        return position

    def _observation(self, node, board):
        # Within one visible path only the mover's own hidden hand can alter
        # its legal actions and network input. This cache is for inference,
        # with shared tree statistics kept separately on the node.
        return node, tuple(board["players"][node.actor]["reserved"])

    def _position(self, board, *, root=False):
        board = canonical_board(board)
        slots = noble_slots(board, self.noble_order)
        if root or board["phase"] != "action":
            return _Position(board, indexed_moves(board, slots), slots, self._observer)
        # Share only legal plans, never observations, priors or tree statistics.
        key = legal_plan_key(board, slots)
        moves = self._legal_cache.get(key)
        if moves is None:
            moves = indexed_moves(board, slots, lazy=True)
            if len(self._legal_cache) >= 1536:
                self._legal_cache.clear()
            self._legal_cache[key] = moves
        return _Position(board, moves, slots, self._observer)

    def _learn(self, key, position, priors, values):
        node = key[0]
        if self.zero_sum_values:
            value = (values[0] - values[1]) / 2
            values = value, -value
        node.bind_policy(position, priors)
        self._positions[key] = position
        node.evaluations += 1
        node.update_value(values)
        return values

    def _transition(self, prepared, move, level, observer):
        drawn = prepared["decks"][level][-1] if level is not None and prepared["decks"][level] else None
        blind = move.get("level") is not None
        revealed = None if blind and prepared["current_player"] != observer else drawn
        # A purchase from a blind reservation reveals which card was bought.
        # The policy ID alone encodes the reservation slot and payment variant.
        if move["action"] == "buy":
            revealed = move["card_id"], revealed
        return advance(prepared, move), revealed

    def _child(self, node, action, board, revealed):
        # Hidden draws share public statistics, but must keep separate boards
        # and descendant caches even when they map to the same child node.
        board = canonical_board(board)
        key = action, revealed
        child = node.children.get(key)
        if child is None:
            child = node.children[key] = _Node(board["current_player"])
            self._tree_nodes.append(child)
        return [child, board, None, {}]

    def _new_branch(self, node, board, position, edge, seed, observer, *, wrap=None):
        local = position.indices[edge]
        action = position.edge_keys[local]
        if local < len(position.takes):
            taken, returned, _ = position.takes[local]
            return self._child(node, action, _advance_generated_take(board, taken, returned), None)
        move = position.move(local)
        level = draw_level(board, move)
        prepared = prepare_draw(board, level, seed)
        after, revealed = self._transition(prepared, move, level, observer)
        first = self._child(node, action, after, revealed)
        return wrap(move, level, prepared, first) if wrap is not None else first

    def _simulate(self, world, seed, observer, cancelled, choices, opening, pending, *, resolve=None):
        path = []
        node, board, position, children = world
        while position.actions:
            check_cancelled(cancelled)
            if path:
                edge = node.pick(self.settings, False, position.choices, position)
            elif opening is not None:
                edge = opening
            else:
                edge = self._pick_root(node, choices)
            path.append((node, edge))
            branch = children.get(edge)
            if branch is None:
                branch = children[edge] = self._new_branch(node, board, position, edge, seed, observer)
            entry = branch if resolve is None else resolve(branch, node, board, position, edge, seed, observer)
            node, board, position, children = entry
            if position is not None:
                continue
            winners = self._terminal_winners(board)
            if winners:
                self._backup(path, node.actor, outcome(winners, node.actor))
                break
            key = self._observation(node, board)
            position = self._positions.get(key)
            if position is None:
                if pending is not None and key in pending:
                    return False  # Complete the outstanding evaluation before revisiting it.
                position = self._position(board)
                if pending is not None:
                    pending[key] = position, path
                    for parent, edge in path:
                        parent.reserve(edge)
                else:
                    priors, values = self.model.predict_position(board, position.actions, position.slots)
                    self._backup(path, node.actor, self._learn(key, position, priors, values))
                break
            entry[2] = position
        else:
            raise RuleError("没有合法行动。")
        return True

    def _run_simulation(self, world, seed, observer, cancelled, choices, opening, pending, predict_batch):
        while not self._simulate(world, seed, observer, cancelled, choices, opening, pending):
            self._flush(pending, predict_batch, cancelled)

    @staticmethod
    def _backup(path, actor, values):
        for parent, index in reversed(path):
            if parent.actor != actor:
                values = values[1], values[0]
            parent.backup(index, values)
            actor = parent.actor

    @staticmethod
    def _release_pending(pending):
        for _, path in pending.values():
            for node, index in path:
                node.release(index)
        pending.clear()

    def _flush(self, pending, predict_batch, cancelled):
        positions = []
        for position, _ in pending.values():
            check_cancelled(cancelled)
            positions.append((position.board, position.actions, position.slots))
        results = predict_batch(positions)
        check_cancelled(cancelled)
        if len(results) != len(pending):
            raise ValueError("Expected one prediction per pending MCTS leaf.")
        for (key, (position, path)), (priors, values) in zip(pending.items(), results, strict=True):
            self._backup(path, key[0].actor, self._learn(key, position, priors, values))
        self._release_pending(pending)

    def root_value(self):
        """Mean value from the acting seat."""
        return self._root.q[0]

    def root_observations(self):
        """Yield each evaluated root observation, first sampled world first."""
        yield self.root
        for (node, _), position in self._positions.items():
            if node is self._root and position is not self.root:
                yield position

    def root_action_values(self):
        """Return visits and Q for visible policy IDs, excluding sampled private purchases."""
        node = self._root
        return {
            action: (node.visits[index], node.edge_q[index])
            for action, index in node.edges.items()
            if node.visits[index] and isinstance(action, int)
        }

    def reservation_returns(self):
        """Yield each return edge once per observed draw, in the reserving seat's perspective."""
        draws = {child: key for key, child in self._root.children.items() if child.actor == self._root.actor}
        for (node, _), position in self._positions.items():
            if not draws:
                break
            # Different sampled hands can share a node. Its return choices
            # depend only on the public holdings and any eligible nobles.
            branch = draws.pop(node, None)
            if branch is None or position.board["phase"] != "return_tokens":
                continue
            opening, _ = branch
            for move, (edge, _) in zip(position.moves, position.choices, strict=True):
                visits = node.visits[edge]
                yield opening, move, visits, node.edge_q[edge] if visits else None

    def _root_identity(self, board, observer, root_choices, excluded, view):
        return position_key(board, observer), root_choices, tuple(sorted(excluded))

    def _search_budget(self, view):
        return self.settings.simulations

    def _reset_root(self):
        return False

    def _predict_root(self, position, view):
        return self.model.predict_position(position.board, position.actions, position.slots)

    def _terminal_winners(self, board):
        return terminal_winners(board)

    def _pick_root(self, node, choices):
        return node.pick(self.settings, True, choices)

    def _root_counts(self, choices, excluded):
        return self._root.counts(choices)

    def _choose_root(self, position, choices, counts, excluded):
        # Same tie order as replay: visits, evaluated Q, then action ID.
        def rank(i):
            edge = choices[i][0]
            q = self._root.edge_q[edge] if self._root.visits[edge] else float("-inf")
            action = position.actions[position.indices[edge]]
            return counts[i], q, -action

        return max(range(len(counts)), key=rank)

    def _make_result(self, decision, position, choices, counts):
        return SearchResult(decision, self._root.q)

    def search(
        self,
        view,
        *,
        cancelled=None,
        details=True,
        root_choices=None,
        root_visit_floor=None,
    ):
        """Search with optional indices into legal_moves in the caller's original table order."""
        # A reusable tree can receive new settings between searches.
        self.validate_settings(self.settings)
        if view["phase"] == "finished" or view["viewer"] != view["current_player"]:
            raise RuleError("需要从行动方视角分析尚未结束的对局。")
        check_cancelled(cancelled)
        start = perf_counter()
        actor = view["current_player"]
        budget = self._search_budget(view)
        excluded = set()
        if root_choices is None and view["phase"] == "action" and not view.get("eligible_nobles"):
            excluded = repeated_takes(view)
            if view.get("idle_takes", 0) >= 2:
                excluded.add(IDLE_TAKE)
        visible = public_view(view, keep_actor=True)
        view = canonical_view(visible)
        observer = None if any(cid is None for _, cid in reservations(view["players"][actor])) else actor
        self._observer = observer
        opening_plan, minimum = (None, 0) if root_visit_floor is None else root_visit_floor
        if not 0 <= minimum <= budget:
            raise ValueError("Root visit floor exceeds the simulation budget.")
        seeds = WORLD_SEEDS[: min(self.settings.worlds, max(1, budget - minimum))] or (-1,)
        hidden = any(cid is None for player in view["players"] for _, cid in reservations(player))
        first = sample_position(view if root_choices is None else visible, make_rng(seeds[0]))
        board = canonical_board(first)
        if root_choices is not None:
            # Offset 15 can refer to a different card after sorting. Resolve all
            # offsets before caching, then restrict each world by stable action ID.
            moves = legal_moves(first)
            ids = action_indices(board, (moves[i] for i in root_choices), noble_slots(board, self.noble_order))
            if not ids or observable_edges(board, ids, observer) != ids:
                raise ValueError("Root choices must specify observable legal actions.")
            root_choices = tuple(sorted(set(ids)))
        identity = self._root_identity(board, observer, root_choices, excluded, view)
        # Only reuse within the same observable root. Advancing a tree to a
        # different root would require the real sequence of visible events.
        if view["id"] != self.game or self._reset_root() or excluded:
            self._trees.clear()
            self.game = view["id"]
        cached = self._trees.get(identity)
        if cached is None:
            if self.settings.trim_tree:
                self._trees.clear()
            root = _Node(actor)
            cached = self._trees[identity] = root, {}, [root]
        self._root, self._positions, self._tree_nodes = cached
        initial_nodes = len(self._tree_nodes) if self._positions else 0
        worlds = []
        floor_start = budget - minimum
        predict_batch = getattr(self.model, "predict_batch", None)
        batch_size = self.settings.leaf_batch_size
        # MicroPython dict order depends on node addresses. Back up leaves in
        # selection order so allocator changes cannot perturb floating sums.
        pending = OrderedDict() if predict_batch is not None and batch_size > 1 else None
        allowed_ids = set(root_choices or ())
        first_position = None
        try:
            for step in range(budget):
                check_cancelled(cancelled)
                slot = step % len(seeds)
                seed = seeds[slot]
                if slot == len(worlds):
                    sampled = canonical_board(sample_position(view, make_rng(seed))) if hidden and slot else board
                    key = self._observation(self._root, sampled)
                    position = self._positions.get(key)
                    expanded = position is None
                    if position is None:
                        position = self._position(sampled, root=True)
                        if not position.actions:
                            raise RuleError("没有合法行动。")
                        priors, values = self._predict_root(position, view)
                        self._learn(key, position, priors, values)
                    if slot == 0:
                        first_position = position
                    choices = position.choices
                    if root_choices is not None or excluded:
                        allowed = [
                            (edge, prior)
                            for action, (edge, prior) in zip(position.actions, choices, strict=True)
                            if action not in excluded and (root_choices is None or action in allowed_ids)
                        ]
                        if not allowed and excluded:
                            allowed = [
                                entry for action, entry in zip(position.actions, choices, strict=True) if action != IDLE_TAKE
                            ] or choices
                        weights = _distribution(tuple(prior for _, prior in allowed))
                        choices = tuple((edge, weight) for (edge, _), weight in zip(allowed, weights, strict=True))
                    target = None
                    if minimum:
                        (action,) = action_indices(sampled, (opening_plan,), position.slots)
                        edge = self._root.edges.get(action)
                        if any(index == edge for index, _ in choices):
                            target = edge
                    world = (self._root, sampled, position, {})
                    worlds.append((world, choices, target))
                    if expanded:
                        continue
                else:
                    world, choices, target = worlds[slot]
                # The root shares visits across worlds. Keep the normal batch
                # boundary even when the tail starts halfway through a batch.
                opening = None
                if step >= floor_start and target is not None and self._root.scheduled_visits(target) < minimum:
                    opening = target
                self._run_simulation(world, seed, observer, cancelled, choices, opening, pending, predict_batch)
                if pending and len(pending) == batch_size:
                    self._flush(pending, predict_batch, cancelled)
            if pending:
                self._flush(pending, predict_batch, cancelled)
        finally:
            self._legal_cache.clear()
            if pending:
                self._release_pending(pending)

        if first_position is None:
            raise RuleError("没有合法行动。")
        self._root_position = first_position
        choices = worlds[0][1]
        counts = self._root_counts(choices, excluded)
        chosen = self._choose_root(first_position, choices, counts, excluded)
        edge = choices[chosen][0]
        plan = first_position.move(first_position.indices[edge])
        value = self._root.edge_q[edge] if self._root.visits[edge] else self._root.q[0]
        stats = {
            "method": "mcts",
            "backend": getattr(self.model, "backend", "custom"),
            "value": value,
            "selected_visits": self._root.visits[edge],
            "nodes": len(self._tree_nodes) - initial_nodes,
            "root_candidates": len(choices) if excluded else len(first_position.actions),
            "simulations": budget,
            "samples": len(seeds),
            "elapsed_ms": round((perf_counter() - start) * 1000),
        }
        if minimum and any(target is not None and self._root.visits[target] >= minimum for _, _, target in worlds):
            stats["played_visit_floor"] = minimum
        return self._make_result(
            Decision(plan, describe(plan, first_position.board) if details else "", stats),
            first_position,
            choices,
            counts,
        )
