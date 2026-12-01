"""Adversarial search over sampled public-information game states.

No network, runtime training, or third-party packages. The entry point receives
only a player's public snapshot, never the real deck order or hidden hand.
"""

import math

from ..catalog import CARDS, COLOR_NAMES, COLORS, NOBLES, TOKEN_COLORS
from ..compat import (
    INF,
    Counter,
    OrderedDict,
    dataclass,
    deepcopy,
    deque,
    expose_cache,
    field,
    hashlib,
    json,
    lru_cache,
    perf_counter,
    random,
)
from ..compat import merge_maps as _merge_maps
from ..engine import RuleError, apply_action, default_payment, legal_actions, legal_takes
from .parallel import WorkerError, counters, position_context, run_worlds, should_parallel
from .params import DEFAULT_AI_PARAMS, normalize_params, player_params
from .runtime import BATCH_PLAYER_EVALUATION, COMPACT_SEARCH_CACHES, cache_key, cache_key_value, root_moves, sort_by
from .runtime import exchange_key as _exchange_key
from .runtime import position_key as _position_key
from .runtime import search_key as _search_key

LEVELS = DEFAULT_AI_PARAMS.levels.to_dict()
ANALYSIS_LEVEL = "extreme"
_CARD_BONUS = {card_id: COLORS.index(card["bonus"]) for card_id, card in CARDS.items()}
_CARD_INDEX = {card_id: index for index, card_id in enumerate(CARDS)}
# All printed costs are bounded by seven. A larger discount has the same zero
# demand, so this small immutable lookup replaces repeated per-target arithmetic.
_MAX_COST = max(max(card["cost"].values()) for card in CARDS.values())


def full_reserve_cost(costs, tokens, nearest, weight):
    """Exempt immediately payable cards only when at most one held gold is needed.

    Costs are already reduced by permanent bonuses. A payable card requiring
    more gold retains half the maximum pressure instead of being exempt.
    Ordinary non-immediate ETA estimates keep their existing pressure curve.
    """
    if nearest == 1:
        allowance = min(1, tokens[5])
        if not any(sum(max(0, required - held) for required, held in zip(cost, tokens)) <= allowance
                   for cost in costs):
            nearest = 2
    return weight * (1 - 1 / nearest)


def level_settings(level, params=None):
    if not isinstance(level, str) or level not in LEVELS:
        raise ValueError("未知的 AI 思考级别。")
    # Keep the legacy diagnostic scripts' local LEVELS overrides working.
    if params is None:
        return dict(LEVELS[level])
    settings = getattr(normalize_params(params).levels, level)
    return {name: getattr(settings, name) for name in ("seconds", "worlds", "beam", "roots", "depth")}


@lru_cache(maxsize=64)
def _color_demand(params):
    return tuple(tuple({card_id: min(params.demand_cost_cap, max(0, card["cost"][color] - discount))
                               * (1 + card["points"] * params.demand_point_weight)
                        for card_id, card in CARDS.items()} for discount in range(_MAX_COST + 1))
                 for color in COLORS)


@dataclass
class Decision:
    __annotations__ = {'action': dict, 'explanation': str, 'stats': dict}
    _record_fields = ('action', 'explanation', 'stats')


    stats = field(default_factory=dict)


class SearchStopped(Exception):
    pass


def _combine_world_values(values, params=DEFAULT_AI_PARAMS):
    """Aggregate sampled futures without letting one terminal score dominate.

    Preserve the normal score scale and proven wins/losses. The bounded signal
    is a search utility, not a calibrated estimate of a human win probability.
    """
    threshold = params.terminal_threshold
    if len(values) == 1 or all(value >= threshold for value in values) or all(value <= -threshold for value in values):
        return sum(values) / len(values)
    scale = params.world_value_scale
    signal = sum(1.0 if value >= threshold else -1.0 if value <= -threshold else math.tanh(value / scale) for value in values) / len(values)
    return scale * math.atanh(max(-0.999999, min(0.999999, signal)))


@lru_cache(maxsize=8192)
def _holdings(cards, noble_count):
    return (
        tuple(sum(CARDS[c]["bonus"] == color for c in cards) for color in COLORS),
        sum(CARDS[c]["points"] for c in cards) + 3 * noble_count,
    )


def _player_stats(player):
    return _holdings(tuple(player["cards"]), len(player["nobles"]))


def _reservation_slots(player):
    """Resolve remembered public reservations once, including mixed hands."""
    known = {card["id"] for card in player["reserved"] if not card.get("hidden")}
    public = [card["id"] for card in player.get("public_reserved", []) if card["id"] not in known]
    remaining = {level: [card for card in public if CARDS[card]["level"] == level] for level in (1, 2, 3)}
    slots = []
    for card in player["reserved"]:
        level = card["level"]
        card_id = card.get("id") if not card.get("hidden") else remaining[level].pop() if remaining[level] else None
        slots.append((level, card_id))
    return slots


def _public_seed(view):
    # Prices, payment suggestions, names and UI fields vary by observer even
    # when the search has exactly the same information. Hash only game facts.
    fields = _merge_maps({'players': [(player['id'], tuple((player['tokens'][c] for c in TOKEN_COLORS)), tuple(sorted((card['id'] for card in player['cards']))), tuple(sorted(((level, card_id or '') for (level, card_id) in _reservation_slots(player)))), tuple(sorted((card['id'] for card in player.get('public_reserved', [])))), tuple(sorted((noble['id'] for noble in player['nobles']))), player['turns']) for player in view['players']], 'market': tuple((tuple((card['id'] for card in view['market'][str(level)])) for level in (1, 2, 3))), 'bank': tuple((view['bank'][c] for c in TOKEN_COLORS)), 'nobles': tuple(sorted((noble['id'] for noble in view['nobles']))), 'deck_counts': view['deck_counts']}, {key: view[key] for key in ('turn', 'phase', 'current_player', 'final_round')})
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def sample_position(view, rng):
    """Construct one consistent belief; every card appears exactly once."""
    visible = {c["id"] for level in ("1", "2", "3") for c in view["market"][level]}
    for player in view["players"]:
        visible.update(c["id"] for c in player["cards"])
        visible.update(c["id"] for c in player["reserved"] if not c.get("hidden"))
        visible.update(c["id"] for c in player.get("public_reserved", []))
    pools = {str(level): [c for c, data in CARDS.items() if data["level"] == level and c not in visible] for level in (1, 2, 3)}
    # Consume the RNG in exactly the same tier order across CPython,
    # MicroPython and JSON reloads, regardless of mapping iteration order.
    for level in ("1", "2", "3"):
        rng.shuffle(pools[level])
    players = []
    for player in view["players"]:
        public = [c["id"] for c in player.get("public_reserved", [])]
        reserved = [card_id if card_id is not None else pools[str(level)].pop()
                    for level, card_id in sorted(_reservation_slots(player), key=lambda slot: (slot[0], slot[1] or ""))]
        reserved.sort()
        players.append({
            "id": player["id"], "name": player["name"], "tokens": player["tokens"].copy(),
            "cards": [c["id"] for c in player["cards"]], "reserved": reserved,
            "public_reserved": public, "nobles": [n["id"] for n in player["nobles"]], "turns": player["turns"],
        })
    return {
        "id": "sample", "revision": view["revision"], "players": players,
        "bank": view["bank"].copy(), "decks": pools,
        "market": {level: [c["id"] for c in row] for level, row in view["market"].items()},
        "nobles": [n["id"] for n in view["nobles"]], "current_player": view["current_player"],
        "turn": view["turn"], "phase": view["phase"], "final_round": view["final_round"],
        "winners": list(view["winners"]), "log": [],
    }


def _noble_distance(noble, owned):
    return sum(max(0, noble["requirements"][c] - owned[i]) for i, c in enumerate(COLORS))


@lru_cache(maxsize=8192)
def _noble_distances(owned, nobles):
    return tuple(_noble_distance(NOBLES[n], owned) for n in nobles)


@lru_cache(maxsize=4096)
def _eligible_noble_count(owned, nobles):
    return sum(all(owned[i] >= NOBLES[n]["requirements"][c] for i, c in enumerate(COLORS)) for n in nobles)


def _eta(player, card_id, bank, owned=None, params=DEFAULT_AI_PARAMS):
    """Estimated collection turns plus purchase, accounting for scarce colors."""
    owned = owned if owned is not None else _player_stats(player)[0]
    return _eta_cached(owned, tuple(player["tokens"][c] for c in TOKEN_COLORS), card_id, tuple(bank[c] for c in COLORS), params)


def _eta_fast(owned, tokens, card_id, bank, params=DEFAULT_AI_PARAMS):
    values = _eta_vector(owned, tokens, bank, params)
    index = _CARD_INDEX[card_id]
    value = values[index]
    if value is None:
        cost, capacity = _discount_table(owned)[index]
        value = values[index] = _eta_estimate(cost, capacity, tokens, bank, params)
    return value


@lru_cache(maxsize=65536)
def _eta_cached(owned, tokens, card_id, bank, params=DEFAULT_AI_PARAMS):
    """Keep the low-overhead original path for ordinary searches."""
    printed = CARDS[card_id]["cost"]
    cost, total = [], 0
    for i, color in enumerate(COLORS):
        value = printed[color] - owned[i]
        if value < 0:
            value = 0
        cost.append(value)
        total += value
    # Share the exact arithmetic with the vector-cache path. The explicit
    # stable gold allocation loop avoids repeated lambdas and tuple keys on
    # all runtimes, without changing any estimated distance.
    return _eta_estimate(cost, max(0, total - 10), tokens, bank, params)


@lru_cache(maxsize=8192)
def _eta_vector_cached(owned, tokens, bank, params):
    # Fill only requested cards. Markets and reserve targets reuse this same
    # resource context instead of hashing the full input once for every card.
    return [None] * len(CARDS)


def _eta_vector(owned, tokens, bank, params=DEFAULT_AI_PARAMS):
    # Canonicalize optional arguments before keying mutable distance buffers.
    return _eta_vector_cached(owned, tokens, bank, params)


_eta_vector = expose_cache(_eta_vector, _eta_vector_cached)


def _eta_estimate(cost, capacity, tokens, bank, params=DEFAULT_AI_PARAMS, collection_rate=None):
    missing = []
    total = 0
    for i in (0, 1, 2, 3, 4):
        difference = cost[i] - tokens[i]
        value = difference if difference > 0 else 0
        missing.append(value)
        total += value
    gold = tokens[5]
    if total <= gold:
        return 1.0
    remaining = total - gold
    # The extra term exceeds every deficit throughout the loop. This is the
    # same stable (missing > stock, missing) order as the original tuple key.
    priority = max(missing) + 1 if gold else 0
    while gold:
        index = 0
        best = missing[0] + priority * (missing[0] > bank[0])
        for i in (1, 2, 3, 4):
            candidate = missing[i] + priority * (missing[i] > bank[i])
            if candidate > best:
                best, index = candidate, i
        missing[index] -= 1
        gold -= 1
    color_turns, shortage = 0, 0
    for i in (0, 1, 2, 3, 4):
        value = missing[i]
        turns = value - 1 if value >= 2 and bank[i] >= 4 else value
        if turns > color_turns:
            color_turns = turns
        difference = value - bank[i]
        if difference > 0:
            shortage += difference
    rate = _collection_rate(bank, params) if collection_rate is None else collection_rate
    return 1 + max(remaining / rate, color_turns) + params.eta_shortage_penalty * shortage + params.eta_capacity_penalty * capacity


@lru_cache(maxsize=256)
def _discount_table(owned):
    """Printed costs after one discount vector, independent of held resources."""
    result = []
    for card in CARDS.values():
        cost = tuple(max(0, card["cost"][c] - owned[i]) for i, c in enumerate(COLORS))
        result.append((cost, max(0, sum(cost) - 10)))
    return tuple(result)


@lru_cache(maxsize=4096)
def _collection_rate(bank, params=DEFAULT_AI_PARAMS):
    """Bound estimated collection speed by the actual legal take sizes.

    Keep a finite estimate for an empty bank because later purchases can
    replenish it; legal action generation still forbids taking from emptiness.
    """
    maximum = min(3, sum(count > 0 for count in bank))
    if maximum < 2 and any(count >= 4 for count in bank):
        maximum = 2
    return max(1, min(params.collection_rate_cap, maximum))


def _color_values(game, player_id, params=DEFAULT_AI_PARAMS):
    player = game["players"][player_id]
    owned, points = _player_stats(player)
    visible = [c for level in ("1", "2", "3") for c in game["market"][level]] + player["reserved"]
    return _color_values_cached(owned, max(_player_stats(p)[1] for p in game["players"]), tuple(visible), tuple(game["nobles"]), params)


@lru_cache(maxsize=8192)
def _color_values_cached(owned, maximum_score, visible, nobles, params=DEFAULT_AI_PARAMS):
    phase_scale = max(params.phase_scale_floor, 1 - maximum_score / params.phase_score_scale)
    distances = _noble_distances(owned, nobles)
    demand_table = _color_demand(params)
    values = []
    for index, color in enumerate(COLORS):
        contributions = demand_table[index][min(_MAX_COST, owned[index])]
        demand = sum(contributions[c] for c in visible) / max(1, len(visible))
        noble_need = max((1 / max(1, distance) for n, distance in zip(nobles, distances) if owned[index] < NOBLES[n]["requirements"][color]), default=0)
        values.append(phase_scale * (params.color_base_value + params.color_demand_weight * demand + params.color_noble_weight * noble_need)
                      / (1 + max(0, owned[index] - params.color_redundancy_start) * params.color_redundancy_decay))
    return tuple(values)


def _player_value(game, player_id, params=DEFAULT_AI_PARAMS):
    player = game["players"][player_id]
    opponent = game["players"][1 - player_id]
    return _player_value_cached(_player_stats(player), _player_stats(opponent),
                                tuple(c for level in ("1", "2", "3") for c in game["market"][level]),
                                tuple(player["reserved"]), tuple(game["nobles"]),
                                tuple(player["tokens"][c] for c in TOKEN_COLORS),
                                tuple(game["bank"][c] for c in COLORS), params)


@lru_cache(maxsize=32768)
def _player_value_cached(holdings, other_holdings, market, reserved, nobles, tokens, bank, params=DEFAULT_AI_PARAMS):
    """Cache one player's exact value by its actual inputs, not the whole board."""
    owned, points = holdings
    other_owned, other_points = other_holdings
    value, features = _strategic_features(owned, points, other_owned, other_points, market + reserved, nobles, params)
    eta_for = _eta_cached
    targets = []
    best_future_score = points
    for card_id, utility, future_score in features:
        eta = eta_for(owned, tokens, card_id, bank, params)
        targets.append(utility / eta ** params.target_eta_power)
        if eta == 1:
            best_future_score = max(best_future_score, future_score)
    targets.sort(reverse=True)
    value += sum(n * w for n, w in zip(targets, params.target_rank_weights))
    value += sum(min(params.token_soft_cap, n) * params.token_value + max(0, n - params.token_soft_cap) * params.excess_token_value for n in tokens[:5])
    value += tokens[5] * params.gold_value
    value -= sum(min(params.reserve_penalty_cap, params.reserve_penalty_base + eta_for(owned, tokens, c, bank, params) * params.reserve_penalty_eta) for c in reserved)
    if len(reserved) == 3 and params.reserve_full_penalty:
        nearest = min(eta_for(owned, tokens, c, bank, params) for c in reserved)
        costs = _discount_table(owned)
        value -= full_reserve_cost((costs[_CARD_INDEX[c]][0] for c in reserved), tokens, nearest, params.reserve_full_penalty)
    if best_future_score >= 15:
        value += params.winning_threat_bonus + params.winning_threat_surplus * (best_future_score - 15)
    elif best_future_score >= params.near_win_min_points:
        value += (best_future_score - params.near_win_base_points) * params.near_win_point_value
    return value


@lru_cache(maxsize=32768)
def _player_value_fast_cached(holdings, other_holdings, market, reserved, nobles, tokens, bank, params=DEFAULT_AI_PARAMS):
    """Cache one player's exact value by its actual inputs, not the whole board."""
    owned, points = holdings
    other_owned, other_points = other_holdings
    value, features = _strategic_features(owned, points, other_owned, other_points, market + reserved, nobles, params)
    eta_values = _eta_vector(owned, tokens, bank, params)
    costs = _discount_table(owned)
    collection_rate = _collection_rate(bank, params)
    targets = []
    etas = []
    best_future_score = points
    for card_id, utility, future_score in features:
        index = _CARD_INDEX[card_id]
        eta = eta_values[index]
        if eta is None:
            cost, capacity = costs[index]
            eta = eta_values[index] = _eta_estimate(cost, capacity, tokens, bank, params, collection_rate)
        etas.append(eta)
        targets.append(utility / eta ** params.target_eta_power)
        if eta == 1:
            best_future_score = max(best_future_score, future_score)
    targets.sort(reverse=True)
    value += sum(n * w for n, w in zip(targets, params.target_rank_weights))
    value += sum(min(params.token_soft_cap, n) * params.token_value + max(0, n - params.token_soft_cap) * params.excess_token_value for n in tokens[:5])
    value += tokens[5] * params.gold_value
    value -= sum(min(params.reserve_penalty_cap, params.reserve_penalty_base + eta * params.reserve_penalty_eta) for eta in etas[-len(reserved):]) if reserved else 0
    if len(reserved) == 3 and params.reserve_full_penalty:
        value -= full_reserve_cost((costs[_CARD_INDEX[c]][0] for c in reserved), tokens, min(etas[-3:]), params.reserve_full_penalty)
    if best_future_score >= 15:
        value += params.winning_threat_bonus + params.winning_threat_surplus * (best_future_score - 15)
    elif best_future_score >= params.near_win_min_points:
        value += (best_future_score - params.near_win_base_points) * params.near_win_point_value
    return value


@lru_cache(maxsize=8192)
def _strategic_base(owned, points, other_owned, other_points, nobles, params=DEFAULT_AI_PARAMS):
    """Discounts and noble races are independent of the current market."""
    score_weight = params.score_weight_base + min(params.score_weight_growth_cap, max(points, other_points) * params.score_weight_growth)
    value = points * score_weight
    # The engine retains value, but redundant colors and late purchases diminish.
    phase_scale = max(params.phase_scale_floor, 1 - max(points, other_points) / params.phase_score_scale)
    for index in range(5):
        value += phase_scale * sum(params.discount_value / (1 + count * params.discount_decay) for count in range(min(owned[index], params.discount_count_cap)))
    noble_values = []
    distances = _noble_distances(owned, nobles)
    other_distances = _noble_distances(other_owned, nobles)
    for noble_id, distance, other_distance in zip(nobles, distances, other_distances):
        noble = NOBLES[noble_id]
        progress = 1 - distance / sum(noble["requirements"].values())
        race = params.noble_ahead_multiplier if distance <= other_distance else params.noble_behind_multiplier
        noble_values.append(race * (params.noble_progress_value * progress ** params.noble_progress_power + params.noble_distance_value / (distance + params.noble_distance_offset)))
    noble_values.sort(reverse=True)
    value += sum(n * w for n, w in zip(noble_values, params.noble_rank_weights))
    # A purchase adds exactly one discount. Compute its effect for five colors
    # once, rather than recomputing all noble distances for every visible card.
    noble_gains, noble_progress = [], []
    for index, color in enumerate(COLORS):
        advances = [int(owned[index] < NOBLES[n]["requirements"][color]) for n in nobles]
        noble_gains.append(3 if any(distance - advance == 0 for distance, advance in zip(distances, advances)) else 0)
        noble_progress.append(sum(advance * params.noble_purchase_progress / max(1, distance) for distance, advance in zip(distances, advances)))
    return value, score_weight, tuple(noble_gains), tuple(noble_progress)


@lru_cache(maxsize=8192)
def _strategic_features(owned, points, other_owned, other_points, visible, nobles, params=DEFAULT_AI_PARAMS):
    value, score_weight, noble_gains, noble_progress = _strategic_base(owned, points, other_owned, other_points, nobles, params)
    colors = _color_values_cached(owned, max(points, other_points), visible, nobles, params)
    features = []
    for card_id in visible:
        card = CARDS[card_id]
        index = _CARD_BONUS[card_id]
        noble_gain = noble_gains[index]
        utility = card["points"] * score_weight + colors[index] + noble_gain * score_weight
        utility += noble_progress[index]
        features.append((card_id, utility, points + card["points"] + noble_gain))
    return value, tuple(features)


def public_position_key(game):
    """Public board identity, excluding time and private reserved-card IDs.

    Accept raw boards or player snapshots so repetition memory never needs to
    give an AI the opponent's hidden cards or real deck order.
    """
    def card_id(card):
        return card["id"] if isinstance(card, dict) else card

    return (
        game["final_round"], tuple(tuple(card_id(c) for c in game["market"][level]) for level in ("1", "2", "3")),
        tuple(card_id(n) for n in game["nobles"]), tuple(game["bank"][c] for c in TOKEN_COLORS),
        tuple((tuple(p["tokens"][c] for c in TOKEN_COLORS), tuple(card_id(c) for c in p["cards"]),
               len(p["reserved"]), tuple(card_id(c) for c in p.get("public_reserved", [])),
               tuple(card_id(n) for n in p["nobles"])) for p in game["players"]),
    )


def _resource_copy(game):
    copied = dict(game, bank=game['bank'].copy(), players=[dict(p, tokens=p['tokens'].copy()) for p in game['players']])
    copied.pop("_ai_keys", None)
    return copied


def _return_options(player):
    return [{c: n for c, n in zip(TOKEN_COLORS, counts) if n}
            for counts in _return_counts(tuple(player["tokens"][c] for c in TOKEN_COLORS))]


@lru_cache(maxsize=4096)
def _return_counts(tokens):
    """Enumerate only feasible totals in the original stable color order."""
    excess = sum(tokens) - 10
    if excess <= 0:
        return ()
    suffix = [0] * (len(tokens) + 1)
    for i in range(len(tokens) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + tokens[i]
    results = []

    def visit(index, remaining, counts):
        if index == len(tokens) - 1:
            if remaining <= tokens[index]:
                results.append(counts + (remaining,))
            return
        for count in range(max(0, remaining - suffix[index + 1]), min(remaining, tokens[index]) + 1):
            visit(index + 1, remaining - count, counts + (count,))

    visit(0, excess, ())
    visit = None  # Break the recursive closure's reference cycle.
    return tuple(results)


def _move_key(game, move):
    """Compare actual payments and exchanges, treating omitted zeroes alike."""
    payment = move.get("payment")
    if move["action"] == "buy" and payment is None:
        payment = default_payment(game["players"][move["player_id"]], move["card_id"])
    return (move["action"], move["player_id"], move.get("card_id"), move.get("level"), move.get("noble_id"),
            tuple((move.get("tokens") or {}).get(c, 0) for c in TOKEN_COLORS),
            tuple((payment or {}).get(c, 0) for c in TOKEN_COLORS),
            tuple((move.get("return_tokens") or {}).get(c, 0) for c in TOKEN_COLORS),
            tuple(_move_key(game, followup) for followup in move.get("followups", ())))


@lru_cache(maxsize=8192)
def _payment_counts(cost, tokens):
    """All legal payments, including every allocation of replacement gold."""
    results = []

    def visit(index, gold, counts):
        if index == len(COLORS):
            results.append(counts + (gold,))
            return
        for ordinary in range(min(cost[index], tokens[index]), -1, -1):
            used = gold + cost[index] - ordinary
            if used <= tokens[-1]:
                visit(index + 1, used, counts + (ordinary,))

    visit(0, 0, ())
    visit = None
    return tuple(results)


class Search:
    def __init__(self, root, settings, seconds, max_nodes=None, cancelled=None, recent_positions=None, *, params=None):
        self.root = root
        self.params = normalize_params(params)
        self.action_priorities = {action: index for index, action in enumerate(reversed(self.params.tie_action_order))}
        self.settings = dict(settings)
        self.deadline = None if seconds is None else perf_counter() + seconds
        self.full_width = settings["beam"] is None
        self.large_search = False
        self.compact_caches = COMPACT_SEARCH_CACHES
        # Timed beam searches have path-dependent cycle truncation. Their
        # values must not enter a path-independent transposition table.
        self.use_transpositions = self.full_width
        self.transpositions = {}
        self.transposition_capacity = 32768
        self.transposition_order = deque()
        self.shallow_transposition_order = deque()
        self.transposition_hits = 0
        self.transposition_cutoffs = 0
        self.lazy_leaf = self.full_width
        self.direct_leaves = True
        self.direct_leaf_nodes = 0
        self.leaf_profiles = {}
        self.leaf_distances = {}
        self.leaf_contexts = {}
        self.leaf_context_order = deque()
        self.leaf_context_evictions = 0
        self.leaf_context_hits = 0
        self.reuse_leaf_contexts = settings["worlds"] >= 6
        # Keep explicit alternative/frozen AI sources bound to their own
        # evaluation helpers rather than importing the live core from leaf.py.
        self.leaf_helpers = {"index": _CARD_INDEX, "rate": _collection_rate,
                             "costs": _discount_table, "eta": _eta_estimate,
                             "features": _strategic_features, "key": cache_key,
                             "eligible": _eligible_noble_count, "stats": _player_stats, "position": _position_key,
                             "payment": default_payment, "reserve_cost": full_reserve_cost}
        self.lazy_children = 0
        self.merged_exchanges = 0
        self.deduplicated_moves = 0
        self.killers = {}
        self.defer_children = True
        self.deferred_marker = object()
        self.deferred_children = 0
        self.materialized_children = 0
        self.probed_children = 0
        self.probe_cutoffs = 0
        self.max_nodes = self.params.max_nodes if max_nodes is None else max_nodes
        self.cancelled = cancelled
        self.nodes = 0
        self.depth = 1
        self.cache = {}
        self.move_cache = {}
        self.cached_moves = 0
        self.take_cache = {}
        self.cached_take_moves = 0
        self.take_cache_hits = 0
        self.children_cache = {}
        self.principal = {}
        self.child_cache_hits = 0
        self.cutoffs = 0
        self.root_cutoffs = 0
        self.root_samples_skipped = 0
        self.root_was_pruned = False
        self.root_scouts = 0
        self.root_scout_cutoffs = 0
        self.root_scout_researches = 0
        self.cached_children = 0
        self.tie_cache = {}
        self.frontier_cache = {}
        self.public_frontier_cache = {}
        self.public_frontier_hits = 0
        self.reuse_public_frontier = settings["worlds"] >= 6
        self.tactical_probes = 0
        self.recent = Counter(recent_positions or ())
        self.recent_card_limit = max((sum(len(player[1]) for player in key[4])
                                      for _, key in self.recent), default=-1)

    def configure_workload(self, root_count, position=None):
        # Full hands can produce large interior exchanges even with few roots.
        # Reuse the existing bounded large-search caches and worker GC policy.
        pressure = (position is not None and root_count >= 24
                    and all(sum(player["tokens"].values()) >= 8 for player in position["players"]))
        self.large_search = self.full_width and (root_count >= 128 or pressure)
        if self.large_search:
            self.transposition_capacity = 131072

    def tie_key(self, worlds, move):
        """Prefer a better reservation target, then use a stable action order.

        The actor's own potential is a secondary criterion for both seats and
        minimizing nodes. A blind reservation uses sampled tops, never the real
        deck. Potential never overrides a better searched position value.
        """
        actor = move["player_id"]
        card_ids = tuple(move.get("card_id") or (world["decks"][str(move["level"])][-1]
                         if move.get("level") and world["decks"][str(move["level"])] else None)
                         for world in worlds) if move["action"] == "reserve" else ()
        potential = 0.0
        if card_ids:
            key = cache_key((tuple(_position_key(world) for world in worlds), card_ids))
            if key not in self.tie_cache:
                if len(self.tie_cache) >= 8192:
                    self.tie_cache.clear()
                self.tie_cache[key] = sum(_card_potential(world, actor, card_id, self.params)
                                          for world, card_id in zip(worlds, card_ids) if card_id) / len(worlds)
            potential = self.tie_cache[key]
        stable = json.dumps(move, sort_keys=True, separators=(",", ":"))
        # Keep the existing action-type order for ties across unlike actions;
        # target potential only separates competing reservations.
        return self.action_priorities[move["action"]], potential, stable

    def rank(self, game, records, *, worlds=None):
        maximizing = game["current_player"] == self.root
        worlds = worlds or [game]
        # Ignore sub-nanopoint floating error when comparing equal valuations.
        ranked = sort_by(records, key=lambda item: round(item[0], 9), reverse=maximizing)
        start = 0
        while start < len(ranked):
            end = start + 1
            value = round(ranked[start][0], 9)
            while end < len(ranked) and round(ranked[end][0], 9) == value:
                end += 1
            if end - start > 1:
                ranked[start:end] = sort_by(ranked[start:end], key=lambda item: self.tie_key(worlds, item[1]), reverse=True)
            start = end
        return ranked

    def transition_cost(self, before, after):
        if after["phase"] == "finished":
            return 0.0
        # Most edges change a market card or resources. Compare the raw public
        # components first instead of building two large nested tuple keys.
        unchanged = (before["final_round"] == after["final_round"]
                     and before["bank"] == after["bank"] and before["market"] == after["market"]
                     and before["nobles"] == after["nobles"]
                     and all(a["tokens"] == b["tokens"] and a["cards"] == b["cards"]
                             and len(a["reserved"]) == len(b["reserved"])
                             and a.get("public_reserved", []) == b.get("public_reserved", [])
                             and a["nobles"] == b["nobles"] for a, b in zip(before["players"], after["players"])))
        # A purchase irreversibly increases the number of development cards.
        # Such descendants cannot match an earlier history with fewer cards.
        possible_repeat = self.recent and sum(len(p["cards"]) for p in after["players"]) <= self.recent_card_limit
        repeats = self.recent[(after["current_player"], public_position_key(after))] if possible_repeat else 0
        return self.params.no_progress_penalty * unchanged + self.params.repetition_penalty * repeats

    def score_after(self, before, after, *, tactical=False, position_key=None):
        charge = self.transition_cost(before, after)
        value = self.frontier_value(after) if tactical else self.evaluate(after, position_key)
        return value + (-charge if before["current_player"] == self.root else charge)

    def _terminal_ranking(self, scores, counts):
        ranking = [(points, -count) for points, count in zip(scores, counts)]
        if ranking[0] == ranking[1]:
            return 0.0
        won = ranking[self.root] > ranking[1 - self.root]
        return (self.params.terminal_value if won else -self.params.terminal_value) + (scores[self.root] - scores[1 - self.root]) * self.params.terminal_point_value

    def _buy_scores(self, game, buys):
        if not buys:
            return []
        actor = game["current_player"]
        owned, points = _player_stats(game["players"][actor])
        distances = [(_noble_distance(NOBLES[n], owned), NOBLES[n]["requirements"]) for n in game["nobles"]]
        gains = {color: 3 if any(distance - int(owned[i] < needs[color]) == 0 for distance, needs in distances) else 0
                 for i, color in enumerate(COLORS)}
        return [(card, points + CARDS[card]["points"] + gains[CARDS[card]["bonus"]]) for card in buys]

    def _last_reply_value(self, game):
        """Solve player one's final turn: purchases plus any legal quiet move.

        Token/payment variants and market refills cannot affect a finished
        game's ranking. A noble visit adds three points for any valid choice.
        """
        player = game["players"][1]
        scores = [_player_stats(p)[1] for p in game["players"]]
        counts = [len(p["cards"]) for p in game["players"]]
        legal = legal_actions(game)
        values = []
        for _, points in self._buy_scores(game, legal["buy"]):
            values.append(self._terminal_ranking([scores[0], points], [counts[0], counts[1] + 1]))
        if legal["take"] or legal["reserve"] or legal["reserve_deck"] or legal["pass"]:
            owned = _player_stats(player)[0]
            noble = 3 if any(_noble_distance(NOBLES[n], owned) == 0 for n in game["nobles"]) else 0
            values.append(self._terminal_ranking([scores[0], scores[1] + noble], counts))
        self.tactical_probes += len(values)
        return (max if self.root == 1 else min)(values)

    def frontier_value(self, game):
        """Extend only forcing endgame threats beyond the normal depth limit."""
        if game["phase"] != "action":
            return self.evaluate(game)
        actor = game["current_player"]
        if not game["final_round"] and _player_stats(game["players"][actor])[1] < self.params.tactical_min_points:
            return self.evaluate(game)
        public_key = None
        key = None
        if self.reuse_public_frontier:
            public_key = cache_key(_position_key(game))
            if public_key in self.public_frontier_cache:
                self.public_frontier_hits += 1
                return self.public_frontier_cache[public_key]
        else:
            key = _search_key(game)
            if key in self.frontier_cache:
                return self.frontier_cache[key]
        value = None
        if game["final_round"] and actor == 1:
            value = self._last_reply_value(game)
        elif _player_stats(game["players"][actor])[1] >= self.params.tactical_min_points:
            finishes = [(card, points) for card, points in self._buy_scores(game, legal_actions(game)["buy"]) if points >= 15]
            # Only player zero's finishing buy can reveal a replacement for
            # player one's final reply. All other frontier results depend on
            # the current board, not on the still-unexposed deck suffixes.
            if self.reuse_public_frontier and actor == 0 and finishes:
                key = _search_key(game)
                if key in self.frontier_cache:
                    return self.frontier_cache[key]
            wins = []
            for card, _ in finishes:
                if self.cancelled is not None and self.cancelled():
                    raise SearchStopped()
                move = {"action": "buy", "card_id": card, "player_id": actor}
                plans = self.complete_moves(game, move) if self.full_width else [move]
                for plan in plans:
                    after = self.transition(game, plan)
                    ending = self.evaluate(after) if after["phase"] == "finished" else self._last_reply_value(after)
                    self.tactical_probes += 1
                    actor_wins = ending >= self.params.terminal_threshold if actor == self.root else ending <= -self.params.terminal_threshold
                    if actor_wins:
                        wins.append(ending)
            if wins:
                value = (max if actor == self.root else min)(wins)
        if value is None:
            value = self.evaluate(game)
        target = self.public_frontier_cache if key is None else self.frontier_cache
        if len(target) < 4096:
            target[public_key if key is None else key] = value
        return value

    def take_plans(self, game, tokens, *, seen=None):
        actor = game["current_player"]
        move = {"action": "take", "tokens": tokens, "player_id": actor}
        if sum(game["players"][actor]["tokens"].values()) + sum(tokens.values()) <= 10:
            if seen is not None:
                held = tuple(game["players"][actor]["tokens"][c] + tokens.get(c, 0) for c in TOKEN_COLORS)
                try:
                    key = bytes(held)
                except ValueError:
                    key = cache_key(held)
                if key in seen:
                    self.deduplicated_moves += 1
                    return []
                seen.add(key)
            return [move]
        if self.full_width:
            held = tuple(game["players"][actor]["tokens"][c] + tokens.get(c, 0) for c in TOKEN_COLORS)
            result = []
            for counts in _return_counts(held):
                if seen is not None:
                    after = (held[0] - counts[0], held[1] - counts[1], held[2] - counts[2],
                             held[3] - counts[3], held[4] - counts[4], held[5] - counts[5])
                    try:
                        key = bytes(after)
                    except ValueError:
                        key = cache_key(after)
                    if key in seen:
                        self.deduplicated_moves += 1
                        continue
                    seen.add(key)
                result.append(dict(move, return_tokens={c: n for c, n in zip(TOKEN_COLORS, counts) if n}))
            return result
        taken = _resource_copy(game)
        for color, count in tokens.items():
            taken["players"][actor]["tokens"][color] += count
            taken["bank"][color] -= count
        plans = []
        for returned in _return_options(taken["players"][actor]):
            after = _resource_copy(taken)
            for color, count in returned.items():
                after["players"][actor]["tokens"][color] -= count
                after["bank"][color] += count
            after["current_player"] = 1 - actor
            plans.append((self.score_after(game, after), dict(move, return_tokens=returned)))
        plans.sort(key=lambda item: item[0], reverse=actor == self.root)
        # Keep several complete exchanges for adversarial search, rather than
        # greedily fixing one return and later choosing a different real return.
        return [plan for _, plan in plans[:self.settings["beam"]]]

    def check(self):
        if self.cancelled is not None and self.cancelled():
            raise SearchStopped()
        if (self.deadline is not None and perf_counter() >= self.deadline) or (self.max_nodes is not None and self.nodes >= self.max_nodes):
            raise SearchStopped()

    def evaluate(self, game, position_key=None):
        if game["phase"] == "finished":
            if len(game["winners"]) == 2:
                return 0.0
            return (self.params.terminal_value if self.root in game["winners"] else -self.params.terminal_value) + (_player_stats(game["players"][self.root])[1] - _player_stats(game["players"][1 - self.root])[1]) * self.params.terminal_point_value
        key = _position_key(game) if position_key is None else position_key
        storage_key = cache_key(key)
        if storage_key not in self.cache:
            if len(self.cache) >= 16384:
                self.cache.clear()
            # The key already contains the immutable evaluation inputs. Reuse
            # them for both players instead of rebuilding each tuple twice.
            _, _, _, nobles, rows, bank, players = key
            market = tuple(card for row in rows for card in row)
            holdings = tuple(_holdings(player[0], len(player[2])) for player in players)
            # Batch distances also avoid costly per-card cache wrappers in the
            # browser, even when few root moves hide a large interior search.
            if self.compact_caches:
                # Validated probes and directly evaluated leaves frequently
                # reach the same resources/material. Share the exact evaluator
                # instead of maintaining a second text-keyed ETA/value cache.
                from .leaf import prepared_value
                values = [prepared_value(self, holdings[i], holdings[1 - i], market, players[i][1], nobles)(
                    players[i][3], bank[:len(COLORS)]) for i in (self.root, 1 - self.root)]
            else:
                value_for = _player_value_fast_cached if self.large_search or BATCH_PLAYER_EVALUATION else _player_value_cached
                values = [value_for(holdings[i], holdings[1 - i], market, players[i][1], nobles,
                                    players[i][3], bank[:len(COLORS)], self.params) for i in (self.root, 1 - self.root)]
            self.cache[storage_key] = values[0] - self.params.opponent_value_weight * values[1]
        return self.cache[storage_key]

    def candidates(self, game, *, distinct=False):
        player_id = game["current_player"]
        player = game["players"][player_id]
        if game["phase"] in ("return_tokens", "choose_noble"):
            moves = self.mandatory_options(game)
            return [complete for move in moves for complete in self.complete_moves(game, move)] if self.full_width else moves
        key = cache_key(_position_key(game))
        merging = distinct and self.full_width and game["phase"] == "action" and sum(player["tokens"].values()) >= 8
        if merging:
            key = key, True
        if key in self.move_cache:
            return self.move_cache[key]
        legal = legal_actions(game)
        take_key, take_entry = None, None
        # Extra retained move dictionaries did not improve the MicroPython
        # full-move corpus consistently. Keep its existing position cache;
        # native searches also reuse coin plans across different materials.
        caching_takes = merging and not self.compact_caches
        if caching_takes:
            resources = ((player_id,) + tuple(player["tokens"][c] for c in TOKEN_COLORS)
                         + tuple(game["bank"][c] for c in COLORS))
            try:
                take_key = bytes(resources)
            except ValueError:
                take_key = cache_key(resources)
            take_entry = self.take_cache.get(take_key)
        if take_entry is not None:
            # Complete coin exchanges depend on resources, not market cards,
            # discounts or nobles. Noble choices are still expanded below.
            moves, duplicates = take_entry
            moves = list(moves)
            self.deduplicated_moves += duplicates
            self.take_cache_hits += 1
        else:
            exchanges = set() if merging else None
            before = self.deduplicated_moves
            moves = [move for tokens in legal["take"] for move in self.take_plans(game, tokens, seen=exchanges)]
            if caching_takes and len(self.take_cache) < 256 and self.cached_take_moves + len(moves) <= 6000:
                self.take_cache[take_key] = tuple(moves), self.deduplicated_moves - before
                self.cached_take_moves += len(moves)
        if self.full_width and legal["buy"]:
            owned = _player_stats(player)[0]
            tokens = tuple(player["tokens"][c] for c in TOKEN_COLORS)
            costs = _discount_table(owned)
            payments = {}
        for card_id in legal["buy"]:
            moves.append({"action": "buy", "card_id": card_id, "player_id": player_id})
            payment = default_payment(player, card_id)
            if self.full_width:
                cost = costs[_CARD_INDEX[card_id]][0]
                if cost not in payments:
                    payments[cost] = _payment_counts(cost, tokens)
                for counts in payments[cost]:
                    variant = dict(zip(TOKEN_COLORS, counts))
                    if variant != payment:
                        moves.append({"action": "buy", "card_id": card_id, "payment": variant, "player_id": player_id})
                continue
            spare_gold = player["tokens"]["gold"] - payment["gold"]
            if spare_gold:
                colors = _color_values(game, player_id, self.params)
                options = sorted((i for i, c in enumerate(COLORS) if payment[c]), key=lambda i: colors[i], reverse=True)[:self.params.payment_color_candidates]
                for i in options:
                    variant = payment.copy()
                    amount = min(spare_gold, variant[COLORS[i]])
                    variant[COLORS[i]] -= amount
                    variant["gold"] += amount
                    moves.append({"action": "buy", "card_id": card_id, "payment": variant, "player_id": player_id})
        moves += [{"action": "reserve", "card_id": c, "player_id": player_id} for c in legal["reserve"]]
        moves += [{"action": "reserve", "level": n, "player_id": player_id} for n in legal["reserve_deck"]]
        if legal["pass"]:
            moves.append({"action": "pass", "player_id": player_id})
        if self.full_width:
            # Complete all mandatory choices as branches of this same turn.
            # Their legality depends on holdings, not sampled deck contents, so
            # the resulting commands can be evaluated in every sampled world.
            moves = self.complete_candidates(game, moves)
        if len(self.move_cache) < 2048 and self.cached_moves + len(moves) <= 16000:
            self.move_cache[key] = moves
            self.cached_moves += len(moves)
        return moves

    def complete_candidates(self, game, moves):
        """Share mandatory-choice facts across generated legal action variants.

        Payments for one card share discounts and noble eligibility. All
        complete takes have already returned excess coins. Reservations share
        the same gold and return options, independently of their target card.
        Keep both the original command order and every noble branch.
        """
        actor = game["current_player"]
        player = game["players"][actor]
        held_count = sum(player["tokens"].values())
        if game["phase"] != "action" or held_count > 10:
            return [complete for move in moves for complete in self.complete_moves(game, move)]
        owned = _player_stats(player)[0]
        nobles = tuple(game["nobles"])
        choices = {}
        returns = None
        gold = int(game["bank"]["gold"] > 0)
        result = []
        for move in moves:
            self.check()
            kind = move["action"]
            bonus = CARDS[move["card_id"]]["bonus"] if kind == "buy" else None
            if bonus not in choices:
                discounts = tuple(value + int(color == bonus) for color, value in zip(COLORS, owned)) if bonus else owned
                eligible = [n for n, distance in zip(nobles, _noble_distances(discounts, nobles)) if distance == 0]
                choices[bonus] = eligible if len(eligible) > 1 else ()
            eligible = choices[bonus]
            if kind == "reserve" and "return_tokens" not in move and held_count + gold > 10:
                if returns is None:
                    held = {"tokens": dict(player["tokens"], gold=player["tokens"]["gold"] + gold)}
                    returns = _return_options(held)
                for returned in returns:
                    plan = dict(move, return_tokens=returned)
                    if eligible:
                        self.nodes += 1 + len(eligible)
                        result.extend(dict(plan, followups=[{"action": "choose_noble", "noble_id": n, "player_id": actor}])
                                      for n in eligible)
                    else:
                        result.append(plan)
            elif eligible:
                # Preserve the logical expansion count of complete_moves.
                self.nodes += 1 + len(eligible)
                result.extend(dict(move, followups=[{"action": "choose_noble", "noble_id": n, "player_id": actor}])
                              for n in eligible)
            else:
                result.append(move)
        return result

    def mandatory_options(self, game):
        actor = game["current_player"]
        if game["phase"] == "return_tokens":
            return [{"action": "return_tokens", "tokens": tokens, "player_id": actor}
                    for tokens in _return_options(game["players"][actor])]
        owned = _player_stats(game["players"][actor])[0]
        return [{"action": "choose_noble", "noble_id": n, "player_id": actor}
                for n in game["nobles"] if _noble_distance(NOBLES[n], owned) == 0]

    def complete_moves(self, game, move):
        actor = move["player_id"]
        action = move["action"]
        if action == "choose_noble":
            return [move]
        player = game["players"][actor]
        count = sum(player["tokens"].values())
        if action == "reserve":
            gold = int(game["bank"]["gold"] > 0)
            count += gold
            if count > 10 and "return_tokens" not in move:
                # Resources do not depend on the sampled reserved card. Form
                # complete reservations directly, without simulating a separate
                # return for every market/deck target and sampled world.
                held = {"tokens": dict(player['tokens'], gold=player['tokens']['gold'] + gold)}
                return [plan for returned in _return_options(held)
                        for plan in self.complete_moves(game, dict(move, return_tokens=returned))]
            count -= sum(move.get("return_tokens", {}).values())
        elif action == "take":
            count += sum(move["tokens"].values()) - sum(move.get("return_tokens", {}).values())
        elif action == "return_tokens":
            count -= sum(move["tokens"].values())
        elif action == "buy":
            count -= sum((move.get("payment") or default_payment(player, move["card_id"])).values())
        owned = _player_stats(player)[0]
        if action == "buy":
            bonus = CARDS[move["card_id"]]["bonus"]
            owned = tuple(value + int(color == bonus) for color, value in zip(COLORS, owned))
        if count <= 10 and _eligible_noble_count(owned, tuple(game["nobles"])) <= 1:
            # The rule engine automatically resolves zero/one noble. Avoid a
            # duplicate simulation when there is no mandatory branch to expand;
            # transition() still applies and validates the move normally.
            return [move]
        after = apply_action(game, move, simulate=True, record_log=False)
        self.nodes += 1

        def finish(board, followups):
            if self.cancelled is not None and self.cancelled():
                raise SearchStopped()
            if board["current_player"] != actor or board["phase"] not in ("return_tokens", "choose_noble"):
                return [_merge_maps(move, {'followups': followups} if followups else {})]
            plans = []
            for followup in self.mandatory_options(board):
                child = apply_action(board, followup, simulate=True, record_log=False)
                self.nodes += 1
                plans.extend(finish(child, list(followups) + [followup]))
            return plans

        plans = finish(after, [])
        finish = None
        return plans

    def transition(self, game, move, *, complete_only=False, count_node=True):
        self.nodes += int(count_node)
        after = apply_action(game, {key: value for key, value in move.items() if key != "followups"}, simulate=True, record_log=False)
        actor = move["player_id"]
        # Review a recorded turn using its real mandatory choices, rather than
        # silently substituting the AI's preferred return or noble.
        for followup in move.get("followups", ()):
            if after["current_player"] != actor or after["phase"] not in ("return_tokens", "choose_noble"):
                raise RuleError("实际操作的后续选择不属于当前回合。")
            after = apply_action(after, followup, simulate=True, record_log=False)
            self.nodes += 1
        # Mandatory sub-decisions belong to the same turn, rather than the opponent.
        if complete_only and after["current_player"] == actor and after["phase"] in ("return_tokens", "choose_noble"):
            raise RuleError("搜索提示缺少本回合的必要选择。")
        while after["current_player"] == actor and after["phase"] in ("return_tokens", "choose_noble"):
            options = []
            for followup in self.candidates(after):
                child = apply_action(after, followup, simulate=True, record_log=False)
                self.nodes += 1
                options.append((self.evaluate(child), child))
            after = (max if actor == self.root else min)(options, key=lambda item: item[0])[1]
        return after

    def leaf_children(self, game, moves=None, exchanges=None):
        """Expand final-ply moves only when alpha-beta actually needs them.

        This ordering is a cheap hint; every legal move remains available.
        In particular, no static score is used to discard a candidate.
        """
        actor = game["current_player"]
        moves = self.candidates(game, distinct=True) if moves is None else moves
        from .leaf import direct_leaf
        evaluate_move = direct_leaf(self, game) if self.direct_leaves else None
        colors = _color_values(game, actor, self.params)
        player = game["players"][actor]
        weights = dict(zip(COLORS, (value / (self.params.ordering_token_offset + player["tokens"][color]) for color, value in zip(COLORS, colors))))
        weights["gold"] = self.params.gold_value
        buys = self._buy_scores(game, tuple(OrderedDict.fromkeys(move["card_id"] for move in moves if move["action"] == "buy")))
        buy_scores = dict(buys)
        other = 1 - actor
        threats = set()
        if _player_stats(game["players"][other])[1] >= self.params.tactical_min_points:
            market = [card for level in ("1", "2", "3") for card in game["market"][level]]
            threats = {card for card, points in self._buy_scores(dict(game, current_player=other), market)
                       if points >= 15 and _eta(game["players"][other], card, game["bank"], params=self.params) == 1}

        def hint(move):
            action = move["action"]
            if action == "buy":
                return self.params.ordering_winning_buy if buy_scores[move["card_id"]] >= 15 else self.params.ordering_buy, buy_scores[move["card_id"]]
            if action == "take":
                return self.params.ordering_take, sum(((move["tokens"].get(c, 0) - move.get("return_tokens", {}).get(c, 0)) * weights[c]) for c in TOKEN_COLORS)
            if action == "reserve":
                return (self.params.ordering_block_reserve if move.get("card_id") in threats else self.params.ordering_reserve), 0
            return self.params.ordering_other, 0

        seen = set() if exchanges is None else exchanges
        merging = sum(player["tokens"].values()) >= 8
        check = self.check
        for move in sort_by(moves, key=hint, reverse=True):
            check()
            if merging and move["action"] == "take":
                exchange = _exchange_key(move)
                if exchange in seen:
                    self.merged_exchanges += 1
                    continue
                seen.add(exchange)
            value = evaluate_move(move) if evaluate_move is not None else None
            if value is not None:
                self.nodes += 1
                check()
                self.lazy_children += 1
                self.direct_leaf_nodes += 1
                yield value, move, None
                continue
            after = self.transition(game, move)
            self.lazy_children += 1
            yield 0.0, move, after

    def staged_children(self, game, probes, lazy, defer=False):
        """Try previous cutoffs before paying for the remaining move ordering.

        Hints affect order only: an unsuccessful probe is followed by every
        other legal result, with the same evaluations and alpha-beta windows.
        """
        chosen = []
        children = []
        seen = set()
        exchanges = set()
        for move in probes:
            if move in chosen:
                continue
            self.check()
            try:
                # The real rules validate a remembered complete turn directly.
                # Only a failed cutoff needs the large middle-game move list.
                after = self.transition(game, move, complete_only=True)
            except RuleError:
                continue
            chosen.append(move)
            self.probed_children += 1
            seen.add(_search_key(after))
            if move["action"] == "take":
                exchanges.add(_exchange_key(move))
            record = (0.0, move, after)
            children.append(record)
            yield record
        self.check()
        moves = self.candidates(game, distinct=True)
        remaining = [move for move in moves if move not in chosen]
        if lazy:
            yield from self.leaf_children(game, remaining, exchanges)
        else:
            # Include the already expanded probes in the normal child cache,
            # but never apply or search those commands a second time here.
            children = [(self.score_after(game, child), move, child) for _, move, child in children]
            for record in self.expanded_children(game, remaining, children, seen, defer=defer):
                if record[1] not in chosen:
                    yield record

    def ordered_children(self, game, *, lazy=False, probes=(), defer=False):
        cache_key = _search_key(game)
        if cache_key in self.children_cache:
            self.child_cache_hits += 1
            children = self.children_cache[cache_key]
            if not defer and not lazy:
                for record in children:
                    if record[2] is self.deferred_marker:
                        record[2] = self.transition(game, record[1], count_node=False)
                        self.materialized_children += 1
            return sort_by(children, key=lambda item: next((i for i, move in enumerate(probes) if item[1] == move), len(probes))) if probes else children
        if probes:
            return self.staged_children(game, probes, lazy, defer)
        if lazy:
            return self.leaf_children(game)
        return self.expanded_children(game, self.candidates(game, distinct=True), defer=defer)

    def expanded_children(self, game, moves, children=None, seen=None, *, defer=False):
        children = [] if children is None else children
        seen = set() if seen is None else seen
        from .leaf import direct_leaf
        evaluate_move = direct_leaf(self, game, frontier=False) if defer and self.defer_children else None
        hinted = [move for _, move, _ in children if move["action"] != "take"]
        exchanges = set()
        for _, move, _ in children:
            if move["action"] == "take":
                exchanges.add(_exchange_key(move))
        merging = self.full_width and sum(game["players"][game["current_player"]]["tokens"].values()) >= 8
        for move in moves:
            self.check()
            if merging and move["action"] == "take":
                exchange = _exchange_key(move)
                if exchange in exchanges:
                    self.merged_exchanges += 1
                    continue
                exchanges.add(exchange)
            if evaluate_move is not None:
                # Default versus explicit zero-filled payments can describe
                # the same remembered turn; retain the original representative.
                matches = [hint for hint in hinted if hint["action"] == move["action"]
                           and hint.get("card_id") == move.get("card_id") and hint.get("level") == move.get("level")]
                if matches and any(_move_key(game, hint) == _move_key(game, move) for hint in matches):
                    self.nodes += 1 + len(move.get("followups", ()))
                    continue
                value = evaluate_move(move)
                if value is not None:
                    self.nodes += 1
                    self.deferred_children += 1
                    children.append([value, move, self.deferred_marker])
                    continue
            after = self.transition(game, move)
            key = _search_key(after)
            if key in seen:
                continue
            seen.add(key)
            # Cache encodings retain the complete logical board identity.
            position = cache_key_value(key)[0]
            children.append((self.score_after(game, after, position_key=position), move, after))
        children = self.rank(game, children)
        children = self.retain_defenses(game, children, self.settings["beam"])
        # Retain only searched branches, and bound per-decision memory. Keeping
        # upper levels from earlier iterations avoids rebuilding them at depth N.
        compact = self.compact_caches and self.large_search
        position_limit = 64 if compact else 512
        child_limit = 1024 if compact else 12000
        if len(self.children_cache) < position_limit and self.cached_children + len(children) <= child_limit:
            self.children_cache[_search_key(game)] = children
            self.cached_children += len(children)
        return children

    def retain_defenses(self, game, ranked, width):
        """Keep a few legal interceptions of an opponent's near-term finish."""
        if self.full_width or width is None:
            return list(ranked)
        selected = list(ranked[:width])
        opponent = 1 - game["current_player"]
        player = game["players"][opponent]
        owned, points = _player_stats(player)
        if (self.settings["beam"] < self.params.defense_min_beam or width < self.params.defense_min_width
                or points < self.params.tactical_min_points or len(ranked) <= width
                or (game["final_round"] and game["current_player"] == 1)):
            return selected
        market = [card for level in ("1", "2", "3") for card in game["market"][level]]
        other_turn = dict(game, current_player=opponent)
        threats = {card for card, score in self._buy_scores(other_turn, market)
                   if score >= 15 and _eta(player, card, game["bank"], owned, self.params) <= self.params.defense_max_eta}
        covered = {move.get("card_id") for _, move, _ in selected if move["action"] in ("buy", "reserve")}
        added = 0
        for record in ranked:
            move = record[1]
            card = move.get("card_id")
            if move["action"] not in ("buy", "reserve") or card not in threats or card in covered:
                continue
            # Always preserve the best heuristic move as well as interceptions.
            replace = next((i for i in range(len(selected) - 1, 0, -1) if selected[i][1].get("card_id") not in threats), None)
            if replace is None:
                break
            selected[replace] = record
            covered.add(card)
            added += 1
            if added >= (self.params.defense_wide_slots if width >= self.params.defense_wide_width else self.params.defense_narrow_slots):
                break
        return self.rank(game, selected)

    def minimax(self, game, depth, alpha=-INF, beta=INF, path=()):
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
            static_value, move, child = record
            if child is self.deferred_marker:
                child = record[2] = self.transition(game, move, count_node=False)
                self.materialized_children += 1
            if child is None:
                candidate = static_value
            else:
                cost = self.transition_cost(game, child) * (1 if maximizing else -1)
                candidate = self.minimax(child, depth - 1, alpha + cost, beta + cost,
                                         path if self.full_width else path + (key,)) - cost
            if best_move is None or (candidate > value if maximizing else candidate < value):
                best_move = move
            value = max(value, candidate) if maximizing else min(value, candidate)
            if maximizing:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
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

    def root_value(self, worlds, children, depth, best=-INF, *, sample_values=None, scout=False):
        """Share the incumbent across roots without pruning review scores.

        For multiple worlds, transform the incumbent to the same bounded
        utility used by aggregation. Unsearched worlds optimistically contribute
        +1. A root that cannot beat the incumbent needs only an upper bound.
        A winning terminal incumbent requires every sample of a competing root
        to win. Other terminal-only windows retain their exact score scale.
        A small margin keeps floating-point ties on the exact path.
        """
        self.root_was_pruned = False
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
                value = self.minimax(child, depth - 1, alpha=alpha, beta=beta) - charge
                # A fail-low is an upper bound. Other samples optimistically
                # contribute +1 until the exact pass resolves their values.
                # Leave close calls to that pass so all ranking ties survive.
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
        values = [] if sample_values is None else sample_values
        signal = 0.0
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
            value = self.minimax(child, depth - 1, alpha=alpha + charge, path=path) - charge
            if alpha != -INF and value <= alpha:
                self.root_cutoffs += 1
                self.root_samples_skipped += count - index - 1
                self.root_was_pruned = True
                return best
            values.append(value)
            if bounded:
                signal += 1.0 if value >= threshold else -1.0 if value <= -threshold else math.tanh(value / scale)
        return _combine_world_values(values, self.params)


def _explain(view, move, params=DEFAULT_AI_PARAMS):
    player = view["players"][view["current_player"]]
    opponent = view["players"][1 - view["current_player"]]
    market = [c for level in ("1", "2", "3") for c in view["market"][level]]
    owned = tuple(player["bonuses"][c] for c in COLORS)
    action = move["action"]
    card = CARDS.get(move.get("card_id"))
    returned = "、".join(f"{COLOR_NAMES[c]}×{n}" for c, n in move.get("return_tokens", {}).items() if n)
    reserve_return = f"，同时归还{returned}" if action == "reserve" and returned else ""
    if action in ("buy", "reserve") and card:
        verb = "购入" if action == "buy" else "预留"
        text = f"{verb}{card['level']}级{COLOR_NAMES[card['bonus']]}卡（{card['points']}分）{reserve_return}"
        other_cost = {c: max(0, card["cost"][c] - opponent["bonuses"][c]) for c in COLORS}
        shortage = sum(max(0, other_cost[c] - opponent["tokens"][c]) for c in COLORS)
        if any(c["id"] == card["id"] for c in market) and shortage <= opponent["tokens"]["gold"]:
            return text + "，抢先移走对手当前可以买到的卡牌。"
        if any(player["bonuses"][card["bonus"]] < n["requirements"][card["bonus"]] for n in view["nobles"]):
            return text + "，推进贵族所需的颜色加成。"
        return text + ("，提高声望并保留后续购买效率。" if action == "buy" else "，锁定目标并获取可用黄金。")
    if action == "take":
        targets = sorted(market + [c for c in player["reserved"] if not c.get("hidden")], key=lambda c: (_eta(player, c["id"], view["bank"], owned, params), -c["points"]))
        gems = "、".join(f"{COLOR_NAMES[c]}×{n}" for c, n in move["tokens"].items())
        available_count = sum(view["bank"][c] > 0 for c in COLORS)
        take = f"普通宝石仅剩 {available_count} 种颜色，拿取{gems}" if available_count < 3 else f"拿取{gems}"
        if move.get("return_tokens"):
            returned = "、".join(f"{COLOR_NAMES[c]}×{n}" for c, n in move["return_tokens"].items())
            take += f"，同时归还{returned}，按换币后的完整局面评估"
        if targets:
            target = next((c for c in targets if any(c["cost"][color] > player["bonuses"][color] + player["tokens"][color] for color in move["tokens"])), targets[0])
            return f"{take}，补充{target['level']}级{COLOR_NAMES[target['bonus']]}卡所需资源，同时考虑对手的资源缺口。"
        return f"{take}，保留后续购买选择。"
    if action == "reserve":
        return f"从{move['level']}级牌堆盲抽预留，并获取可用黄金{reserve_return}。"
    if action == "return_tokens":
        return "归还超额宝石，优先保留近期购牌需要的颜色与黄金。"
    if action == "choose_noble":
        return "选择贵族来访，并减少对手可争夺的贵族机会。"
    return "当前没有合法行动，跳过回合。"


class _PositionSession:
    """Prepared roots and caches that can survive deferred search requests."""
    def __init__(self, view, level="strong", *, time_limit=None, max_nodes=None, seed=None, cancelled=None, all_roots=False, root_cards=None, recent_positions=None, required_action=None, params=None):
        settings = level_settings(level, params)
        params = normalize_params(params)
        max_nodes = params.max_nodes if max_nodes is None else max_nodes
        seed = params.sampling_seed if seed is None else seed
        if view["phase"] == "finished":
            raise RuleError("对局已经结束。")
        if view["viewer"] != view["current_player"]:
            raise ValueError("AI 必须使用当前行动玩家自己的视角。")
        started = perf_counter()
        search = Search(view["current_player"], settings, settings["seconds"] if time_limit is None else max(0.01, time_limit), max_nodes, cancelled, recent_positions, params=params)
        search.root_pruning = not all_roots
        rng = random.Random(_public_seed(view) if seed is None else seed)
        worlds = [sample_position(view, rng) for _ in range(settings["worlds"])]
        moves = search.candidates(worlds[0])
        search.configure_workload(len(moves), worlds[0])
        if root_cards is not None:
            moves = [move for move in moves if "card_id" not in move or move["card_id"] in root_cards]
        if required_action is not None:
            key = _move_key(worlds[0], required_action)
            if not any(_move_key(worlds[0], move) == key for move in moves):
                moves = list(moves) + [required_action]
        if not moves:
            raise RuleError("当前没有可执行的 AI 行动。")
        candidate_count = len(moves)
        moves = root_moves(search, worlds, moves, all_roots, view["phase"], _exchange_key)
        # This complete one-turn comparison is the final result for depth one.
        # Deeper modes reuse its children; explicit diagnostic budgets can also
        # fall back to it instead of returning an arbitrary first move.
        records = []
        for move in moves:
            if cancelled is not None and cancelled():
                raise SearchStopped()
            children = [search.transition(world, move) for world in worlds]
            value = _combine_world_values([search.score_after(world, child, tactical=True) for world, child in zip(worlds, children)], params)
            records.append((value, move, children))
        records = search.rank(worlds[0], records, worlds=worlds)
        root_count = len(records)
        roots = records
        best_value, best_move, _ = records[0]
        immediate_win = not all_roots and settings["depth"] > 1 and all(search.frontier_value(child) >= params.terminal_threshold for child in records[0][2])
        deep = settings["depth"] > 1 and (view["phase"] == "action" or search.full_width) and (all_roots or not immediate_win)
        if deep:
            roots = records
            if not all_roots:
                roots, seen = [], set()
                for record in records:
                    key = tuple(_search_key(child) for child in record[2])
                    if key not in seen:
                        roots.append(record)
                        seen.add(key)
                roots = search.retain_defenses(worlds[0], roots, settings["roots"])
            root_count = len(roots)
        self.view = view
        self.settings = settings
        self.params = params
        self.max_nodes = max_nodes
        self.started = started
        self.search = search
        self.worlds = worlds
        self.moves = moves
        self.candidate_count = candidate_count
        self.records = records
        self.roots = roots
        self.deep = deep
        self.all_roots = all_roots
        self.cancelled = cancelled
        self.root_keys = None
        self.result = None
        self.reusable = False
        self.resumes = 0

    def run(self):
        if self.result is not None:
            decision, records, worlds = self.result
            stats = decision.stats.copy()
            stats["search_resumes"] = self.resumes
            return Decision(deepcopy(decision.action), decision.explanation, stats), records, worlds
        view = self.view
        settings = self.settings
        params = self.params
        max_nodes = self.max_nodes
        started = self.started
        search = self.search
        worlds = self.worlds
        moves = self.moves
        records = self.records
        roots = self.roots
        all_roots = self.all_roots
        cancelled = self.cancelled
        root_count = len(roots)
        best_value, best_move, _ = records[0]
        parallel_stats = {}
        if self.deep:
            try:
                depths = [settings["depth"]] if search.full_width else range(2, settings["depth"] + 1)
                for depth in depths:
                    if should_parallel(search, depth, len(worlds), len(roots), view):
                        try:
                            if self.root_keys is None:
                                self.root_keys = [[(_search_key(child_list[i]), search.transition_cost(world, child_list[i]))
                                              for _, _, child_list in roots]
                                             for i, world in enumerate(worlds)]
                            root_keys = self.root_keys
                            parallel = run_worlds(worlds, [move for _, move, _ in roots], search, depth, __file__, apply_action, root_keys)
                        except (WorkerError, OSError, ValueError, KeyError, TypeError):
                            # Unsupported process creation or a worker failure may
                            # cost time, but cannot change the decision or publish
                            # incomplete scores. Continue with the serial search.
                            search.check()
                            parallel_stats = {"parallel_fallback": True}
                        else:
                            results = [(parallel["root_values"][index] if "root_values" in parallel else
                                        _combine_world_values([values[index] for values in parallel["values"]], params), move, children)
                                       for index, (_, move, children) in enumerate(roots)]
                            if "root_exact" in parallel:
                                results = [record for record, exact in zip(results, parallel["root_exact"]) if exact]
                            results = search.rank(worlds[0], results, worlds=worlds)
                            best_value, best_move, _ = results[0]
                            parallel_stats = {key: count + parallel["counters"][key]
                                              for key, count in counters(search).items()}
                            parallel_stats.update(parallel_workers=parallel["workers"], worker_cpu_ms=parallel["cpu_ms"],
                                                  parallel_tasks=parallel["tasks"], merged_roots=parallel["merged_roots"],
                                                  worker_tasks=parallel["worker_tasks"])
                            if "worker_params_ids" in parallel:
                                parallel_stats["worker_params_ids"] = parallel["worker_params_ids"]
                            for key in ("parallel_transport", "parallel_mode", "logical_cores", "parallel_target_workers", "worker_cache_reuses", "worker_root_hits", "parallel_payload_bytes", "worker_memory_bytes", "search_slices", "max_slice_ms"):
                                if key in parallel:
                                    parallel_stats[key] = parallel[key]
                            if all_roots:
                                records = results
                            search.depth = depth
                            break
                    results = []
                    best_in_layer = -INF
                    for _, move, children in roots:
                        search.check()
                        # Fail-low roots only supply bounds. Keep them strictly
                        # below the incumbent; genuine ties use the margin in
                        # root_value() and remain eligible for potential ranking.
                        incumbent = best_in_layer if not all_roots else -INF
                        value = search.root_value(worlds, children, depth, incumbent,
                                                  scout=not all_roots and not search.compact_caches)
                        pruned = search.root_was_pruned
                        if pruned:
                            value = best_in_layer - 1e-7
                        results.append((value, move, children))
                        if not pruned:
                            best_in_layer = max(best_in_layer, value)
                    results = search.rank(worlds[0], results, worlds=worlds)
                    best_value, best_move, _ = results[0]
                    roots = results
                    if all_roots:
                        records = results
                    search.depth = depth
            except SearchStopped:
                if cancelled is not None and cancelled():
                    raise
        decision = Decision(best_move, _explain(view, best_move, params), _merge_maps({'params_id': params.fingerprint, 'nodes': search.nodes, 'depth': search.depth, 'samples': len(worlds), 'root_candidates': root_count, 'candidate_actions': len(moves), 'full_width': search.full_width, 'depth_limit': settings['depth'], 'budget_seconds': settings['seconds'], 'elapsed_ms': round((perf_counter() - started) * 1000), 'value': round(best_value, 2), 'child_cache_hits': search.child_cache_hits, 'cached_positions': len(search.children_cache), 'cutoffs': search.cutoffs, 'root_cutoffs': search.root_cutoffs, 'root_samples_skipped': search.root_samples_skipped, 'tactical_probes': search.tactical_probes, 'transposition_hits': search.transposition_hits, 'transposition_cutoffs': search.transposition_cutoffs, 'cached_values': len(search.transpositions), 'lazy_children': search.lazy_children, 'direct_leaf_nodes': search.direct_leaf_nodes, 'deduplicated_moves': search.deduplicated_moves, 'deferred_children': search.deferred_children, 'materialized_children': search.materialized_children, 'merged_exchanges': search.merged_exchanges, 'probed_children': search.probed_children, 'probe_cutoffs': search.probe_cutoffs, 'parallel_workers': 1, 'worker_cpu_ms': 0.0, 'parallel_fallback': False}, parallel_stats))
        decision.stats["candidate_actions"] = self.candidate_count
        decision.stats["public_frontier_hits"] = parallel_stats.get("public_frontier_hits", search.public_frontier_hits)
        decision.stats["leaf_context_hits"] = parallel_stats.get("leaf_context_hits", search.leaf_context_hits)
        for name in ("root_scouts", "root_scout_cutoffs", "root_scout_researches"):
            decision.stats[name] = parallel_stats.get(name, getattr(search, name))
        if self.reusable:
            decision.stats.update(search_preparations=1, search_resumes=self.resumes)
            saved = Decision(deepcopy(decision.action), decision.explanation, decision.stats.copy())
            self.result = (saved, records, worlds)
        return decision, records, worlds


def _search_position(view, level="strong", *, time_limit=None, max_nodes=None, seed=None, cancelled=None, all_roots=False, root_cards=None, recent_positions=None, required_action=None, params=None):
    signature = (view, level, time_limit, max_nodes, seed, all_roots, root_cards,
                 recent_positions, required_action, normalize_params(params).fingerprint)
    context = position_context(signature, lambda: _PositionSession(
        view, level, time_limit=time_limit, max_nodes=max_nodes, seed=seed, cancelled=cancelled,
        all_roots=all_roots, root_cards=root_cards, recent_positions=recent_positions,
        required_action=required_action, params=params))
    return context.run()


def choose_action(view, level="strong", *, time_limit=None, max_nodes=None, seed=None, cancelled=None, recent_positions=None, params=None):
    return _search_position(view, level, time_limit=time_limit, max_nodes=max_nodes, seed=seed, cancelled=cancelled, recent_positions=recent_positions, params=params)[0]


def _card_potential(game, owner, card_id, params=DEFAULT_AI_PARAMS):
    """A target's strategic utility per collection distance, not a legal move score."""
    player = game["players"][owner]
    owned, points = _player_stats(player)
    other_owned, other_points = _player_stats(game["players"][1 - owner])
    visible = tuple(OrderedDict.fromkeys([c for level in ("1", "2", "3") for c in game["market"][level]] + player["reserved"] + [card_id]))
    _, features = _strategic_features(owned, points, other_owned, other_points, visible, tuple(game["nobles"]), params)
    utility = next(utility for candidate, utility, _ in features if candidate == card_id)
    return utility / _eta(player, card_id, game["bank"], owned, params) ** params.target_eta_power


def _analysis_belief(view, *, public_only=False):
    """Use the actor's knowledge, or common public knowledge for an observer."""
    belief = deepcopy(view)
    if public_only or view["viewer"] != view["current_player"]:
        for player in belief["players"]:
            public = {card["id"] for card in player.get("public_reserved", [])}
            player["reserved"] = [card if card.get("id") in public else {"hidden": True, "level": card["level"]}
                                  for card in player["reserved"]]
    belief["viewer"] = view["current_player"]
    return belief


def score_win_rate(score, actor, params=None, *, winners=None):
    """Convert a single action score for comparison with older calibration runs."""
    policy = normalize_params(params)
    if winners is not None:
        return {"method": "terminal", "probabilities": [float(winners == [0]), float(winners == [1]), float(len(winners) == 2)],
                "actor": actor, "score": None}
    signal = math.tanh(score / policy.world_value_scale)
    advantage = policy.win_rate_advantage_weight * signal + policy.win_rate_score_bias
    margin = policy.win_rate_draw_margin

    probabilities = _outcome_probabilities(advantage, margin)
    if actor == 1:
        probabilities[0], probabilities[1] = probabilities[1], probabilities[0]
    return {"method": "score_conversion", "probabilities": probabilities,
            "actor": actor,
            "score": score, "signal": signal, "params_id": policy.fingerprint,
            "calibration_depth": 2}


def _logistic(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1 + exponential)


def _outcome_probabilities(advantage, margin):
    first = _logistic(advantage - margin)
    second = _logistic(-advantage - margin)
    return [first, second, max(0.0, 1 - (first + second)) if margin else 0.0]


def public_seat_scores(view, policies, *, cancelled=None):
    """Evaluate the same public board for both seats using shared samples."""
    belief = _analysis_belief(view, public_only=True)
    has_hidden = any(card.get("hidden") for player in belief["players"] for card in player["reserved"])
    # Without hidden reservations, deck order cannot affect this board score.
    if has_hidden:
        count = policies[0].levels.standard.worlds
        rng = random.Random(_public_seed(belief))
        worlds = (sample_position(belief, rng) for _ in range(count))
    else:
        count = 1
        players = [{"tokens": p["tokens"], "cards": [card["id"] for card in p["cards"]],
                    "reserved": [card["id"] for card in p["reserved"]], "nobles": p["nobles"]}
                   for p in belief["players"]]
        worlds = ({"players": players, "bank": belief["bank"],
                   "market": {tier: [card["id"] for card in row] for tier, row in belief["market"].items()},
                   "nobles": [n["id"] for n in belief["nobles"]]},)
    totals = [0.0, 0.0]
    for world in worlds:
        if cancelled is not None and cancelled():
            raise SearchStopped()
        for seat, policy in enumerate(policies):
            own = _player_value(world, seat, policy)
            other = _player_value(world, 1 - seat, policy)
            totals[seat] += own - policy.opponent_value_weight * other
    scores = [value / count for value in totals]
    signal = (math.tanh(scores[0] / policies[0].world_value_scale)
              - math.tanh(scores[1] / policies[1].world_value_scale)) / 2
    return scores, signal, count


def _public_last_round_winners(view, *, cancelled=None):
    """Solve a known final reply or a finishing purchase across every refill."""
    actor = view["current_player"]
    if view["phase"] != "action" or (not view["final_round"] and view["players"][actor]["score"] < 7):
        return None
    belief = _analysis_belief(view, public_only=True)
    game = sample_position(belief, random.Random(0))
    search = Search(0, LEVELS["fast"], None, cancelled=cancelled)
    if actor == 1 and game["final_round"]:
        value = search._last_reply_value(game)
        return [0] if value > 0 else [1] if value < 0 else [0, 1]

    for card, points in search._buy_scores(game, legal_actions(game)["buy"]):
        if points < 15:
            continue
        move = dict(action="buy", player_id=actor, card_id=card)
        for plan in search.complete_moves(game, move):
            search.check()
            after = search.transition(game, plan)
            if after["phase"] == "finished":
                if after["winners"] == [actor]:
                    return [actor]
                continue
            # Payments and noble choices are fixed by the plan. Only the new
            # card can change the final reply. Include every possible top.
            tier = str(CARDS[card]["level"])
            row = game["market"][tier]
            deck = game["decks"][tier]
            if card not in row or not deck:
                if search._last_reply_value(after) > 0:
                    return [0]
                continue
            index = row.index(card)
            replacement = after["market"][tier]
            reply = dict(after, market=after["market"].copy())
            for top in deck:
                search.check()
                reply["market"][tier] = replacement[:index] + [top] + replacement[index + 1:]
                if search._last_reply_value(reply) <= 0:
                    break
            else:
                return [0]
    return None


def symmetric_win_rate(view, policies, *, cancelled=None, search_stats=None):
    if view["phase"] == "finished":
        return score_win_rate(None, view["current_player"], winners=view["winners"])
    public_hands = all(len(p["reserved"]) == len(p.get("public_reserved", ())) for p in view["players"])
    if public_hands:
        winners = _public_last_round_winners(view, cancelled=cancelled)
        if winners is not None:
            result = score_win_rate(None, view["current_player"], winners=winners)
            return dict(result, method="forced_result", information_scope="public")

    scores, signal, samples = public_seat_scores(view, policies, cancelled=cancelled)
    # The first profile supplies the shared coefficients in first-seat order.
    calibration = policies[0]
    method = "symmetric_score_conversion"
    if (public_hands and search_stats and search_stats.get("full_width") and search_stats["samples"] > 1
            and search_stats["depth"] == search_stats["depth_limit"]):
        actor = view["current_player"]
        policy = policies[actor]
        threshold = policy.terminal_threshold
        # Only use the terminal scale when it is outside the entire range
        # of mixed sample outcomes. A sampled result remains an estimate.
        if threshold > policy.world_value_scale * math.atanh(0.999999) and abs(search_stats["value"]) >= threshold:
            signal = 1.0 if (search_stats["value"] > 0) == (actor == 0) else -1.0
            method = "sampled_endgame"
            samples = search_stats["samples"]
    advantage = calibration.win_rate_advantage_weight * signal + calibration.win_rate_score_bias
    return {"method": method, "information_scope": "public",
            "probabilities": _outcome_probabilities(advantage, calibration.win_rate_draw_margin),
            "scores": scores, "signal": signal, "samples": samples, "calibration_depth": 2}


def analyze_position(view, level=ANALYSIS_LEVEL, *, time_limit=None, max_nodes=None, seed=None, cancelled=None, recent_positions=None, actual_operation=None, params=None, player_policies=None):
    """Rate visible targets and blind-draw expectations at the requested level.

    The observer's hidden cards are never disclosed. When the observer is not
    the actor, use common public knowledge, sampling both private hands. Unknown
    root-hand purchases cannot be identified, so only known root cards are
    compared as concrete actions; hidden reservations get expected potentials.
    """
    settings = level_settings(level, params)
    policy = normalize_params(params)
    started = perf_counter()
    actor, observer = view["current_player"], view["viewer"]
    result = {"actor": actor, "viewer": observer, "level": level,
              "params": policy.to_dict(),
              "information_scope": "actor" if observer == actor else "public", "search_scope": "all_actions",
              "budget_seconds": settings["seconds"], "depth_limit": settings["depth"],
              "status": "finished" if view["phase"] == "finished" else "ready",
              "cards": {}, "decks": {}, "hidden_reserved": [], "actions": [],
              "take_options": [], "actual_operation": None,
              "recommendation": None, "stats": {"params_id": policy.fingerprint, "depth": 0, "nodes": 0, "samples": 0, "elapsed_ms": 0}}
    policies = player_params(policy if player_policies is None else player_policies)
    if view["phase"] == "finished":
        result["win_rate"] = symmetric_win_rate(view, policies)
        return result
    belief = _analysis_belief(view)
    root_cards = {card["id"] for level in ("1", "2", "3") for card in belief["market"][level]}
    root_cards.update(card["id"] for card in belief["players"][actor]["reserved"] if not card.get("hidden"))
    root_cards.update(card["id"] for card in belief["players"][actor].get("public_reserved", []))
    required_action = None
    if actual_operation is not None:
        command = deepcopy(actual_operation["action"])
        followups = deepcopy(actual_operation["followups"])
        actual = {"step": actual_operation["step"], "through_step": actual_operation["through_step"],
                  "action": command, "followups": followups, "status": "pending", "score": None,
                  "depth": None, "expected": command["action"] == "reserve" and "level" in command,
                  "evaluation_source": "reanalysis", "decision": deepcopy(actual_operation.get("decision"))}
        result["actual_operation"] = actual
        if actual["decision"] is not None and observer != actor and any(card_id is None for _, card_id in _reservation_slots(belief["players"][actor])):
            # The recorded estimate can depend on the actor's private hand.
            # Keep public search metadata, but do not expose that private value.
            actual["decision"].update(score=None, private=True)
        if "card_id" in command and command["card_id"] not in root_cards:
            # A later purchase reveals a private card, but cannot retroactively
            # make it known in this earlier position's sampled search.
            actual.update(action=None, followups=[], status="hidden")
        elif actual_operation["complete"]:
            if command["action"] in ("take", "reserve") and followups and followups[0]["action"] == "return_tokens":
                command["return_tokens"] = followups.pop(0)["tokens"]
                actual["followups"] = followups
            required_action = _merge_maps(command, {'followups': followups} if followups else {})
    try:
        decision, records, worlds = _search_position(belief, level, time_limit=time_limit, max_nodes=max_nodes,
                                                    seed=seed, cancelled=cancelled, all_roots=True, root_cards=root_cards,
                                                    recent_positions=recent_positions, required_action=required_action,
                                                    params=policy if params is not None else None)
        result["recommendation"] = {"action": {key: value for key, value in decision.action.items() if key != "followups"},
                                    "explanation": decision.explanation, "score": decision.stats["value"]}
        if decision.action.get("followups"):
            result["recommendation"]["followups"] = decision.action["followups"]
        result["stats"] = decision.stats
    except RuleError:
        # The actor may only be able to buy a private reserved card. Do not
        # invent an identifiable action for the observer's sampled hand.
        sampling_seed = policy.sampling_seed if seed is None else seed
        rng = random.Random(_public_seed(belief) if sampling_seed is None else sampling_seed)
        worlds = [sample_position(belief, rng) for _ in range(settings["worlds"])]
        records = []
        result["status"] = "limited"
        result["stats"]["samples"] = len(worlds)
        # The actor knows its own blind cards even when the observer does not.
        # Search each belief's legal choices, but publish only their aggregate
        # position value, never a sampled card identity or invented action.
        search = Search(actor, settings, settings["seconds"] if time_limit is None else max(0.01, time_limit),
                        policy.max_nodes if max_nodes is None else max_nodes, cancelled, recent_positions, params=policy)
        roots, values = [], []
        for world in worlds:
            if cancelled is not None and cancelled():
                raise SearchStopped()
            children = [search.transition(world, move) for move in search.candidates(world)]
            roots.append(children)
            values.append(max(search.score_after(world, child, tactical=True) for child in children))
        depth = 1
        if settings["depth"] > 1:
            try:
                deeper = [max(search.root_value([world], [child], settings["depth"]) for child in children)
                          for world, children in zip(worlds, roots)]
            except SearchStopped:
                if cancelled is not None and cancelled():
                    raise
            else:
                values, depth = deeper, settings["depth"]
        value = round(_combine_world_values(values, policy), 2)
        result["stats"].update(counters(search), depth=depth, value=value, full_width=search.full_width)
    search_stats = result["stats"] if result["recommendation"] is not None else None
    result["win_rate"] = symmetric_win_rate(view, policies, cancelled=cancelled, search_stats=search_stats)
    actions = [_merge_maps({'action': {key: value for (key, value) in move.items() if key != 'followups'}}, {'followups': deepcopy(move['followups'])} if move.get('followups') else {}, {'score': round(value, 2), 'depth': result['stats']['depth']})
               for value, move, _ in records]
    result["actions"] = actions
    if required_action is not None:
        key = _move_key(worlds[0], required_action)
        actual_record = next((value for value, move, _ in records if _move_key(worlds[0], move) == key), None)
        if actual_record is not None:
            result["actual_operation"].update(status="scored", score=round(actual_record, 2), depth=result["stats"]["depth"])
    take_options = {}
    for item in actions:
        if item["action"]["action"] == "take":
            key = tuple(item["action"]["tokens"].get(c, 0) for c in COLORS)
            if key not in take_options or item["score"] > take_options[key]["score"]:
                take_options[key] = item
    result["take_options"] = sorted(take_options.values(), key=lambda item: item["score"], reverse=True)
    targets = {card["id"]: (actor, "market") for level in ("1", "2", "3") for card in view["market"][level]}
    for player in view["players"]:
        for card in list(player['reserved']) + list(player.get('public_reserved', [])):
            if not card.get("hidden"):
                targets[card["id"]] = (player["id"], "reserved")
    for card_id, (owner, location) in targets.items():
        choices = [item for item in actions if item["action"].get("card_id") == card_id]
        # Collapse alternative gold payments into the best score for each action.
        alternatives = {}
        for item in choices:
            kind = item["action"]["action"]
            if kind not in alternatives or item["score"] > alternatives[kind]["score"]:
                alternatives[kind] = item
        best = max(choices, key=lambda item: item["score"], default=None)
        potential = sum(_card_potential(world, owner, card_id, policy) for world in worlds) / len(worlds)
        result["cards"][card_id] = {
            "owner": owner, "location": location, "kind": "action" if best else "potential",
            "score": best["score"] if best else round(potential, 2), "potential": round(potential, 2),
            "best_action": best["action"]["action"] if best else None, "alternatives": alternatives,
        }
    for level in (1, 2, 3):
        option = next((item for item in actions if item["action"].get("level") == level), None)
        draws = [world["decks"][str(level)][-1] for world in worlds if world["decks"][str(level)]]
        potential = sum(_card_potential(world, actor, world["decks"][str(level)][-1], policy) for world in worlds if world["decks"][str(level)]) / len(draws) if draws else None
        result["decks"][str(level)] = _merge_maps({'available': option is not None, 'kind': 'action' if option else 'potential', 'score': option['score'] if option else round(potential, 2) if potential is not None else None, 'action': deepcopy(option['action']) if option else None}, {'followups': deepcopy(option['followups'])} if option and option.get('followups') else {}, {'samples': len(draws), 'expected': True})
    for player in view["players"]:
        if player["id"] == observer:
            continue
        public = {card["id"] for card in player.get("public_reserved", [])}
        for level in (1, 2, 3):
            count = sum(card["level"] == level for card in player["reserved"]) - sum(CARDS[c]["level"] == level for c in public)
            if count <= 0:
                continue
            potentials = [_card_potential(world, player["id"], card_id, policy) for world in worlds
                          for card_id in world["players"][player["id"]]["reserved"] if card_id not in public and CARDS[card_id]["level"] == level]
            result["hidden_reserved"].append({"player_id": player["id"], "level": level, "count": count,
                                               "score": round(sum(potentials) / len(potentials), 2), "expected": True})
    result["stats"]["elapsed_ms"] = round((perf_counter() - started) * 1000)
    return result
