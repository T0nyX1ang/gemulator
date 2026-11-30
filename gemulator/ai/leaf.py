"""Evaluate generated complete frontier moves without constructing a game copy.

Remembered hints still use the rules engine. Noble visits, final rounds and
possible forcing purchases retain the ordinary transition/frontier path.
Strategic features and purchase distances use the shared evaluation helpers.
"""
from ..catalog import CARDS, COLORS, TOKEN_COLORS
from ..compat import compact_cache

_TOKEN_INDEX = {color: index for index, color in enumerate(TOKEN_COLORS)}


def prepared_value(search, holdings, other_holdings, market, reserved, nobles):
    """Bind the material once and memoize by exact resource bytes alone.

    Parameters belong to one search. Full material identities are retained;
    equal resource totals or hash collisions cannot merge different states.
    Distance buffers are shared across materials with the same discounts.
    """
    helpers = search.leaf_helpers
    _CARD_INDEX, _collection_rate = helpers["index"], helpers["rate"]
    _discount_table, _eta_estimate = helpers["costs"], helpers["eta"]
    _strategic_features, cache_key = helpers["features"], helpers["key"]
    full_reserve_cost = helpers["reserve_cost"]
    key = cache_key((holdings, other_holdings, market, reserved, nobles))
    if key in search.leaf_profiles:
        return search.leaf_profiles[key]
    params = search.params
    owned, points = holdings
    base, features = _strategic_features(owned, points, other_holdings[0], other_holdings[1], market + reserved, nobles, params)
    costs = _discount_table(owned)
    rows = tuple((_CARD_INDEX[card], utility, future, costs[_CARD_INDEX[card]]) for card, utility, future in features)
    fifo = getattr(search, "compact_caches", False)
    if fifo:
        distance_context = search.leaf_distances.setdefault(owned, [{}, [], 0])
        distances, distance_order = distance_context[:2]
    else:
        distances = search.leaf_distances.setdefault(owned, {})
    values = {}
    value_order, value_cursor = [], 0
    power, weights = params.target_eta_power, params.target_rank_weights
    token_cap, token_value, excess_value = params.token_soft_cap, params.token_value, params.excess_token_value
    gold_value = params.gold_value
    reserve_count = len(reserved)
    reserve_cap, reserve_base, reserve_eta = params.reserve_penalty_cap, params.reserve_penalty_base, params.reserve_penalty_eta
    full_penalty = params.reserve_full_penalty
    reserved_costs = tuple(row[3][0] for row in rows[-3:]) if reserve_count == 3 and full_penalty else ()
    win_bonus, win_surplus = params.winning_threat_bonus, params.winning_threat_surplus
    near_min, near_base, near_value = params.near_win_min_points, params.near_win_base_points, params.near_win_point_value
    token_values = getattr(search, "leaf_token_values", None)
    if token_values is None:
        token_values = tuple(min(token_cap, n) * token_value + max(0, n - token_cap) * excess_value for n in range(14))
        search.leaf_token_values = token_values

    def evaluate(tokens, bank):
        nonlocal value_cursor
        narrow = True
        try:
            resource = bytes(tokens + bank)
        except ValueError:
            resource = cache_key((tokens, bank))
            narrow = False
        if resource in values:
            return values[resource]
        if resource not in distances:
            if len(distances) >= 1024:
                if fifo:
                    cursor = distance_context[2]
                    del distances[distance_order[cursor]]
                    distance_order[cursor] = resource
                    distance_context[2] = (cursor + 1) % 1024
                    if distance_context[2] == 0:
                        compact_cache(distances)
                else:
                    distances.clear()
            elif fifo:
                distance_order.append(resource)
            distances[resource] = ([None] * len(CARDS), _collection_rate(bank, params))
        eta_values, rate = distances[resource]
        targets, etas = [], []
        best_future = points
        for index, utility, future, (cost, capacity) in rows:
            eta = eta_values[index]
            if eta is None:
                eta = eta_values[index] = _eta_estimate(cost, capacity, tokens, bank, params, rate)
            etas.append(eta)
            targets.append(utility / eta ** power)
            if eta == 1:
                best_future = max(best_future, future)
        targets.sort(reverse=True)
        value = base + sum(n * w for n, w in zip(targets, weights))
        if narrow and max(tokens[:5]) < len(token_values):
            token_score = 0
            token_score += token_values[tokens[0]]
            token_score += token_values[tokens[1]]
            token_score += token_values[tokens[2]]
            token_score += token_values[tokens[3]]
            token_score += token_values[tokens[4]]
            value += token_score
        else:
            value += sum(min(token_cap, n) * token_value + max(0, n - token_cap) * excess_value for n in tokens[:5])
        value += tokens[5] * gold_value
        value -= sum(min(reserve_cap, reserve_base + eta * reserve_eta) for eta in etas[-reserve_count:]) if reserve_count else 0
        if reserve_count == 3 and full_penalty:
            value -= full_reserve_cost(reserved_costs, tokens, min(etas[-3:]), full_penalty)
        if best_future >= 15:
            value += win_bonus + win_surplus * (best_future - 15)
        elif best_future >= near_min:
            value += (best_future - near_base) * near_value
        if len(values) >= 256:
            if fifo:
                del values[value_order[value_cursor]]
                value_order[value_cursor] = resource
                value_cursor = (value_cursor + 1) % 256
                if value_cursor == 0:
                    compact_cache(values)
            else:
                values.clear()
        elif fifo:
            value_order.append(resource)
        values[resource] = value
        return value

    if len(search.leaf_profiles) >= 1024:
        search.leaf_profiles.clear()
    search.leaf_profiles[key] = evaluate
    return evaluate


def direct_leaf(search, game, *, frontier=True):
    """Reuse fixed material while binding resources and sampled replacements.

    Quiet exchanges change resources while retaining cards and nobles. Only
    the first card of the affected deck can change a direct leaf; each binding
    retains its own resources, payments and tactical affordability checks.
    Sampled reserved identities and reservation visibility stay in the key.
    """
    if game["phase"] != "action" or game["final_round"]:
        return None
    if search.reuse_leaf_contexts:
        helpers = search.leaf_helpers
        public = tuple(tuple(player.get("public_reserved", ())) for player in game["players"])
        position = helpers["position"](game)
        material = (position[0], position[3:5], tuple(player[:3] for player in position[6]), public, frontier)
        key = helpers["key"](material)
        contexts = search.leaf_contexts
        if key in contexts:
            search.leaf_context_hits += 1
            context = contexts[key]
        else:
            context = _direct_context(search, game, frontier)
            limit = 128 if search.compact_caches else 512
            if len(contexts) >= limit:
                del contexts[search.leaf_context_order.popleft()]
                search.leaf_context_evictions += 1
                if search.compact_caches and search.leaf_context_evictions % limit == 0:
                    compact_cache(contexts)
            contexts[key] = context
            search.leaf_context_order.append(key)
    else:
        context = _direct_context(search, game, frontier)
    if context is None:
        return None
    return context(search, game)


def _direct_context(search, game, frontier):
    """Prepare material-dependent scoring without retaining resources or decks."""
    helpers = search.leaf_helpers
    _eligible_noble_count, _player_stats = helpers["eligible"], helpers["stats"]
    default_payment = helpers["payment"]
    if game["phase"] != "action" or game["final_round"]:
        return None
    actor = game["current_player"]
    holdings = tuple(_player_stats(player) for player in game["players"])
    params = search.params
    opponent_weight = params.opponent_value_weight
    no_progress_penalty, repetition_penalty = params.no_progress_penalty, params.repetition_penalty
    nobles = tuple(game["nobles"])
    if holdings[actor][1] >= 15 or _eligible_noble_count(holdings[actor][0], nobles):
        return None
    rows = tuple(tuple(game["market"][level]) for level in ("1", "2", "3"))
    reserved = tuple(tuple(player["reserved"]) for player in game["players"])
    threat_candidates = set()
    tactical = frontier and holdings[1 - actor][1] >= params.tactical_min_points
    other_turn = {"current_player": 1 - actor, "players": [
        {"cards": tuple(player["cards"]), "nobles": tuple(player["nobles"])} for player in game["players"]
    ], "nobles": nobles}
    if tactical:
        visible = tuple(card for row in rows for card in row)
        threat_candidates = {card for card, points in search._buy_scores(other_turn, visible + reserved[1 - actor]) if points >= 15}
    root, other = search.root, 1 - search.root
    sign = 1 if actor == root else -1
    history = [(key, count) for (next_actor, key), count in search.recent.items() if next_actor == 1 - actor]
    owned_cards = tuple(tuple(player["cards"]) for player in game["players"])
    public_reserved = tuple(tuple(player.get("public_reserved", ())) for player in game["players"])
    player_nobles = tuple(tuple(player["nobles"]) for player in game["players"])
    final_round = game["final_round"]
    drawn_threats = {}

    def prepare(active_search, kind, target, top, actor_player, other_player, threats):
        after_rows, after_reserved, after_holdings = rows, reserved, holdings
        payment = None
        after_cards, after_public = owned_cards, public_reserved
        if kind in ("buy", "reserve"):
            card = target if isinstance(target, str) else top
            if kind == "buy":
                bonus = CARDS[card]["bonus"]
                owned, points = holdings[actor]
                owned = tuple(value + int(color == bonus) for color, value in zip(COLORS, owned))
                points += CARDS[card]["points"]
                if points >= 15 or _eligible_noble_count(owned, nobles):
                    return None
                after_holdings = list(holdings)
                after_holdings[actor] = owned, points
                payment = default_payment(actor_player, card)
                after_cards = list(owned_cards)
                after_cards[actor] = owned_cards[actor] + (card,)
            if kind == "buy" and card in reserved[actor]:
                after_reserved = list(reserved)
                after_reserved[actor] = tuple(c for c in reserved[actor] if c != card)
                after_public = list(public_reserved)
                after_public[actor] = tuple(c for c in public_reserved[actor] if c != card)
            elif isinstance(target, str):
                level = CARDS[card]["level"] - 1
                row = list(rows[level])
                index = row.index(card)
                if top is not None:
                    row[index] = top
                else:
                    row.pop(index)
                after_rows = list(rows)
                after_rows[level] = tuple(row)
                after_rows = tuple(after_rows)
                if tactical and top is not None:
                    if top not in drawn_threats:
                        drawn_threats[top] = any(points >= 15 for _, points in active_search._buy_scores(other_turn, (top,)))
                    if drawn_threats[top] and default_payment(other_player, top)["gold"] <= other_player["tokens"]["gold"]:
                        return None
            if kind == "reserve":
                after_reserved = list(reserved)
                after_reserved[actor] = reserved[actor] + (card,)
                if isinstance(target, str):
                    after_public = list(public_reserved)
                    after_public[actor] = public_reserved[actor] + (card,)
        repeated = {}
        if history:
            fixed = tuple((after_cards[i], len(after_reserved[i]), after_public[i], player_nobles[i]) for i in (0, 1))
            for key, count in history:
                if (key[0] == final_round and key[1] == after_rows and key[2] == nobles
                        and all(a[1:] == b for a, b in zip(key[4], fixed))):
                    repeated[(key[3], key[4][0][0], key[4][1][0])] = count
        market = tuple(card for row in after_rows for card in row)
        if threats and (threats.intersection(market) or threats.intersection(after_reserved[1 - actor])):
            return None
        own_value = prepared_value(active_search, after_holdings[root], after_holdings[other], market, after_reserved[root], nobles)
        other_value = prepared_value(active_search, after_holdings[other], after_holdings[root], market, after_reserved[other], nobles)
        return own_value, other_value, payment, repeated

    def bind(active_search, board):
        # Short-lived per-world materials do not keep old evaluation profiles
        # alive after the searcher's bounded profile cache evicts them.
        materials = {}
        decks = board["decks"]
        held = tuple(tuple(player["tokens"][color] for color in TOKEN_COLORS) for player in board["players"])
        stock = tuple(board["bank"][color] for color in TOKEN_COLORS)
        actor_player, other_player = board["players"][actor], board["players"][1 - actor]
        threats = {card for card in threat_candidates
                   if default_payment(other_player, card)["gold"] <= other_player["tokens"]["gold"]}
        # One move cannot remove two market targets or a reserved threat.
        if threats and (threats.intersection(reserved[1 - actor]) or len(threats.intersection(visible)) >= 2):
            return None

        def evaluate(move):
            kind = move["action"]
            if kind not in ("take", "buy", "reserve") or move.get("followups"):
                return None
            target = move.get("card_id") or move.get("level")
            key = kind, target
            if key not in materials:
                top = None
                if kind == "reserve" or (kind == "buy" and target not in reserved[actor]):
                    level = CARDS[target]["level"] if isinstance(target, str) else target
                    deck = decks[str(level)]
                    top = deck[-1] if deck else None
                materials[key] = prepare(active_search, kind, target, top, actor_player, other_player, threats)
            material = materials[key]
            if material is None:
                return None
            own_value, other_value, payment, repeated = material
            tokens, bank = list(held[actor]), list(stock)
            if kind == "take":
                for color, count in move["tokens"].items():
                    index = _TOKEN_INDEX[color]
                    tokens[index] += count
                    bank[index] -= count
            elif kind == "reserve":
                gold = int(bank[5] > 0)
                tokens[5] += gold
                bank[5] -= gold
            else:
                for color, count in (move.get("payment") or payment).items():
                    index = _TOKEN_INDEX[color]
                    tokens[index] -= count
                    bank[index] += count
            for color, count in move.get("return_tokens", {}).items():
                index = _TOKEN_INDEX[color]
                tokens[index] -= count
                bank[index] += count
            tokens, bank = tuple(tokens), tuple(bank)
            players = (tokens, held[1]) if actor == 0 else (held[0], tokens)
            ordinary_bank = bank[:len(COLORS)]
            value = own_value(players[root], ordinary_bank) - opponent_weight * other_value(players[other], ordinary_bank)
            charge = no_progress_penalty * (kind == "take" and tokens == held[actor])
            if repeated:
                charge += repetition_penalty * repeated.get((bank, players[0], players[1]), 0)
            return value - sign * charge

        return evaluate

    return bind
