"""Immutable, serializable AI policy parameters; no game rules live here."""

import math

from ..compat import (
    Mapping,
    asdict,
    dataclass,
    field,
    fields,
    hashlib,
    json,
    set_attribute,
)
from ..compat import merge_maps as _merge_maps

WIN_RATE_FIELDS = ("win_rate_advantage_weight", "win_rate_score_bias", "win_rate_draw_margin")


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class SearchLevel:
    __annotations__ = {'seconds': object, 'worlds': int, 'beam': object, 'roots': object, 'depth': int}
    _record_fields = ('seconds', 'worlds', 'beam', 'roots', 'depth')
    seconds = None
    worlds = 3
    beam = None
    roots = None
    depth = 3

    def __post_init__(self):
        for name in ("worlds", "depth", "beam", "roots"):
            value = getattr(self, name)
            if value is None and name in ("beam", "roots"):
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"levels.{name} 必须是正整数。")
        if self.seconds is not None:
            if not _finite_number(self.seconds) or self.seconds <= 0:
                raise ValueError("levels.seconds 必须是正有限数或 null。")
            set_attribute(self, "seconds", float(self.seconds))


@dataclass(frozen=True)
class AILevels:
    __annotations__ = {'fast': SearchLevel, 'standard': SearchLevel, 'strong': SearchLevel, 'extreme': SearchLevel}
    _record_fields = ('fast', 'standard', 'strong', 'extreme')
    fast = SearchLevel(worlds=1, depth=1)
    standard = SearchLevel(worlds=2, depth=2)
    strong = SearchLevel(worlds=3, depth=3)
    extreme = SearchLevel(worlds=3, depth=4)

    def __post_init__(self):
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, Mapping):
                defaults = asdict(item.default)
                _known_fields(value, defaults, f"levels.{item.name}")
                value = SearchLevel(**_merge_maps(defaults, value))
                set_attribute(self, item.name, value)
            if not isinstance(value, SearchLevel):
                raise ValueError(f"levels.{item.name} 必须是搜索配置对象。")

    def to_dict(self):
        return asdict(self)


def _known_fields(value, allowed, prefix="params"):
    unknown = set(value) - set(allowed)
    if unknown:
        unknown_names = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"{prefix} 包含未知参数：{unknown_names}。")


@dataclass(frozen=True)
class AIParams:
    # Search strength. None means no time / branch limit, as in the base AI.
    __annotations__ = {'levels': AILevels, 'sampling_seed': object, 'max_nodes': object, 'score_weight_base': float, 'score_weight_growth': float, 'score_weight_growth_cap': float, 'phase_scale_floor': float, 'phase_score_scale': float, 'discount_value': float, 'discount_decay': float, 'discount_count_cap': int, 'opponent_value_weight': float, 'color_base_value': float, 'color_demand_weight': float, 'color_noble_weight': float, 'color_redundancy_start': int, 'color_redundancy_decay': float, 'demand_cost_cap': int, 'demand_point_weight': float, 'noble_ahead_multiplier': float, 'noble_behind_multiplier': float, 'noble_progress_value': float, 'noble_progress_power': float, 'noble_distance_value': float, 'noble_distance_offset': float, 'noble_rank_weights': tuple, 'noble_purchase_progress': float, 'collection_rate_cap': float, 'eta_shortage_penalty': float, 'eta_capacity_penalty': float, 'target_eta_power': float, 'target_rank_weights': tuple, 'token_soft_cap': int, 'token_value': float, 'excess_token_value': float, 'gold_value': float, 'reserve_penalty_cap': float, 'reserve_penalty_base': float, 'reserve_penalty_eta': float, 'reserve_full_penalty': float, 'winning_threat_bonus': float, 'winning_threat_surplus': float, 'near_win_min_points': int, 'near_win_base_points': int, 'near_win_point_value': float, 'tactical_min_points': int, 'terminal_value': float, 'terminal_threshold': float, 'terminal_point_value': float, 'world_value_scale': float, 'win_rate_advantage_weight': float, 'win_rate_score_bias': float, 'win_rate_draw_margin': float, 'no_progress_penalty': float, 'repetition_penalty': float, 'path_cycle_penalty': float, 'recent_history_window': int, 'recent_position_limit': int, 'tie_action_order': tuple, 'ordering_token_offset': float, 'ordering_winning_buy': int, 'ordering_block_reserve': int, 'ordering_buy': int, 'ordering_take': int, 'ordering_reserve': int, 'ordering_other': int, 'killer_move_count': int, 'payment_color_candidates': int, 'defense_min_beam': int, 'defense_min_width': int, 'defense_max_eta': float, 'defense_wide_width': int, 'defense_wide_slots': int, 'defense_narrow_slots': int, '_hash': int, '_fingerprint': str}
    _record_fields = ('levels', 'sampling_seed', 'max_nodes', 'score_weight_base', 'score_weight_growth', 'score_weight_growth_cap', 'phase_scale_floor', 'phase_score_scale', 'discount_value', 'discount_decay', 'discount_count_cap', 'opponent_value_weight', 'color_base_value', 'color_demand_weight', 'color_noble_weight', 'color_redundancy_start', 'color_redundancy_decay', 'demand_cost_cap', 'demand_point_weight', 'noble_ahead_multiplier', 'noble_behind_multiplier', 'noble_progress_value', 'noble_progress_power', 'noble_distance_value', 'noble_distance_offset', 'noble_rank_weights', 'noble_purchase_progress', 'collection_rate_cap', 'eta_shortage_penalty', 'eta_capacity_penalty', 'target_eta_power', 'target_rank_weights', 'token_soft_cap', 'token_value', 'excess_token_value', 'gold_value', 'reserve_penalty_cap', 'reserve_penalty_base', 'reserve_penalty_eta', 'reserve_full_penalty', 'winning_threat_bonus', 'winning_threat_surplus', 'near_win_min_points', 'near_win_base_points', 'near_win_point_value', 'tactical_min_points', 'terminal_value', 'terminal_threshold', 'terminal_point_value', 'world_value_scale', 'win_rate_advantage_weight', 'win_rate_score_bias', 'win_rate_draw_margin', 'no_progress_penalty', 'repetition_penalty', 'path_cycle_penalty', 'recent_history_window', 'recent_position_limit', 'tie_action_order', 'ordering_token_offset', 'ordering_winning_buy', 'ordering_block_reserve', 'ordering_buy', 'ordering_take', 'ordering_reserve', 'ordering_other', 'killer_move_count', 'payment_color_candidates', 'defense_min_beam', 'defense_min_width', 'defense_max_eta', 'defense_wide_width', 'defense_wide_slots', 'defense_narrow_slots', '_hash', '_fingerprint')
    levels = AILevels()
    sampling_seed = None
    max_nodes = None

    # Point value and the diminishing long-term return of permanent discounts.
    score_weight_base = 9.5
    score_weight_growth = 0.27
    score_weight_growth_cap = 4.0
    phase_scale_floor = 0.28
    phase_score_scale = 22.0
    discount_value = 4.5
    discount_decay = 0.38
    discount_count_cap = 7
    opponent_value_weight = 1.0

    # The value of a particular bonus color in this market and noble layout.
    color_base_value = 3.8
    color_demand_weight = 1.8
    color_noble_weight = 3.0
    color_redundancy_start = 2
    color_redundancy_decay = 0.45
    demand_cost_cap = 3
    demand_point_weight = 0.12

    # Noble progress, competition and the marginal progress of a purchase.
    noble_ahead_multiplier = 1.0
    noble_behind_multiplier = 0.7
    noble_progress_value = 10.0
    noble_progress_power = 3.0
    noble_distance_value = 7.0
    noble_distance_offset = 1.0
    noble_rank_weights = (1.0, 0.35, 0.12)
    noble_purchase_progress = 1.2

    # Collection distance and the best future purchase targets.
    collection_rate_cap = 2.6
    eta_shortage_penalty = 0.8
    eta_capacity_penalty = 1.8
    target_eta_power = 1.4
    target_rank_weights = (0.45, 0.15, 0.05)

    # Resources and reservation opportunity cost.
    token_soft_cap = 3
    token_value = 0.38
    excess_token_value = 0.05
    gold_value = 1.25
    reserve_penalty_cap = 3.5
    reserve_penalty_base = 0.35
    reserve_penalty_eta = 0.38
    # Extra opportunity cost of a full hand; zero preserves older policies.
    reserve_full_penalty = 0.0

    # Near-term scoring threats (the actual 15-point rule is not configurable).
    winning_threat_bonus = 150.0
    winning_threat_surplus = 16.0
    near_win_min_points = 12
    near_win_base_points = 11
    near_win_point_value = 3.0
    tactical_min_points = 7

    # Terminal and multi-world utility scales.
    terminal_value = 100000.0
    terminal_threshold = 90000.0
    terminal_point_value = 30.0
    world_value_scale = 60.0

    # Replay-only ordinal logistic calibration, independent of move selection.
    win_rate_advantage_weight = 5.0
    win_rate_score_bias = 0.0
    win_rate_draw_margin = 0.01

    # Complete-action, public repetition and search-path cycle penalties.
    no_progress_penalty = 6.0
    repetition_penalty = 4.0
    path_cycle_penalty = 6.0
    recent_history_window = 24
    recent_position_limit = 12

    # Equal-value action preferences and cheap leaf ordering hints.
    tie_action_order = ('take', 'buy', 'reserve', 'pass', 'return_tokens', 'choose_noble')
    ordering_token_offset = 2.0
    ordering_winning_buy = 4
    ordering_block_reserve = 3
    ordering_buy = 2
    ordering_take = 1
    ordering_reserve = 0
    ordering_other = -1
    killer_move_count = 2

    # Diagnostic beam-search policies; full-width defaults retain every branch.
    payment_color_candidates = 2
    defense_min_beam = 5
    defense_min_width = 2
    defense_max_eta = 2.0
    defense_wide_width = 9
    defense_wide_slots = 2
    defense_narrow_slots = 1

    _hash = field(init=False, repr=False, compare=False)
    _fingerprint = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if isinstance(self.levels, Mapping):
            _known_fields(self.levels, {item.name: None for item in fields(AILevels)}, "levels")
            set_attribute(self, "levels", AILevels(**self.levels))
        if not isinstance(self.levels, AILevels):
            raise ValueError("levels 必须是 AILevels 或配置对象。")
        if self.sampling_seed is not None and type(self.sampling_seed) is not int:
            raise ValueError("sampling_seed 必须是整数或 null。")
        if self.max_nodes is not None and (type(self.max_nodes) is not int or self.max_nodes < 1):
            raise ValueError("max_nodes 必须是正整数或 null。")
        for item in fields(self):
            value = getattr(self, item.name, None)
            if item.type is float:
                if item.name == "win_rate_score_bias" and not _finite_number(value):
                    raise ValueError(f"{item.name} 必须是有限数。")
                if not _finite_number(value) or (value < 0 and item.name != "win_rate_score_bias"):
                    raise ValueError(f"{item.name} 必须是非负有限数。")
                set_attribute(self, item.name, float(value))
            elif item.type is int and not item.name.startswith("_"):
                if type(value) is not int or (not item.name.startswith("ordering_") and value < 0):
                    raise ValueError(f"{item.name} 必须是整数；非排序参数须非负。")
        for name in ("target_rank_weights", "noble_rank_weights"):
            value = getattr(self, name)
            if (not isinstance(value, (tuple, list)) or not value
                    or any(not _finite_number(n) or n < 0 for n in value)):
                raise ValueError(f"{name} 必须是非空的非负有限数列表。")
            set_attribute(self, name, tuple(float(n) for n in value))
        actions = ("take", "buy", "reserve", "pass", "return_tokens", "choose_noble")
        if (not isinstance(self.tie_action_order, (list, tuple))
                or len(self.tie_action_order) != len(actions)
                or any(not isinstance(action, str) for action in self.tie_action_order)
                or set(self.tie_action_order) != set(actions)):
            raise ValueError("tie_action_order 必须恰好包含全部六种行动，按优先顺序排列。")
        set_attribute(self, "tie_action_order", tuple(self.tie_action_order))
        for name in ("phase_score_scale", "noble_distance_offset", "world_value_scale", "win_rate_advantage_weight", "ordering_token_offset",
                     "recent_history_window", "recent_position_limit", "killer_move_count", "payment_color_candidates",
                     "defense_min_beam", "defense_min_width", "defense_wide_width", "defense_wide_slots", "defense_narrow_slots"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须大于零。")
        if not 0 <= self.phase_scale_floor <= 1:
            raise ValueError("phase_scale_floor 必须在 0 到 1 之间。")
        if not 1 <= self.collection_rate_cap <= 3:
            raise ValueError("collection_rate_cap 必须在 1 到 3 之间。")
        if not 0 < self.terminal_threshold < self.terminal_value:
            raise ValueError("terminal_value 必须大于 terminal_threshold，且两者均须大于零。")
        public = tuple(getattr(self, item.name) for item in fields(self) if not item.name.startswith("_"))
        set_attribute(self, "_hash", hash(public))
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        set_attribute(self, "_fingerprint", hashlib.sha256(encoded).hexdigest())

    def __hash__(self):
        # The policy is part of hot cache keys; do not rehash every coefficient.
        return self._hash

    @property
    def fingerprint(self):
        return self._fingerprint

    def to_dict(self):
        return {item.name: (self.levels.to_dict() if item.name == "levels" else
                            list(getattr(self, item.name)) if item.type is tuple else getattr(self, item.name))
                for item in fields(self) if not item.name.startswith("_")}

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping):
            raise ValueError("params 必须是配置对象。")
        _known_fields(value, {item.name: None for item in fields(cls) if not item.name.startswith("_")})
        return cls(**value)


DEFAULT_AI_PARAMS = AIParams()


def normalize_params(value=None):
    if value is None:
        return DEFAULT_AI_PARAMS
    return value if isinstance(value, AIParams) else AIParams.from_dict(value)


def player_params(value=None):
    """Accept one shared policy or two policies in first/second seat order."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError("ai_params 列表必须按先手、后手提供两份配置。")
        return tuple(normalize_params(item) for item in value)
    params = normalize_params(value)
    return params, params
