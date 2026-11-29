"""Dependency-free, seat-specific evolutionary policy training.

Training freezes the current champion as the same-depth opponent for each
generation. The initial policy and frozen depth-4 reference remain unchanged
for separate evaluation. Only completed real games determine fitness.
"""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import secrets
import shutil
import sys

from gemulator.ai.params import DEFAULT_AI_PARAMS, WIN_RATE_FIELDS, _finite_number, normalize_params, player_params
from .training_common import identity, read_json, write_json
from .training_matches import MatchBatch, TrainingStopped, game_spec

TRAINING_PROTOCOL = "seatwise_v6"
TRAINING_HYBRID_PROTOCOL = "seatwise_spsa_v7"
SCREENING_METHOD = "seatwise_composition"
HYBRID_SCREENING_METHOD = "independent_seats_with_behavior"
TRAINING_OPPONENT = "generation_champion"


@dataclass(frozen=True)
class TrainingConfig:
    depth: int = 2
    generations: int = 10
    population: int = 4
    screen_pairs: tuple = (1, 2)
    finalists: int = 1
    anchor_pairs: int = 2
    promotion_pairs: int = 32
    promotion_alpha: float = 0.10
    validation_pairs: int = 8
    test_pairs: int = 24
    mutations: int = 6
    sigma: float = 0.22
    sigma_min: float = 0.04
    sigma_max: float = 0.65
    max_turns: int = 300
    seed: int = None
    jobs: int = 1
    workers: int = 4
    confidence: float = 0.95
    optimizer: str = "evolution"
    spsa_fraction: float = 0.25
    spsa_probe_pairs: int = 4
    spsa_learning_rate: float = 0.03
    spsa_perturbation: float = 0.08
    behavior_samples: int = 4

    def __post_init__(self):
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "seed" and value is None:
                continue
            minimum = 0 if item.name == "behavior_samples" else 1
            if item.type is int and (type(value) is not int or (item.name != "seed" and value < minimum)):
                raise ValueError(f"{item.name} must be an integer; counts must be positive")
            if item.type is float and (not _finite_number(value) or (value < 0 if item.name == "spsa_fraction" else value <= 0)):
                raise ValueError(f"{item.name} must be a positive finite number")
        if self.optimizer not in ("evolution", "hybrid_spsa"):
            raise ValueError("optimizer must be evolution or hybrid_spsa")
        if not 0 <= self.spsa_fraction <= 1 or self.spsa_perturbation > 1:
            raise ValueError("SPSA fraction and perturbation cannot exceed 1")
        if self.optimizer == "hybrid_spsa" and (self.population < 4 or self.population % 2 or self.finalists > self.population // 2):
            raise ValueError("Hybrid population is a total even count >= 4; finalists cannot exceed candidates per seat")
        if self.depth not in (2, 3) or not 1 <= self.workers <= 8:
            raise ValueError("depth must be 2 or 3; workers must be in 1..8")
        if (not isinstance(self.screen_pairs, (list, tuple)) or not self.screen_pairs
                or any(type(n) is not int or n < 1 for n in self.screen_pairs)
                or any(a >= b for a, b in zip(self.screen_pairs, self.screen_pairs[1:]))):
            raise ValueError("screen_pairs must be strictly increasing positive counts")
        object.__setattr__(self, "screen_pairs", tuple(self.screen_pairs))
        if (self.finalists > self.population or not self.sigma_min <= self.sigma <= self.sigma_max
                or not 0 < self.confidence < 1 or not 0 < self.promotion_alpha < 1):
            raise ValueError("Invalid finalists, mutation scale, confidence, or promotion alpha")

    def to_dict(self):
        return {**asdict(self), "screen_pairs": list(self.screen_pairs)}

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or value.keys() - {item.name for item in fields(cls)}:
            raise ValueError("Unknown training configuration field")
        return cls(**value)


_FIXED_PROOF_FIELDS = ("terminal_value", "terminal_threshold", "terminal_point_value", "tactical_min_points")
_POSITIVE_INTEGER_GENES = ("discount_count_cap", "color_redundancy_start", "demand_cost_cap", "token_soft_cap")


@dataclass(frozen=True)
class Gene:
    path: str
    minimum: float
    maximum: float

    def __post_init__(self):
        if not isinstance(self.path, str):
            raise ValueError("Gene path must be a string")
        root = self.path.split(".")[0]
        if root in {"levels", "sampling_seed", "max_nodes", *_FIXED_PROOF_FIELDS} or root.startswith("_"):
            raise ValueError("Search budgets and terminal-proof settings are fixed during training")
        value = get_gene(DEFAULT_AI_PARAMS.to_dict(), self.path)
        if type(value) not in (int, float):
            raise ValueError("Only numeric strategy coefficients can evolve")
        if (any(not _finite_number(n) for n in (self.minimum, self.maximum)) or self.minimum >= self.maximum
                or (self.minimum < 0 and root != "win_rate_score_bias")):
            raise ValueError("Gene bounds must be nonnegative finite numbers in increasing order")
        if type(value) is int:
            if any(int(n) != n for n in (self.minimum, self.maximum)):
                raise ValueError("Integer strategy parameters require integer bounds")
            if self.path in _POSITIVE_INTEGER_GENES and self.minimum < 1:
                raise ValueError(f"{self.path} requires positive integer bounds")


def get_gene(data, path):
    try:
        parts = path.split(".")
        value = data[parts[0]]
        if len(parts) == 2:
            if not parts[1].isdigit() or str(int(parts[1])) != parts[1]:
                raise ValueError("Invalid vector coefficient index")
            value = value[int(parts[1])]
        elif len(parts) != 1:
            raise ValueError("Invalid gene path")
        return value
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid strategy parameter path: {path}") from exc


def set_gene(data, path, value):
    old = get_gene(data, path)
    value = int(round(value)) if type(old) is int else float(value)
    parts = path.split(".")
    if len(parts) == 1:
        data[parts[0]] = value
    else:
        data[parts[0]][int(parts[1])] = value


DEFAULT_SPACE = tuple(Gene(*row) for row in (
    ("score_weight_base", 2, 18), ("score_weight_growth", 0, 0.7), ("score_weight_growth_cap", 0, 8),
    ("phase_scale_floor", 0.08, 0.65), ("phase_score_scale", 10, 40),
    ("discount_value", 1, 12), ("discount_decay", 0.08, 1), ("opponent_value_weight", 0.65, 1.5),
    ("color_base_value", 1, 8), ("color_demand_weight", 0.4, 4), ("color_noble_weight", 0.5, 6),
    ("color_redundancy_decay", 0.1, 1.2), ("demand_point_weight", 0, 0.4),
    ("noble_behind_multiplier", 0.25, 1.2), ("noble_progress_value", 3, 25),
    ("noble_progress_power", 1, 5), ("noble_distance_value", 1, 18), ("noble_purchase_progress", 0.2, 4),
    ("noble_rank_weights.1", 0.05, 0.8), ("noble_rank_weights.2", 0, 0.4),
    ("collection_rate_cap", 1.5, 3), ("eta_shortage_penalty", 0.15, 2.5), ("eta_capacity_penalty", 0.4, 5),
    ("target_eta_power", 0.6, 2.5), ("target_rank_weights.0", 0.15, 0.9),
    ("target_rank_weights.1", 0.02, 0.5), ("target_rank_weights.2", 0, 0.2),
    ("token_value", 0.08, 1.5), ("excess_token_value", 0, 0.3), ("gold_value", 0.4, 4),
    ("reserve_penalty_base", 0, 1.5), ("reserve_penalty_eta", 0.05, 1.2), ("reserve_penalty_cap", 1, 8),
    ("winning_threat_bonus", 50, 450), ("winning_threat_surplus", 2, 35), ("near_win_point_value", 0.5, 10),
    ("world_value_scale", 20, 140), ("no_progress_penalty", 0, 24), ("repetition_penalty", 0, 20),
    ("discount_count_cap", 5, 10), ("color_redundancy_start", 1, 5),
    ("demand_cost_cap", 1, 5), ("token_soft_cap", 1, 4),
))


def deal_seeds(master, split, count, generation=0):
    # Distinct split residues guarantee that no training deal is a test deal.
    master = secrets.randbits(256) if master is None else master
    if type(master) is not int:
        raise ValueError("The seed must be an integer or None")
    domains = {"screen": 1, "anchor": 2, "validation": 3, "test": 4, "spsa": 5, "promotion": 6}
    code = domains[split]
    return [int(identity([master, split, generation, index]), 16) * 8 + code for index in range(count)]


def fixed_policy(value):
    data = normalize_params(value).to_dict()
    data.update(levels=DEFAULT_AI_PARAMS.levels.to_dict(), sampling_seed=None, max_nodes=None)
    data.update({name: getattr(DEFAULT_AI_PARAMS, name) for name in _FIXED_PROOF_FIELDS})
    return normalize_params(data).to_dict()


def model(params, origin):
    policies = [fixed_policy(policy) for policy in player_params(params)]
    return {"id": identity(policies), "params": policies, "origin": origin}


def mutate(parent, space, rng, sigma, count, mode):
    if mode not in ("shared", "first", "second", "independent"):
        raise ValueError("Unknown seat mutation mode")
    for _ in range(64):
        policies = deepcopy(parent["params"])
        chosen = rng.sample(list(space), min(count, len(space)))
        seats = (0,) if mode == "first" else (1,) if mode == "second" else (0, 1)
        for gene in chosen:
            if type(get_gene(policies[0], gene.path)) is int:
                low, high = int(gene.minimum), int(gene.maximum)
                # There are high-low alternatives after excluding the parent.
                # Reuse the sampled rank for shared mutations; every target
                # seat changes even when its starting integer differs.
                common_rank = rng.randrange(high - low)
                for seat in seats:
                    value = get_gene(policies[seat], gene.path)
                    if not low <= value <= high:
                        raise ValueError(f"Integer parent is outside mutation bounds: {gene.path}")
                    rank = rng.randrange(high - low) if mode == "independent" else common_rank
                    changed = low + rank
                    if changed >= value:
                        changed += 1
                    set_gene(policies[seat], gene.path, changed)
                continue
            common_noise = rng.gauss(0, sigma)
            for seat in seats:
                value = get_gene(policies[seat], gene.path)
                noise = common_noise if mode != "independent" else rng.gauss(0, sigma)
                offset = (gene.maximum - gene.minimum) * 0.01
                changed = (value + offset) * math.exp(max(-50, min(50, noise))) - offset
                set_gene(policies[seat], gene.path, max(gene.minimum, min(gene.maximum, changed)))
        try:
            child = model(policies, {"parent": parent["id"], "mode": mode, "genes": [gene.path for gene in chosen]})
        except ValueError:
            continue
        if child["id"] != parent["id"]:
            return child
    raise ValueError("No valid mutation could be produced; inspect the search space")


def summarize(games, confidence=0.95):
    seats = []
    for seat in (0, 1):
        requested = [game for game in games if game["candidate_seat"] == seat]
        complete = [game for game in requested if game["status"] == "finished"]
        wins = sum(game["winners"] == [seat] for game in complete)
        draws = sum(len(game["winners"]) == 2 for game in complete)
        n = len(complete)
        rate = (wins + 0.5 * draws) / n if n else 0.0
        # Hoeffding bounds for bounded match points, unioned across both tails
        # and both seats. Valid for an independently sampled, untouched split.
        radius = math.sqrt(math.log(4 / (1 - confidence)) / (2 * n)) if n else 1.0
        seats.append({"seat": seat, "requested": len(requested), "finished": n, "unfinished": len(requested) - n,
                      "wins": wins, "draws": draws, "losses": n - wins - draws,
                      "win_rate": wins / n if n else 0.0, "score_rate": rate,
                      "score_rate_interval": [max(0.0, rate - radius), min(1.0, rate + radius)],
                      "mean_margin": sum(game["scores"][seat] - game["scores"][1 - seat] for game in complete) / n if n else 0.0})
    eligible = all(seat["finished"] > 0 and not seat["unfinished"] for seat in seats)
    return {"seats": seats, "eligible": eligible, "finished": sum(s["finished"] for s in seats),
            "unfinished": sum(s["unfinished"] for s in seats),
            "mean_score_rate": sum(s["score_rate"] for s in seats) / 2,
            "worst_seat_score_rate": min(s["score_rate"] for s in seats),
            "mean_margin": sum(s["mean_margin"] for s in seats) / 2,
            "confidence": confidence, "interval_method": "Hoeffding; simultaneous across two seats"}


def fitness(summary):
    if not summary["eligible"]:
        return (-1.0, -1.0, -math.inf, -math.inf)
    return (summary["worst_seat_score_rate"], summary["mean_score_rate"],
            min(s["mean_margin"] for s in summary["seats"]), summary["mean_margin"])


_SOURCES = (
    'gemulator/__init__.py',
    'gemulator/catalog.py', 'gemulator/engine.py',
    'gemulator/ai/__init__.py', 'gemulator/ai/params.py', 'gemulator/ai/core.py',
    'gemulator/ai/keys.py', 'gemulator/ai/runtime.py', 'gemulator/ai/micro.py',
    'gemulator/storage.py', 'gemulator/compat/__init__.py',
    'gemulator/compat/_runtime.py', 'gemulator/compat/bounded_cache.py',
    'gemulator/compat/micro_stdlib.py', 'gemulator/compat/records.py',
    'gemulator/api.py',
    'gemulator/ai/parallel.py',
    'gemulator/ai/native.py', 'gemulator/ai/browser.py',
    'gemulator/ai/cooperative.py', 'gemulator/ai/leaf.py',
    'training/__init__.py', 'training/scripts/__init__.py',
    'training/scripts/train_ai.py', 'scripts/train_ai.py',
    'training/training.py', 'training/training_matches.py',
    'training/training_common.py', 'training/training_selection.py',
    'training/training_hybrid.py', 'training/training_spsa.py',
    'training/training_behavior.py', 'training/training_hybrid_report.py',
)


def initialize(run, config=None, initial=None, space=None):
    config = TrainingConfig() if config is None else config
    random_seed = config.seed is None
    if random_seed:
        config = replace(config, seed=secrets.randbits(256))
    space = DEFAULT_SPACE if space is None else tuple(space)
    # Calibration coefficients cannot affect game wins. Fit them against
    # outcome labels, rather than wasting strategy mutations on neutral genes.
    space = tuple(gene for gene in space if gene.path not in WIN_RATE_FIELDS)
    if not space or len({gene.path for gene in space}) != len(space):
        raise ValueError("A nonempty search space with unique parameter paths is required")
    first = model(initial, {"kind": "shared_initial" if not isinstance(initial, (list, tuple)) else "seat_initial"})
    for policy in first["params"]:
        for gene in space:
            if not gene.minimum <= get_gene(policy, gene.path) <= gene.maximum:
                raise ValueError(f"Initial parameter is outside mutation bounds: {gene.path}")
    run = Path(run).resolve()
    if run.exists() and any(run.iterdir()):
        raise ValueError("Run directory is not empty; use --resume or a new run directory")
    run.mkdir(parents=True, exist_ok=True)
    root, frozen = Path(__file__).resolve().parents[1], run / "frozen"
    hashes = {}
    for relative in _SOURCES:
        source, target = root / relative, frozen / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        hashes[relative] = hashlib.sha256(target.read_bytes()).hexdigest()
    source_id = identity(hashes)
    hybrid = config.optimizer == "hybrid_spsa"
    manifest = {"schema": 1, "source_id": source_id, "source_sha256": hashes,
                "created_at": datetime.now(timezone.utc).isoformat(), "config": config.to_dict(),
                "space": [asdict(gene) for gene in space], "initial": first,
                "reference": model(None, {"kind": "frozen_original_depth4"}), "reference_level": "extreme",
                "candidate_level": "standard" if config.depth == 2 else "strong",
                "training_mode": "self_play", "training_protocol": TRAINING_HYBRID_PROTOCOL if hybrid else TRAINING_PROTOCOL,
                "screening_method": HYBRID_SCREENING_METHOD if hybrid else SCREENING_METHOD,
                "training_opponent": TRAINING_OPPONENT,
                "sigma_update_basis": "champion_promotion",
                "seed_source": "system" if random_seed else "explicit"}
    state = {"schema": 1, "source_id": source_id, "generation": 0, "status": "initialized", "sigma": config.sigma,
             "champion": first, "history": [], "pending": None, "test_model_id": None}
    if hybrid:
        from .training_spsa import initial_state

        state["spsa"] = initial_state()
    write_json(run / "manifest.json", manifest)
    write_json(run / "checkpoint.json", state)
    export_model(run, manifest, state)
    return manifest, state


def load_run(run):
    run = Path(run).resolve()
    manifest, state = read_json(run / "manifest.json"), read_json(run / "checkpoint.json")
    if manifest["schema"] != 1 or state["schema"] != 1 or state["source_id"] != manifest["source_id"]:
        raise ValueError("Unsupported or mismatched training checkpoint")
    baseline = manifest.get("base_source_sha256", manifest["source_sha256"])
    if identity(baseline) != manifest["source_id"]:
        raise ValueError("Training source manifest changed")
    # Read-only compatibility for snapshots with previously recorded updates.
    # These are paths INSIDE each frozen run, not live import aliases.
    # Keep historical manifest keys readable alongside the current layout.
    repairable = {relative for relative in baseline if len(Path(relative).parts) == 2
                  and Path(relative).name in ("training.py", "training_common.py")}
    for elite in (relative for relative in baseline if len(Path(relative).parts) == 2
                  and Path(relative).name == "training_elite.py"):
        if any(entry.get("id") == "elite-archive-sigma-v1" and entry.get("files", {}).get(elite) == {
                "before": baseline.get(elite), "after": manifest["source_sha256"].get(elite)}
               for entry in manifest.get("maintenance", [])):
            repairable.add(elite)
    if baseline.keys() != manifest["source_sha256"].keys() or any(
            baseline[name] != actual and name not in repairable for name, actual in manifest["source_sha256"].items()):
        raise ValueError("Only recorded training maintenance may differ from the frozen baseline")
    for relative, expected in manifest["source_sha256"].items():
        if hashlib.sha256((run / "frozen" / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen training source changed: {relative}")
    return manifest, state


@contextmanager
def run_lock(run):
    with (Path(run) / "LOCK").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another trainer or evaluator owns this run") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if sys.platform == "win32":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def export_model(run, manifest, state):
    write_json(Path(run) / "best-params.json", state["champion"]["params"])
    write_json(Path(run) / "best.json", {"model_id": state["champion"]["id"], "generation": state["generation"],
                                         "level": manifest["candidate_level"], "source_id": manifest["source_id"],
                                         "ai_params": state["champion"]["params"], "held_out_test": state["test_model_id"]})


def _requests(manifest, candidate, opponents, seeds):
    requests = []
    for index, seed in enumerate(seeds):
        opponent, opponent_level = opponents[index % len(opponents)]
        for seat in (0, 1):
            players = [{"level": opponent_level, "params": opponent["params"][actor]} for actor in (0, 1)]
            players[seat] = {"level": manifest["candidate_level"], "params": candidate["params"][seat]}
            requests.append({"candidate_seat": seat,
                             "spec": game_spec(manifest["source_id"], seed, players, manifest["config"]["max_turns"])})
    return requests


def _evaluate(manifest, candidates, opponents, seeds, batch):
    requests, spans = [], []
    for candidate in candidates:
        rows = _requests(manifest, candidate, opponents, seeds)
        spans.append((candidate["id"], len(requests), len(requests) + len(rows)))
        requests.extend(rows)
    games = batch.evaluate(requests)
    return {model_id: {"summary": summarize(games[start:end], manifest["config"]["confidence"]),
                       "games": games[start:end]} for model_id, start, end in spans}


def _check_stop(run):
    if (Path(run) / "STOP").exists():
        raise TrainingStopped()


def train(run, *, generations=None, jobs=None, workers=None, batch_factory=MatchBatch, notify=lambda value: None):
    run = Path(run).resolve()
    with run_lock(run):
        manifest, state = load_run(run)
        if manifest.get("training_protocol") == TRAINING_HYBRID_PROTOCOL:
            from .training_hybrid import train_hybrid

            return train_hybrid(run, manifest, state, generations=generations, jobs=jobs, workers=workers,
                                batch_factory=batch_factory, notify=notify)
        if manifest.get("training_protocol") != TRAINING_PROTOCOL:
            raise ValueError("Resume earlier protocols through scripts.train_ai to use their frozen trainer")
        from .training_selection import train_evolution

        return train_evolution(run, manifest, state, generations=generations, jobs=jobs, workers=workers,
                               batch_factory=batch_factory, notify=notify)


def evaluate_run(run, split="validation", *, jobs=None, workers=None, batch_factory=MatchBatch):
    if split not in ("validation", "test"):
        raise ValueError("Only validation and untouched final test splits can be evaluated")
    run = Path(run).resolve()
    with run_lock(run):
        manifest, state = load_run(run)
        config = TrainingConfig.from_dict(manifest["config"])
        candidate = state["champion"]
        if state["pending"] is not None:
            raise ValueError("Finish or resume the pending generation before opening an evaluation split")
        if state["test_model_id"] not in (None, candidate["id"]):
            raise ValueError("This test split is already bound to a different model")
        report_path = run / "reports" / ("test.json" if split == "test" else f"validation-{candidate['id']}.json")
        if report_path.exists():
            return read_json(report_path)
        (run / "STOP").unlink(missing_ok=True)
        batch = batch_factory(run, manifest["source_id"], jobs=config.jobs if jobs is None else jobs,
                              workers=config.workers if workers is None else workers)
        if split == "test":
            state["test_model_id"] = candidate["id"]
            write_json(run / "checkpoint.json", state)
        state["evaluation"] = {"split": split, "model_id": candidate["id"], "status": "running"}
        write_json(run / "checkpoint.json", state)
        pairs = config.test_pairs if split == "test" else config.validation_pairs
        candidates = {c["id"]: c for c in [candidate, manifest["initial"]]}
        try:
            evaluated = _evaluate(manifest, list(candidates.values()), [(manifest["reference"], "extreme")],
                                  deal_seeds(config.seed, split, pairs), batch)
        except (TrainingStopped, KeyboardInterrupt):
            state["evaluation"]["status"] = "stopped"
            write_json(run / "checkpoint.json", state)
            raise
        except Exception:
            state["evaluation"]["status"] = "error"
            write_json(run / "checkpoint.json", state)
            raise
        summary = evaluated[candidate["id"]]["summary"]
        initial_summary = evaluated[manifest["initial"]["id"]]["summary"]
        comparison = [{"seat": seat, "win_rate_delta": a["win_rate"] - b["win_rate"],
                       "score_rate_delta": a["score_rate"] - b["score_rate"],
                       "mean_margin_delta": a["mean_margin"] - b["mean_margin"],
                       "complete": summary["eligible"] and initial_summary["eligible"]}
                      for seat, (a, b) in enumerate(zip(summary["seats"], initial_summary["seats"]))]
        report = {"split": split, "model_id": candidate["id"], "generation": state["generation"],
                  "source_id": manifest["source_id"], "candidate_level": manifest["candidate_level"],
                  "reference_level": "extreme", "pairs": pairs, "models": evaluated,
                  "initial_model_id": manifest["initial"]["id"], "summary": summary,
                  "comparison_to_initial": comparison,
                  "observed_advantage_both_seats": summary["eligible"] and all(s["score_rate"] > 0.5 for s in summary["seats"]),
                  "beats_reference_both_seats": split == "test" and summary["eligible"]
                    and all(s["score_rate_interval"][0] > 0.5 for s in summary["seats"]),
                  "conclusion": "Held-out evidence only; training promotions are exploratory"}
        write_json(report_path, report)
        state["evaluation"]["status"] = "complete"
        write_json(run / "checkpoint.json", state)
        export_model(run, manifest, state)
        return report


def status(run):
    run = Path(run)
    manifest, state = read_json(run / "manifest.json"), read_json(run / "checkpoint.json")
    completed = list((run / "games").glob("*.json"))
    results = [read_json(path) for path in completed if not path.name.endswith((".progress.json", ".request.json"))]
    pending = state["pending"]
    opponent_method = manifest.get("training_opponent", "fixed_initial" if manifest.get("training_mode") == "self_play" else "fixed_reference")
    opponent_id = ((pending or {}).get("opponent_id", state["champion"]["id"]) if opponent_method == "generation_champion"
                   else manifest.get("initial" if opponent_method == "fixed_initial" else "reference", {}).get("id"))
    return {"status": state["status"], "generation": state["generation"], "pending_generation": pending["generation"] if pending else None,
            "model_id": state["champion"]["id"], "candidate_level": manifest["candidate_level"], "reference_level": "extreme",
            "space_dimensions": len(manifest["space"]),
            "training_mode": manifest.get("training_mode", "legacy_depth4_promotion"),
            "training_protocol": manifest.get("training_protocol", "legacy_self_play"),
            "screening_method": manifest.get("screening_method"),
            "training_opponent": opponent_method, "training_opponent_id": opponent_id,
            "promotion_alpha": manifest["config"].get("promotion_alpha"),
            "optimizer": manifest["config"].get("optimizer", "evolution"), "spsa": state.get("spsa"),
            "sigma": state["sigma"], "sigma_update_basis": manifest.get("sigma_update_basis", "champion"),
            "seed": manifest["config"]["seed"], "seed_source": manifest.get("seed_source", "explicit"),
            "training_opponent_level": manifest["candidate_level"] if manifest.get("training_mode") == "self_play" else "extreme",
            "cached_games": len(results), "finished_games": sum(r["status"] == "finished" for r in results),
            "unfinished_games": sum(r["status"] != "finished" for r in results), "test_model_id": state["test_model_id"],
            "evaluation": state.get("evaluation"),
            "stop_requested": (run / "STOP").exists(), "error": state.get("error")}
