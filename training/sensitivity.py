"""Frozen, dependency-free one-parameter-at-a-time policy experiments."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import secrets
import shutil
from threading import Lock
from time import monotonic

from gemulator.ai import level_settings
from gemulator.ai.params import _finite_number, normalize_params, player_params
from .training import DEFAULT_SPACE, _SOURCES as TRAINING_SOURCES, get_gene, run_lock, set_gene
from .training_common import identity, read_json, write_json
from .training_matches import MatchBatch, TrainingStopped, game_spec

PROTOCOL = "single_parameter_sensitivity_v1"
LEVELS = {1: "fast", 2: "standard", 3: "strong", 4: "extreme"}
_SOURCES = (*TRAINING_SOURCES, "training/sensitivity.py", "training/sensitivity_report.py",
            "training/scripts/sensitivity_ai.py", "scripts/sensitivity_ai.py")


@dataclass(frozen=True)
class SensitivityConfig:
    pairs: int = 32
    depth: int = 2
    small: float = 0.10
    medium: float = 0.35
    seats: tuple = (0, 1)
    max_turns: int = 600
    seed: int = None
    jobs: int = min(12, os.cpu_count() or 1)
    workers: int = 1

    def __post_init__(self):
        for name in ("pairs", "depth", "max_turns", "jobs", "workers"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.depth not in LEVELS or not 1 <= self.workers <= 8:
            raise ValueError("depth must be 1..4 and workers must be 1..8")
        if (not _finite_number(self.small) or not _finite_number(self.medium)
                or not 0 < self.small < self.medium < 1):
            raise ValueError("Perturbation fractions must satisfy 0 < small < medium < 1")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer or None")
        if not isinstance(self.seats, (tuple, list)) or tuple(self.seats) not in ((0,), (1,), (0, 1)):
            raise ValueError("seats must be [0], [1], or [0, 1]")
        if any(type(seat) is not int for seat in self.seats):
            raise ValueError("Seat indices must be integers")
        object.__setattr__(self, "seats", tuple(self.seats))

    def to_dict(self):
        return {**asdict(self), "seats": list(self.seats)}


def perturb(value, gene, direction, fraction):
    """Move toward a directional bound; integer probes always move >= 1."""
    if direction not in (-1, 1) or type(direction) is not int:
        raise ValueError("direction must be -1 or 1")
    if not _finite_number(fraction) or not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if not gene.minimum <= value <= gene.maximum:
        raise ValueError(f"Baseline parameter is outside bounds: {gene.path}")
    target = gene.maximum if direction == 1 else gene.minimum
    if type(value) is int:
        target = int(target)
        distance = abs(target - value)
        step = min(distance, max(1, math.ceil(distance * fraction - 1e-12))) if distance else 0
        return value + direction * step
    if fraction == 1:
        return float(target)
    changed = value + (target - value) * fraction
    if changed == value and target != value:
        changed = math.nextafter(value, target)
    return float(max(gene.minimum, min(gene.maximum, changed)))


def case_params(baseline, case):
    policies = deepcopy(baseline)
    for seat in (0, 1):
        if case["changed"][seat]:
            set_gene(policies[seat], case["parameter"], case["values"][seat])
    return [normalize_params(policy).to_dict() for policy in policies]


def make_cases(baseline, space, config):
    cases = []
    for gene in space:
        before = [get_gene(policy, gene.path) for policy in baseline]
        for direction in (-1, 1):
            for magnitude, fraction in (("small", config.small), ("medium", config.medium), ("large", 1.0)):
                values = [perturb(value, gene, direction, fraction) if seat in config.seats else value
                          for seat, value in enumerate(before)]
                case = {"parameter": gene.path, "direction": direction, "magnitude": magnitude,
                        "fraction": fraction, "bounds": [gene.minimum, gene.maximum],
                        "baseline_values": before, "values": values,
                        "changed": [after != old for old, after in zip(before, values)]}
                case["id"] = identity(case)
                policies = case_params(baseline, case)
                case["model_id"] = identity(policies)
                cases.append(case)
    return cases


def build_plan(manifest):
    """Share immutable policy dictionaries and schedule each actual lineup once."""
    baseline, config = manifest["baseline"]["params"], SensitivityConfig(**manifest["config"])
    lineups, groups = {}, {}

    def register(case_id, seat, policies):
        players = [{"level": LEVELS[config.depth], "params": policy} for policy in policies]
        key = identity([player["params"] for player in players])
        lineups.setdefault(key, players)
        groups.setdefault(case_id, {})[str(seat)] = key

    for seat in config.seats:
        register("baseline", seat, baseline)
    for case in manifest["cases"]:
        changed = case_params(baseline, case)
        for seat in config.seats:
            players = list(baseline)
            players[seat] = changed[seat]
            register(case["id"], seat, players)
    games, lineup_games = [], {}
    for key, players in lineups.items():
        # Validate once per distinct lineup, then share its immutable policies
        # between deal specifications instead of cloning them for every seed.
        template = game_spec(manifest["source_id"], manifest["seeds"][0], players, config.max_turns)
        ids = []
        for seed in manifest["seeds"]:
            payload = {"source_id": manifest["source_id"], "seed": seed,
                       "players": template["players"], "max_turns": config.max_turns}
            spec = {"id": identity(payload), **payload}
            games.append(spec)
            ids.append(spec["id"])
        lineup_games[key] = ids
    groups = {case: {seat: lineup_games[key] for seat, key in seats.items()} for case, seats in groups.items()}
    return {"games": games, "groups": groups, "cost": {
        "parameters": len(manifest["space"]), "variants": len(manifest["cases"]),
        "candidate_comparisons": len(manifest["cases"]) * len(config.seats) * config.pairs,
        "baseline_comparisons": len(config.seats) * config.pairs,
        "unique_lineups": len(lineups), "unique_games": len(games),
        "unchanged_seat_probes": sum(not case["changed"][seat] for case in manifest["cases"] for seat in config.seats)}}


def initialize(run, config=None, baseline=None, space=None, *, baseline_path=None):
    config = SensitivityConfig() if config is None else config
    root = Path(__file__).resolve().parents[1]
    baseline_path = root / "config/ai_params_best.json" if baseline is None and baseline_path is None else baseline_path
    if baseline is None:
        baseline = json_input(baseline_path)
    baseline = [policy.to_dict() for policy in player_params(baseline)]
    space = DEFAULT_SPACE if space is None else tuple(space)
    if not space or len({gene.path for gene in space}) != len(space):
        raise ValueError("A nonempty space with unique parameter paths is required")
    for policy in baseline:
        settings = level_settings(LEVELS[config.depth], policy)
        if settings["depth"] != config.depth or policy["max_nodes"] is not None or any(settings[key] is not None for key in ("seconds", "beam", "roots")):
            raise ValueError("The baseline must use the requested full depth without time/node/branch limits")
    cases = make_cases(baseline, space, config)
    run = Path(run).resolve()
    if run.exists() and any(run.iterdir()):
        raise ValueError("Run directory is not empty; use --resume or a new directory")
    run.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for relative in _SOURCES:
        target = run / "frozen" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)
        hashes[relative] = hashlib.sha256(target.read_bytes()).hexdigest()
    master = secrets.randbits(256) if config.seed is None else config.seed
    manifest = {"schema": 1, "protocol": PROTOCOL, "created_at": datetime.now(timezone.utc).isoformat(),
                "source_id": identity(hashes), "source_sha256": hashes, "config": config.to_dict(),
                "baseline": {"model_id": identity(baseline), "params": baseline},
                "space": [asdict(gene) for gene in space], "cases": cases,
                "master_seed": master, "seed_source": "system" if config.seed is None else "explicit",
                "seeds": [int(identity([master, "parameter-sensitivity", index]), 16) * 8 for index in range(config.pairs)]}
    if baseline_path is not None:
        path = Path(baseline_path).resolve()
        manifest["baseline_source"] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    plan = build_plan(manifest)
    write_json(run / "manifest.json", manifest)
    write_json(run / "baseline-params.json", baseline)
    write_json(run / "plan.json", plan["cost"])
    write_json(run / "checkpoint.json", {"schema": 1, "manifest_id": identity(manifest), "status": "initialized", "wall_seconds": 0})
    return manifest, plan


def json_input(path):
    # Accept parameter files saved by Windows editors with a UTF-8 BOM.
    import json
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_run(run):
    run = Path(run).resolve()
    manifest, state = read_json(run / "manifest.json"), read_json(run / "checkpoint.json")
    if (manifest.get("schema") != 1 or manifest.get("protocol") != PROTOCOL
            or state.get("manifest_id") != identity(manifest) or identity(manifest["source_sha256"]) != manifest["source_id"]):
        raise ValueError("Sensitivity manifest/checkpoint changed or unsupported")
    for name, expected in manifest["source_sha256"].items():
        if hashlib.sha256((run / "frozen" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen sensitivity source changed: {name}")
    if read_json(run / "baseline-params.json") != manifest["baseline"]["params"]:
        raise ValueError("Frozen baseline parameters changed")
    if identity(manifest["baseline"]["params"]) != manifest["baseline"]["model_id"]:
        raise ValueError("Baseline model identity changed")
    return manifest, state


class ProgressBatch(MatchBatch):
    def __init__(self, *args, total, notify=lambda value: None, **kwargs):
        super().__init__(*args, **kwargs)
        self.total, self.notify = total, notify
        self.completed, self.unfinished, self.started, self.last_emit = 0, 0, monotonic(), 0
        self.lock = Lock()

    def _one(self, spec, cancel):
        row = super()._one(spec, cancel)
        with self.lock:
            self.completed += 1
            self.unfinished += row["status"] != "finished"
            now = monotonic()
            if now - self.last_emit >= 5 or self.completed == self.total:
                value = {"event": "sensitivity_progress", "completed_games": self.completed, "total_games": self.total,
                         "unfinished": self.unfinished, "elapsed_seconds": round(now - self.started, 2)}
                write_json(self.run / "progress.json", value)
                self.notify(value)
                self.last_emit = now
        return row


def execute(run, *, jobs=None, workers=None, notify=lambda value: None, batch_factory=ProgressBatch):
    run = Path(run).resolve()
    with run_lock(run):
        manifest, state = load_run(run)
        config, plan = SensitivityConfig(**manifest["config"]), build_plan(manifest)
        jobs, workers = config.jobs if jobs is None else jobs, config.workers if workers is None else workers
        batch = batch_factory(run, manifest["source_id"], jobs=jobs, workers=workers,
                              total=len(plan["games"]), notify=notify)
        (run / "STOP").unlink(missing_ok=True)
        state.update(status="running")
        write_json(run / "checkpoint.json", state)
        notify({"event": "sensitivity_started", **plan["cost"], "jobs": jobs, "workers": workers})
        started = monotonic()
        try:
            batch.evaluate([{"spec": spec, "candidate_seat": 0} for spec in plan["games"]])
        except (TrainingStopped, KeyboardInterrupt):
            state["status"] = "stopped"
        except BaseException:
            state["status"] = "failed"
            raise
        else:
            state["status"] = "complete"
        finally:
            state["wall_seconds"] += monotonic() - started
            write_json(run / "checkpoint.json", state)
        from .sensitivity_report import write_report
        summary = write_report(run, manifest, plan)
        notify({"event": "sensitivity_" + state["status"], "completed_games": summary["completed_games"],
                "total_games": len(plan["games"]), "report": str(run / "report.md")})
        return state
