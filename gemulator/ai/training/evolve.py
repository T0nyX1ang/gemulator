"""Improve the entity checkpoint through MCTS self-play and candidate arenas."""

import gzip
import json
from argparse import BooleanOptionalAction
from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from gemulator.ai.backend import load_model
from gemulator.ai.backend.numpy.inference import load_numpy
from gemulator.ai.mcts.action_ids import noble_slots
from gemulator.ai.mcts.board import encode_entity_board, noble_entities
from gemulator.ai.mcts.checkpoint import DEFAULT_MODEL, state_bytes
from gemulator.ai.training.arena import arena, arena_defaults
from gemulator.ai.training.files import (
    _replace_with_retry,
    atomic_write_bytes,
    checkpoint_format,
    run_checkpoint,
    run_lock,
    write_json,
)
from gemulator.ai.training.fit import fit
from gemulator.ai.training.search import (
    SeedStream,
    SelfPlayMCTSSearch,
    SelfPlaySearchSettings,
    _upgrade_training_priors,
    run_seed,
    terminal_winners,
)
from gemulator.ai.training.workers import default_threads, process_workers, work_results, worker_cancelled
from gemulator.compat import asdict, make_rng
from gemulator.engine import new_game, snapshot
from gemulator.rules import advance

_worker = None


@dataclass(frozen=True)
class EvolutionSettings:
    games: int = 300
    validation_games: int = 8
    history_iterations: int = 3
    max_examples: int = 1_666_666
    epochs: int = 2
    batch_size: int = 32
    learning_rate: float = 0.00001
    q_weight: float = 0.837
    arena_games: int = 30
    update_threshold: float = 0.60
    stop_after_failures: int = 3

    def __post_init__(self):
        if (
            min(self.games, self.validation_games, self.history_iterations, self.max_examples, self.epochs, self.batch_size)
            < 1
        ):
            raise ValueError("Game counts, history, example limit, epochs, and batch size must be positive.")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0 or not isfinite(self.q_weight) or self.q_weight < 0:
            raise ValueError("Use a positive learning rate and a nonnegative Q weight.")
        if self.arena_games < 0 or self.arena_games % 2 or self.stop_after_failures < 0:
            raise ValueError("Arena games must be a nonnegative even number and failure limit must be nonnegative.")
        if not 0 <= self.update_threshold <= 1:
            raise ValueError("The update threshold must be between 0 and 1.")


def add_arguments(parser, positive):
    parser.add_argument("--initial", type=Path, help="Entity checkpoint for a new run (default: built-in model)")
    parser.add_argument("--iterations", type=positive, default=1, help="Total round target, including finished rounds")
    parser.add_argument("--jobs", type=positive, default=4, help="Concurrent games in self-play and arenas")
    parser.add_argument(
        "--threads",
        type=positive,
        default=default_threads(),
        help="Maximum number of NumPy fitting threads (default: %(default)s)",
    )
    parser.add_argument("--resume", action="store_true", help="Continue with the saved training and search settings")
    parser.add_argument("--backend", choices=("numpy",), help="Inference backend for self-play and arenas")
    helps = {
        "games": "Training games per round",
        "validation_games": "Separate validation games per round",
        "history_iterations": "Recent rounds retained for fitting",
        "max_examples": "Maximum training samples from those rounds",
        "q_weight": "Relative weight of the MCTS root value to the game outcome",
        "arena_games": "Paired games under live play rules; zero promotes without an arena",
        "simulations": "Full simulation budget for self-play and champion evaluation",
        "max_turns": "Self-play turn limit and outer game limit for champion evaluation",
        "update_threshold": "Required win rate among decisive arena games",
        "stop_after_failures": "Consecutive rejections before stopping (changeable on resume); zero disables",
    }
    for defaults in (EvolutionSettings(), SelfPlaySearchSettings()):
        for key, default in asdict(defaults).items():
            flag = "--" + key.replace("_", "-")
            options = {"action": BooleanOptionalAction} if isinstance(default, bool) else {"type": type(default)}
            label = helps.get(key, key.replace("_", " ").capitalize())
            if isinstance(defaults, SelfPlaySearchSettings) and key not in helps:
                label = f"Self-play only: {label}"
            parser.add_argument(flag, **options, help=f"{label} (new run default: {default})")


def _play(case, model, search_settings, q_weight):
    seed, split = case
    game = new_game(seed=seed)
    trees = [
        SelfPlayMCTSSearch(
            model,
            settings=search_settings,
            seed=SeedStream.SELFPLAY_PLAYER.derive(seed, seat),
            zero_sum_values=True,
        )
        for seat in (0, 1)
    ]
    samples = []
    winners = ()
    while not winners:
        actor = game["current_player"]
        result = trees[actor].search(snapshot(game), cancelled=worker_cancelled, details=False)
        if result.full_search:
            slots = noble_slots(game)
            ordered = sorted(zip(result.action_specs, result.policy_target, strict=True))
            samples.append(
                (
                    actor,
                    encode_entity_board(game),
                    noble_entities(game, slots),
                    tuple(action for action, _ in ordered),
                    tuple(target for _, target in ordered),
                    result.q[0],
                )
            )
        game = advance(game, result.decision.action)
        winners = terminal_winners(game, search_settings.max_turns)
    examples = []
    for actor, board, routes, actions, policy, q in samples:
        terminal_value = 0 if len(winners) == 2 else (1 if actor in winners else -1)
        value = (terminal_value + q_weight * q) / (1 + q_weight)
        examples.append((split, board, routes, actions, policy, value))
    return examples, game["phase"] != "finished"


def _init_worker(champion, search, q_weight):
    global _worker
    _worker = load_model(champion), search, q_weight


def _selfplay(case):
    if _worker is None:
        raise RuntimeError("Self-play worker is not initialized.")
    return _play(case, *_worker)


def _collect(directory, champion, training, search, seed, jobs):
    path = directory / "examples.jsonl.gz"
    manifest = directory / "collection.json"
    if path.is_file() and manifest.is_file():
        return json.loads(manifest.read_text(encoding="utf-8"))
    rng = make_rng(seed)
    seeds = [rng.getrandbits(64) for _ in range(training.games + training.validation_games)]
    cases = [(seed, "train" if i < training.games else "validation") for i, seed in enumerate(seeds)]
    counts = {"train": 0, "validation": 0}
    capped = 0
    with NamedTemporaryFile(prefix=".examples-", dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with (
            process_workers(jobs, initializer=_init_worker, initargs=(champion, search, training.q_weight)) as pool,
            gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as data,
        ):
            for i, (_, (examples, turn_cap)) in enumerate(work_results(pool, _selfplay, cases, jobs=jobs), 1):
                for sample in examples:
                    data.write(json.dumps(sample, separators=(",", ":"), allow_nan=False) + "\n")
                    counts[sample[0]] += 1
                capped += turn_cap
                if i % 25 == 0 or i == len(cases):
                    _event("selfplay", completed=i, total=len(cases), samples=counts, turn_caps=capped)
        if min(counts.values()) == 0:
            raise ValueError("Self-play did not label both splits. Increase the game counts or --full-probability.")
        _replace_with_retry(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    result = {
        "training_examples": counts["train"],
        "validation_examples": counts["validation"],
        "games": training.games,
        "validation_games": training.validation_games,
        "turn_caps": capped,
        "seed": seed,
    }
    write_json(manifest, result)
    return result


def _event(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def _settings(args, config_class, saved):
    overrides = {
        field.name: getattr(args, field.name) for field in fields(config_class) if getattr(args, field.name, None) is not None
    }
    if saved is not None:
        stop = overrides.pop("stop_after_failures", None)
        mismatches = [key for key, value in overrides.items() if value != saved.get(key)]
        if mismatches:
            raise ValueError(f"Resume settings must match the original run: {', '.join(mismatches)}")
        # Only the stopping rule may change. Keep saved types for validation (1 == True).
        if stop is not None:
            saved = dict(saved, stop_after_failures=stop)
        try:
            return config_class(**saved)
        except TypeError as error:
            raise ValueError(f"Invalid settings in run.json: {error}") from error
    return config_class(**overrides)


def _promoted(totals, threshold):
    if totals is None:
        return True
    decisive = totals["wins"] + totals["losses"]
    return decisive > 0 and totals["wins"] / decisive >= threshold


def _round_path(run, index):
    return run / f"round-{index:04d}"


def _evaluate(run, candidate, champion, games, search, seed, jobs):
    # Resume only live-policy matches. A pre-migration MCTS-only arena stays untouched.
    result = run / f"arena-reference-{search.simulations}-checkmate.json"
    report = arena(
        SimpleNamespace(
            run=run,
            checkpoint=candidate,
            reference=champion,
            opponent="reference",
            adapter=None,
            adapter_arg=[],
            pairs=games // 2,
            student_simulations=None,
            seed=seed,
            threads=jobs,
            resume=result.is_file() or result.with_suffix(".partial.json").is_file(),
            enable_checkmate=True,
            simulations=search.simulations,
            **arena_defaults(max_turns=search.max_turns),
        )
    )
    return report["totals"]["reference"]


def evolve(args):
    load_numpy(threads=1)
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with run_lock(run / ".evolve.lock"):
        _evolve(args, run)


def _evolve(args, run):
    state_path = run / "run.json"
    state = None
    if args.resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            not isinstance(state, dict)
            or type(state.get("seed")) is not int
            or not isinstance(state.get("training"), dict)
            or not isinstance(state.get("search"), dict)
            or not isinstance(state.get("champion"), str)
            or not isinstance(state.get("history"), list)
            or type(state.get("consecutive_failures")) is not int
        ):
            raise ValueError("Invalid evolution state in run.json.")
        state.pop("schema", None)
        if args.initial is not None or (args.seed is not None and args.seed != state["seed"]):
            raise ValueError("Resume uses the saved initial checkpoint and run seed.")
        state["search"].setdefault("leaf_batch_size", 1)
        state["search"].setdefault("chance_alpha", 0.0)
        state["search"].pop("arena_temperature_turns", None)
        _upgrade_training_priors(state["search"])
    elif state_path.exists() or run_checkpoint(run).exists() or any(run.glob("round-*")):
        raise ValueError("Choose a new evolution directory or pass --resume.")

    file_format = checkpoint_format(args, state)
    exported = run / f"checkpoint.{file_format}"
    training = _settings(args, EvolutionSettings, state["training"] if state else None)
    search = _settings(args, SelfPlaySearchSettings, state["search"] if state else None)
    if not search.full_probability or not search.max_turns:
        raise ValueError("Evolution requires a positive full-search probability and an even positive turn cap.")
    if state is None:
        initial = load_model(args.initial or DEFAULT_MODEL)
        initial_name = f"initial.{file_format}"
        atomic_write_bytes(run / initial_name, state_bytes(initial.to_dict(), file_format=file_format))
        seed = run_seed(args.seed)
        state = {
            "seed": seed,
            "training": asdict(training),
            "search": asdict(search),
            "champion": initial_name,
            "checkpoint_format": file_format,
            "history": [],
            "consecutive_failures": 0,
        }
        write_json(state_path, state)
    elif state["training"] != asdict(training):
        state["training"] = asdict(training)
        write_json(state_path, state)
    champion = run / state["champion"]
    champion_bytes = champion.read_bytes()
    if not exported.exists() or exported.read_bytes() != champion_bytes:
        atomic_write_bytes(exported, champion_bytes)
    _event("evolution_started", seed=state["seed"], completed_rounds=len(state["history"]), iterations=args.iterations)
    for index in range(len(state["history"]) + 1, args.iterations + 1):
        if training.stop_after_failures and state["consecutive_failures"] >= training.stop_after_failures:
            _event("evolution_stopped", reason="consecutive_rejections", failures=state["consecutive_failures"])
            break
        directory = _round_path(run, index)
        directory.mkdir(exist_ok=True)
        _event("round_started", iteration=index, champion=state["champion"])
        game_seed = SeedStream.ROUND_GAMES.derive(state["seed"], index)
        collection = _collect(directory, champion, training, search, game_seed, args.jobs)
        start = max(1, index - training.history_iterations + 1)
        paths = [_round_path(run, n) / "examples.jsonl.gz" for n in range(start, index + 1)]
        fitted = directory / "candidate"
        candidate = fitted / exported.name
        fit_report = fitted / "fit.json"
        resume_fit = (fitted / "fit.resume.npz").exists()
        if not (
            candidate.is_file()
            and fit_report.is_file()
            and len(json.loads(fit_report.read_text(encoding="utf-8"))["history"]) == training.epochs + 1
        ):
            fit(
                SimpleNamespace(
                    run=fitted,
                    resume=resume_fit,
                    initial=champion,
                    checkpoint_format=file_format,
                    examples=paths,
                    replay=None,
                    replay_count=0,
                    primary_repeat=1,
                    epochs=training.epochs,
                    batch_size=training.batch_size,
                    threads=args.threads,
                    learning_rate=training.learning_rate,
                    seed=None if resume_fit else SeedStream.ROUND_FIT.derive(state["seed"], index),
                ),
                select_initial=False,
                max_examples=training.max_examples,
            )
        totals = None
        if training.arena_games:
            totals = _evaluate(
                directory / "arena",
                candidate,
                champion,
                training.arena_games,
                search,
                SeedStream.ROUND_ARENA.derive(state["seed"], index),
                args.jobs,
            )
        accepted = _promoted(totals, training.update_threshold)
        entry = {
            "iteration": index,
            "collection": collection,
            "candidate": candidate.relative_to(run).as_posix(),
            "incumbent": state["champion"],
            "arena": totals,
            "accepted": accepted,
        }
        if accepted:
            state["champion"] = entry["candidate"]
            state["consecutive_failures"] = 0
        else:
            state["consecutive_failures"] += 1
        state["history"].append(entry)
        write_json(state_path, state)
        if accepted:
            champion = candidate
            atomic_write_bytes(exported, champion.read_bytes())
        _event("round_finished", **entry)
