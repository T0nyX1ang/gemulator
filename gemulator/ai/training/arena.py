"""Run paired matches against an entity checkpoint or an external adapter."""

import json
import math
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter

from gemulator.ai.backend import load_model
from gemulator.ai.checkmate.solver import run_search
from gemulator.ai.mcts.search import SIMULATIONS
from gemulator.ai.runtime import _decision_steps, choose_action_steps
from gemulator.ai.training.adapter import analyze_positions, load_adapter
from gemulator.ai.training.files import file_hash, run_checkpoint, write_json
from gemulator.ai.training.search import (
    SeedStream,
    TrainingMCTSSearch,
    TrainingSearchSettings,
    WideningMCTSSearch,
    _upgrade_training_priors,
    run_seed,
    terminal_winners,
)
from gemulator.ai.training.workers import check_worker_cancelled, process_workers, work_results, worker_cancelled
from gemulator.compat import asdict, make_rng
from gemulator.engine import new_game, score, snapshot
from gemulator.rules import advance, legal_moves

_arena = None


class ArenaMappingError(ValueError):
    """A serializable adapter failure, including its reproducible acting view."""

    def __init__(self, diagnostic):
        self.diagnostic = diagnostic
        super().__init__(diagnostic)

    def __str__(self):
        d = self.diagnostic
        return (
            f"Invalid arena adapter mapping: {d['reason']} "
            f"(seed={d['seed']}, student_seat={d['student_seat']}, turn={d['view']['turn']}, "
            f"phase={d['view']['phase']}, adapter_seed={d['adapter_seed']})."
        )


def _adapter_policy(labels, moves, board, seed, student_seat, adapter_seed):
    def error(reason, label):
        return ArenaMappingError(
            {
                "reason": reason,
                "seed": seed,
                "student_seat": student_seat,
                "adapter_seed": adapter_seed,
                "view": snapshot(board),
                "legal_moves": moves,
                "label": repr(label)[:8192],
            }
        )

    try:
        (label,) = labels
        target, _, covered = label
        count = len(target)
    except (TypeError, ValueError) as exc:
        raise error("Expected one (policy, value, mapped count) label.", labels) from exc
    if count != len(moves) or not count or isinstance(target, Mapping) or not hasattr(target, "__getitem__"):
        raise error("Expected one probability per legal move in move order.", label)
    if isinstance(covered, bool) or not isinstance(covered, Integral) or covered != len(moves):
        raise error(f"Incomplete action mapping: {covered!r}/{len(moves)} legal moves.", label)

    def probability(p):
        if isinstance(p, bool) or not isinstance(p, Real):
            return False
        try:
            value = float(p)
        except (OverflowError, ValueError):
            return False
        return math.isfinite(value) and 0 <= value <= 1

    if not all(probability(p) for p in target):
        raise error("Probabilities must be finite numbers between zero and one.", label)
    total = math.fsum(target)
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-8):
        raise error(f"Probability mass must sum to one (got {total!r}).", label)
    return target, total


def _arena_mode(mode, training_arena):
    if mode is None:
        return "mcts" if training_arena else "full"
    if mode not in ("mcts", "full") or (training_arena and mode == "full"):
        raise ValueError("Full arena mode is only supported for standalone arena evaluation.")
    return mode


def _init_arena(
    checkpoint,
    reference,
    adapter,
    adapter_arg,
    student_simulations,
    opponent_simulations,
    settings,
    training_arena,
    arena_mode=None,
):
    global _arena
    arena_mode = _arena_mode(arena_mode, training_arena)
    # Standalone matches keep the historical offline turn cap, without
    # exposing training-only parameters in the ordinary search settings.
    if not isinstance(settings, TrainingSearchSettings):
        if training_arena:
            raise TypeError("Training arena requires TrainingSearchSettings.")
        settings = TrainingSearchSettings(**asdict(settings), forced_playouts=False, chance_alpha=0)
    full = arena_mode == "full"
    student = load_model(checkpoint, cache_batches=full)
    local = load_model(reference, cache_batches=full) if reference is not None else None
    external = load_adapter(adapter, adapter_arg) if adapter is not None else None
    student_settings = TrainingSearchSettings(**dict(asdict(settings), simulations=student_simulations, forced_playouts=False))
    # Training evaluation and the reference never see training or student noise.
    opponent_settings = TrainingSearchSettings(
        **dict(
            asdict(settings),
            simulations=opponent_simulations,
            forced_playouts=False,
            prior_temperature=1.0,
            dirichlet_epsilon=0.0,
        )
    )
    if training_arena:
        student_settings = TrainingSearchSettings(
            **dict(asdict(student_settings), prior_temperature=1.0, dirichlet_epsilon=0.0)
        )
    _arena = student, local, external, student_settings, opponent_settings, training_arena, arena_mode


def _full_decision(view, model, settings, seed):
    # Custom budgets use standard proof limits. The outer game alone enforces the turn cap.
    level = next((name for name, budget in SIMULATIONS.items() if budget == settings.simulations), "standard")
    if settings.chance_alpha:

        def make_tree():
            return WideningMCTSSearch(model, settings=settings, zero_sum_values=True)

        return run_search(_decision_steps(view, level, make_tree, worker_cancelled, jobs=1, opening_seed=seed))
    return run_search(
        choose_action_steps(
            view, level, model=model, jobs=1, cancelled=worker_cancelled, search_settings=settings.as_play(), opening_seed=seed
        )
    )


def _play(case):
    name, seed, student_seat = case
    if _arena is None:
        raise RuntimeError("Arena worker is not initialized.")
    student, local, external, student_settings, opponent_settings, training_arena, arena_mode = _arena
    started = perf_counter()
    rng = make_rng(SeedStream.ADAPTER.derive(seed))
    student_tree = (
        TrainingMCTSSearch(
            student,
            settings=student_settings,
            seed=SeedStream.ARENA_PLAYER.derive(seed, student_seat),
            selfplay=False,
            zero_sum_values=True,
        )
        if arena_mode == "mcts"
        else None
    )
    opponent_tree = (
        TrainingMCTSSearch(
            local,
            settings=opponent_settings,
            seed=SeedStream.ARENA_PLAYER.derive(seed, 1 - student_seat),
            selfplay=False,
            zero_sum_values=True,
        )
        if local is not None and arena_mode == "mcts"
        else None
    )
    board = new_game(seed=seed)
    winners, steps = (), 0
    clocks = [0.0, 0.0]
    methods = [{"mcts": 0, "strict": 0, "adapter": 0} for _ in range(2)]
    simulations = [0, 0]
    mapping = {"positions": 0, "legal_moves": 0, "mapped_moves": 0}
    while not winners:
        check_worker_cancelled()
        actor = board["current_player"]
        before = perf_counter()
        tree = student_tree if actor == student_seat else opponent_tree
        native = student if actor == student_seat else local
        if arena_mode == "full" and native is not None:
            settings = student_settings if actor == student_seat else opponent_settings
            decision = _full_decision(snapshot(board), native, settings, seed)
            move = decision.action
            st = decision.stats
            method = "strict" if st.get("forced_win") else "mcts"
            methods[actor][method] += 1
            simulations[actor] += st["simulations"]
        elif tree is not None:
            if training_arena:
                # A mandatory return belongs to the reservation's turn. Keep
                # the default exponential schedule indexed by decision as before.
                ply = board["turn"] if tree.settings.arena_temperature_turns >= 0 else steps + 1
                temperature = tree.settings.arena_temperature(ply)
                greedy = temperature == 0
            else:
                temperature, greedy = 0, True
            decision = tree.search(
                snapshot(board),
                temperature=temperature,
                greedy=greedy,
                opening_seed=seed,
                cancelled=worker_cancelled,
                details=False,
            ).decision
            move = decision.action
            methods[actor]["mcts"] += 1
            simulations[actor] += decision.stats["simulations"]
        else:
            moves = legal_moves(board)
            adapter_seed = rng.getrandbits(31)
            labels = analyze_positions(
                external,
                ((board, moves, adapter_seed),),
                simulations=opponent_settings.simulations,
                prior_weight=0.0,
            )
            target, _ = _adapter_policy(labels, moves, board, seed, student_seat, adapter_seed)
            move = moves[max(range(len(moves)), key=target.__getitem__)]
            mapping["positions"] += 1
            mapping["legal_moves"] += len(moves)
            mapping["mapped_moves"] += len(moves)
            methods[actor]["adapter"] += 1
        clocks[actor] += perf_counter() - before
        board = advance(board, move)
        steps += 1
        winners = terminal_winners(board, student_settings.max_turns)
    result = {
        "opponent": name,
        "seed": seed,
        "student_seat": student_seat,
        "steps": steps,
        "decision_methods": methods,
        "native_simulations": simulations,
        "winners": winners,
        "scores": [score(p) for p in board["players"]],
        "turn_cap": board["phase"] != "finished",
        "search_seconds": clocks,
        "seconds": perf_counter() - started,
    }
    if external is not None:
        result["adapter_mapping"] = mapping
    return result


def _record(games):
    wins = sum(len(game["winners"]) == 1 and game["student_seat"] in game["winners"] for game in games)
    draws = sum(len(game["winners"]) == 2 for game in games)
    return {"wins": wins, "losses": len(games) - wins - draws, "draws": draws}


def arena(args, *, search_settings=None):
    name = "adapter" if args.adapter is not None else "reference"
    if (args.adapter is None) == (args.reference is None) or args.opponent not in (None, name):
        raise ValueError("Choose either --reference or --adapter and a matching --opponent.")
    if args.adapter_arg and args.adapter is None:
        raise ValueError("--adapter-arg requires --adapter.")
    checkpoint = args.checkpoint or run_checkpoint(args.run)
    student_budget = args.student_simulations or args.simulations
    budget = str(student_budget) if student_budget == args.simulations else f"{student_budget}-vs-{args.simulations}"
    arena_mode = _arena_mode(getattr(args, "arena_mode", None), search_settings is not None)
    suffix = "-full" if arena_mode == "full" else ""
    result = args.run / f"arena-{name}-{budget}{suffix}.json"
    progress = result.with_suffix(".partial.json")
    saved = None
    if args.resume:
        source = progress if progress.exists() else result
        saved = json.loads(source.read_text(encoding="utf-8"))
        saved.setdefault("arena_mode", "mcts")
    seed = run_seed(args.seed, saved["seed"] if saved else None)
    seeds = make_rng(seed).sample(range(2**31), args.pairs)
    cases = [(name, game_seed, seat) for game_seed in seeds for seat in (0, 1)]
    setup = {
        "opponents": [name],
        "arena_mode": arena_mode,
        "simulations": args.simulations,
        "student_simulations": student_budget,
        "seed": seed,
        "seeds": seeds,
        "student_sha256": file_hash(checkpoint),
    }
    if arena_mode == "full":
        # A resumed match must use the same proof rules for every game.
        setup["checkmate_mode"] = "strict"
    if args.adapter is not None:
        setup.update(
            adapter_sha256=file_hash(args.adapter),
            adapter_args=list(args.adapter_arg),
            adapter_files={arg: file_hash(Path(arg)) for arg in args.adapter_arg if Path(arg).is_file()},
        )
    if args.reference is not None:
        setup["reference_sha256"] = file_hash(args.reference)
    if search_settings is None:
        if saved is not None:
            saved.setdefault("leaf_batch_size", 1)
            saved.setdefault("chance_alpha", 0.0)
        keys = ("leaf_batch_size", "chance_alpha", "prior_temperature", "dirichlet_alpha", "dirichlet_epsilon")
        options = {}
        for key in keys:
            requested = getattr(args, key, None)
            if requested is not None:
                options[key] = requested
            elif saved is not None and key in saved:
                options[key] = saved[key]
        defaults = {"chance_alpha": 0.0, "prior_temperature": 1.0, "dirichlet_epsilon": 0.0}
        defaults.update(options)
        settings = TrainingSearchSettings(**defaults, forced_playouts=False)
        for key in keys:
            setup[key] = getattr(settings, key)
    else:
        settings = search_settings
        setup["search"] = asdict(search_settings)
        if saved is not None and "search" in saved:
            saved["search"].setdefault("leaf_batch_size", 1)
            saved["search"].setdefault("chance_alpha", 0.0)
            _upgrade_training_priors(saved["search"])
    initargs = (
        checkpoint,
        args.reference,
        args.adapter,
        args.adapter_arg,
        student_budget,
        args.simulations,
        settings,
        search_settings is not None,
        arena_mode,
    )
    completed = {}
    report = dict(setup, games=[], totals={})
    if saved is not None:
        if any(saved.get(key) != value for key, value in setup.items()):
            raise ValueError("Arena seeds, models, and simulation settings must match to resume.")
        games = saved["games"]
        completed = {(game["opponent"], game["seed"], game["student_seat"]): game for game in games}
        if len(completed) != len(games) or set(completed).difference(cases):
            raise ValueError("Arena progress contains invalid or repeated games.")
        report["games"] = games
    pending = [case for case in cases if case not in completed]
    if pending:
        write_json(progress, report)
        try:
            with process_workers(args.threads, initializer=_init_arena, initargs=initargs) as pool:
                for case, game in work_results(pool, _play, pending, jobs=args.threads, ordered=False):
                    completed[case] = game
                    report["games"].append(game)
                    write_json(progress, report)
                    print(json.dumps(dict(event="arena_game", completed=len(completed), **game)), flush=True)
        except ArenaMappingError as exc:
            write_json(result.with_suffix(".mapping-error.json"), exc.diagnostic)
            raise
    games = [completed[case] for case in cases]
    totals = dict(
        _record(games),
        first=_record([game for game in games if game["student_seat"] == 0]),
        second=_record([game for game in games if game["student_seat"] == 1]),
    )
    report.update(games=games, totals={name: totals})
    if args.adapter is not None:
        checked = [game["adapter_mapping"] for game in games if "adapter_mapping" in game]
        report["adapter_mapping"] = {
            "checked_games": len(checked),
            "unverified_legacy_games": len(games) - len(checked),
            **{key: sum(row[key] for row in checked) for key in ("positions", "legal_moves", "mapped_moves")},
        }
    write_json(result, report)
    progress.unlink(missing_ok=True)
    print(json.dumps({"event": "arena_finished", "opponent": name, "student_results": totals}), flush=True)
    return report
