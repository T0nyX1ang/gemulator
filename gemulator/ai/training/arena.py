"""Run paired matches against an entity checkpoint or an external adapter."""

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from gemulator.ai.backend import load_model
from gemulator.ai.mcts.search import MCTSSearch, SearchSettings, terminal_winners
from gemulator.ai.training.adapter import analyze_positions, load_adapter
from gemulator.ai.training.files import file_hash, run_checkpoint, write_json
from gemulator.ai.training.seeds import SeedStream, run_seed
from gemulator.ai.training.workers import check_worker_cancelled, process_workers, work_results, worker_cancelled
from gemulator.compat import asdict, make_rng
from gemulator.engine import new_game, score, snapshot
from gemulator.rules import advance, legal_moves

_arena = None


def _init_arena(
    checkpoint, reference, adapter, adapter_arg, student_simulations, opponent_simulations, settings, training_arena
):
    global _arena
    student = load_model(checkpoint)
    local = load_model(reference) if reference is not None else None
    external = load_adapter(adapter, adapter_arg) if adapter is not None else None
    student_settings = replace(settings, simulations=student_simulations, forced_playouts=False)
    opponent_settings = replace(settings, simulations=opponent_simulations, forced_playouts=False)
    _arena = student, local, external, student_settings, opponent_settings, training_arena


def _play(case):
    name, seed, student_seat = case
    if _arena is None:
        raise RuntimeError("Arena worker is not initialized.")
    student, local, external, student_settings, opponent_settings, training_arena = _arena
    started = perf_counter()
    rng = make_rng(SeedStream.ADAPTER.derive(seed))
    student_tree = MCTSSearch(
        student, settings=student_settings, seed=SeedStream.ARENA_PLAYER.derive(seed, student_seat), zero_sum_values=True
    )
    opponent_tree = (
        MCTSSearch(
            local,
            settings=opponent_settings,
            seed=SeedStream.ARENA_PLAYER.derive(seed, 1 - student_seat),
            zero_sum_values=True,
        )
        if local is not None
        else None
    )
    board = new_game(seed=seed)
    winners, steps = (), 0
    clocks = [0.0, 0.0]
    while not winners:
        check_worker_cancelled()
        actor = board["current_player"]
        before = perf_counter()
        tree = student_tree if actor == student_seat else opponent_tree
        if tree is not None:
            if training_arena:
                temperature = tree.settings.arena_temperature(steps + 1)
                greedy = tree.settings.arena_temperature_turns >= 0
            else:
                temperature, greedy = 0, True
            move = tree.search(
                snapshot(board),
                temperature=temperature,
                greedy=greedy,
                cancelled=worker_cancelled,
                details=False,
            ).decision.action
        else:
            moves = legal_moves(board)
            (label,) = analyze_positions(
                external,
                ((board, moves, rng.getrandbits(31)),),
                simulations=opponent_settings.simulations,
                prior_weight=0.0,
            )
            target, _, _ = label
            if len(target) != len(moves):
                raise ValueError("The arena adapter must return one probability per legal move.")
            move = moves[max(range(len(moves)), key=target.__getitem__)]
        clocks[actor] += perf_counter() - before
        board = advance(board, move)
        steps += 1
        winners = terminal_winners(board, student_settings.max_turns)
    return {
        "opponent": name,
        "seed": seed,
        "student_seat": student_seat,
        "steps": steps,
        "winners": winners,
        "scores": [score(p) for p in board["players"]],
        "turn_cap": board["phase"] != "finished",
        "search_seconds": clocks,
        "seconds": perf_counter() - started,
    }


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
    result = args.run / f"arena-{name}-{budget}.json"
    progress = result.with_suffix(".partial.json")
    saved = None
    if args.resume:
        source = progress if progress.exists() else result
        saved = json.loads(source.read_text(encoding="utf-8"))
    seed = run_seed(args.seed, saved["seed"] if saved else None)
    seeds = make_rng(seed).sample(range(2**31), args.pairs)
    cases = [(name, game_seed, seat) for game_seed in seeds for seat in (0, 1)]
    setup = {
        "opponents": [name],
        "simulations": args.simulations,
        "student_simulations": student_budget,
        "seed": seed,
        "seeds": seeds,
        "student_sha256": file_hash(checkpoint),
    }
    if args.adapter is not None:
        setup.update(
            adapter_sha256=file_hash(args.adapter),
            adapter_args=list(args.adapter_arg),
            adapter_files={arg: file_hash(Path(arg)) for arg in args.adapter_arg if Path(arg).is_file()},
        )
    if args.reference is not None:
        setup["reference_sha256"] = file_hash(args.reference)
    if search_settings is None:
        options = {}
        for key, legacy in (("leaf_batch_size", 1), ("chance_alpha", 0.0)):
            previous = saved.setdefault(key, legacy) if saved is not None else None
            requested = getattr(args, key, None)
            if requested is not None or previous is not None:
                options[key] = previous if requested is None else requested
        settings = SearchSettings(**options)
        setup["leaf_batch_size"] = settings.leaf_batch_size
        setup["chance_alpha"] = settings.chance_alpha
    else:
        settings = search_settings
        setup["search"] = asdict(search_settings)
        if saved is not None and "search" in saved:
            saved["search"].setdefault("leaf_batch_size", 1)
            saved["search"].setdefault("chance_alpha", 0.0)
    initargs = (
        checkpoint,
        args.reference,
        args.adapter,
        args.adapter_arg,
        student_budget,
        args.simulations,
        settings,
        search_settings is not None,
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
        with process_workers(args.threads, initializer=_init_arena, initargs=initargs) as pool:
            for case, game in work_results(pool, _play, pending, jobs=args.threads, ordered=False):
                completed[case] = game
                report["games"].append(game)
                write_json(progress, report)
                print(json.dumps(dict(event="arena_game", completed=len(completed), **game)), flush=True)
    games = [completed[case] for case in cases]
    totals = dict(
        _record(games),
        first=_record([game for game in games if game["student_seat"] == 0]),
        second=_record([game for game in games if game["student_seat"] == 1]),
    )
    report.update(games=games, totals={name: totals})
    write_json(result, report)
    progress.unlink(missing_ok=True)
    print(json.dumps({"event": "arena_finished", "opponent": name, "student_results": totals}), flush=True)
    return report
