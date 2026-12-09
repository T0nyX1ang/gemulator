"""Collect and read labeled positions with whole-game training and validation splits."""

import gzip
import json
from itertools import islice
from math import isfinite
from os import fsync
from pathlib import Path
from random import Random

from gemulator.ai.mcts.action_ids import action_indices, noble_slots
from gemulator.ai.mcts.board import STATE_WIDTH, encode_entity_board, noble_entities
from gemulator.ai.training.adapter import analyze_positions, load_adapter
from gemulator.ai.training.files import _replace_with_retry, file_hash, run_lock, run_seed, write_json
from gemulator.ai.training.workers import check_worker_cancelled, process_workers, work_results
from gemulator.engine import new_game
from gemulator.rules import advance, legal_moves

_worker = None


def _start_source(path, args, rollout_simulations, deep_simulations, deep_positions, leaf_batch):
    global _worker
    _worker = load_adapter(path, args), rollout_simulations, deep_simulations, deep_positions, leaf_batch


def _example(split, board, moves, targets, value):
    slots = noble_slots(board)
    return (
        split,
        encode_entity_board(board),
        noble_entities(board, slots),
        action_indices(board, moves, slots),
        targets,
        value,
    )


def _rollout(case, deep, deep_positions):
    seed, split = case
    board = new_game(seed=seed)
    rng = Random(f"entity-distill:{seed}")
    examples, choices, mapped = [], 0, 0
    candidates = ([], [])
    step = 0
    while board["phase"] != "finished" and step < 180:
        moves = legal_moves(board)
        targets, value, covered = yield board, moves, rng.getrandbits(31)
        if deep:
            if len(moves) > 1:
                candidates[board["current_player"]].append((board, moves))
        else:
            choices += len(moves)
            mapped += covered
            if covered == len(moves):
                examples.append(_example(split, board, moves, targets, value))
        if rng.random() < 0.03:
            chosen = rng.randrange(len(moves))
        else:
            weights = targets if board["turn"] <= 8 else tuple(p**1.4 for p in targets)
            chosen = rng.choices(range(len(moves)), weights)[0]
        board = advance(board, moves[chosen])
        step += 1
    finished = board["phase"] == "finished"
    if not deep:
        return examples, choices, mapped, step, step, finished
    selector = Random(f"entity-deep:{seed}")
    for seat, positions in enumerate(candidates):
        count = min(len(positions), (deep_positions + int(seat == seed % 2)) // 2)
        for index in range(count):
            left = index * len(positions) // count
            right = (index + 1) * len(positions) // count
            board, moves = positions[selector.randrange(left, right)]
            examples.append((split, board, moves, selector.getrandbits(31)))
    return examples, step, finished


def _collect_games(cases):
    check_worker_cancelled()
    adapter, simulations, deep, deep_positions, leaf_batch = _worker
    rollouts = {index: _rollout(case, deep, deep_positions) for index, case in enumerate(cases)}
    active = [(index, next(rollout)) for index, rollout in rollouts.items()]
    completed = [None] * len(cases)
    while active:
        check_worker_cancelled()
        targets = analyze_positions(adapter, [position for _, position in active], simulations=simulations)
        next_round = []
        for (index, _), label in zip(active, targets, strict=True):
            try:
                next_round.append((index, rollouts[index].send(label)))
            except StopIteration as finished:
                completed[index] = finished.value
        active = next_round
    if not deep:
        examples, choices, mapped, labeled, steps, finished = zip(*completed, strict=True)
        return [row for game in examples for row in game], sum(choices), sum(mapped), sum(labeled), sum(steps), sum(finished)
    pending, rollout_steps, finished = [], 0, 0
    for positions, steps, complete in completed:
        pending.extend(positions)
        rollout_steps += steps
        finished += complete
    examples, choices, mapped = [], 0, 0
    for start in range(0, len(pending), leaf_batch):
        check_worker_cancelled()
        batch = pending[start : start + leaf_batch]
        predictions = analyze_positions(adapter, [entry[1:] for entry in batch], simulations=deep)
        for (split, board, legal, _), (targets, value, covered) in zip(batch, predictions, strict=True):
            choices += len(legal)
            mapped += covered
            if covered == len(legal):
                examples.append(_example(split, board, legal, targets, value))
    return examples, choices, mapped, len(pending), rollout_steps, finished


def collect(args):
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    with run_lock(run / ".collect.lock"):
        _collect(args, run)


def _collect(args, run):
    path = run / "examples.jsonl.gz"
    progress = run / "collection.resume.json"
    partial = run / "examples.partial.jsonl.gz"
    saved = json.loads(progress.read_text(encoding="utf-8")) if args.resume else None
    seed = run_seed(args.seed, saved["settings"]["seed"] if saved else None)
    if not args.resume and not args.overwrite and (path.exists() or progress.exists()):
        raise ValueError(f"Collection already exists at {run}. Use --resume or --overwrite.")
    settings = {
        key: getattr(args, key)
        for key in (
            "games",
            "validation_games",
            "simulations",
            "deep_simulations",
            "deep_positions",
            "search_batch",
            "rollout_batch",
        )
    }
    settings.update(
        seed=seed,
        adapter=file_hash(args.adapter),
        adapter_args=list(args.adapter_arg),
        adapter_files={arg: file_hash(Path(arg)) for arg in args.adapter_arg if Path(arg).is_file()},
    )
    if saved and saved["settings"] != settings:
        raise ValueError("Collection settings or adapter files changed since the saved run.")
    rng = Random(seed)
    seeds = rng.sample(range(2**31), args.games + args.validation_games)
    cases = [(seed, "train" if i < args.games else "validation") for i, seed in enumerate(seeds)]
    deep = args.deep_simulations
    group_size = args.rollout_batch
    work = [cases[i : i + group_size] for i in range(0, len(cases), group_size)]
    initializer = (args.adapter, args.adapter_arg, args.simulations, deep, args.deep_positions, args.search_batch)
    metrics = {
        "training_examples": 0,
        "validation_examples": 0,
        "teacher_simulations": deep or args.simulations,
        "moves": 0,
        "mapped_moves": 0,
        "steps": 0,
        "labeled_positions": 0,
        "skipped_examples": 0,
        "finished_games": 0,
        "games": args.games,
        "validation_games": args.validation_games,
        "seed": seed,
        "rollout_batch": group_size,
    }
    if deep:
        metrics.update(rollout_simulations=args.simulations, deep_positions_per_game=args.deep_positions)
    if saved is None:
        saved = {"settings": settings, "groups": 0, "size": 0, "metrics": metrics}
        write_json(progress, saved)
    groups, size, metrics = saved["groups"], saved["size"], saved["metrics"]
    if not 0 <= groups <= len(work) or size < 0:
        raise ValueError("Invalid saved collection position.")
    if groups < len(work):
        if size and (not partial.is_file() or partial.stat().st_size < size):
            raise ValueError("The partial sample file is missing or shorter than the saved collection position.")
        with (
            partial.open("r+b" if partial.exists() else "w+b") as data,
            process_workers(args.threads, initializer=_start_source, initargs=initializer) as pool,
        ):
            data.seek(size)
            data.truncate()
            completed = min(groups * group_size, len(cases))
            for index, (item, result) in enumerate(
                work_results(pool, _collect_games, islice(work, groups, None), jobs=args.threads),
                groups + 1,
            ):
                records, choices, mapped, labeled, steps, finished = result
                lines = []
                for sample in records:
                    lines.append(json.dumps(sample, separators=(",", ":"), allow_nan=False) + "\n")
                    key = "training_examples" if sample[0] == "train" else "validation_examples"
                    metrics[key] += 1
                data.write(gzip.compress("".join(lines).encode("utf-8"), compresslevel=3, mtime=0))
                metrics["moves"] += choices
                metrics["mapped_moves"] += mapped
                metrics["steps"] += steps
                metrics["labeled_positions"] += labeled
                metrics["skipped_examples"] += labeled - len(records)
                metrics["finished_games"] += finished
                previous = completed
                completed += len(item)
                if completed // 25 != previous // 25 or completed == len(cases):
                    data.flush()
                    fsync(data.fileno())
                    size = data.tell()
                    write_json(progress, dict(saved, groups=index, size=size, metrics=metrics))
                    print(json.dumps(dict(event="collection", completed=completed, **metrics)), flush=True)
    if not metrics["training_examples"] or not metrics["validation_examples"]:
        raise RuntimeError("The adapter did not produce examples for both data splits.")
    source = partial if partial.exists() else path
    if source.stat().st_size != size:
        raise ValueError("Collection data size differs from the completed progress record.")
    if source == partial:
        _replace_with_retry(partial, path)
    write_json(run / "collection.json", metrics)


def example_counts(path):
    manifest = path.with_name("collection.json")
    if path.name == "examples.jsonl.gz" and manifest.is_file():
        stats = json.loads(manifest.read_text(encoding="utf-8"))
        return {"train": stats["training_examples"], "validation": stats["validation_examples"]}
    counts = {"train": 0, "validation": 0}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            counts[line.split('"', 2)[1]] += 1
    return counts


def iter_examples(path, train_indices=None, *, include_validation=False):
    """Stream one row at a time, optionally keeping only selected training indices."""
    train_index = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if train_indices is not None:
                if line.startswith('["train",'):
                    train_index += 1
                    if train_index - 1 not in train_indices:
                        continue
                elif not include_validation:
                    continue
            split, state, routing, actions, policy, value = json.loads(line)
            if split not in ("train", "validation") or len(state) != STATE_WIDTH:
                raise ValueError("Expected a train or validation row with 324 position features.")
            if not isinstance(routing, list) or len(routing) != 3:
                raise ValueError("Expected three noble entity slots in the training example.")
            if not actions or len(actions) != len(policy) or any(not isfinite(p) or p < 0 for p in policy):
                raise ValueError("Expected one finite, nonnegative probability per legal action.")
            if abs(sum(policy) - 1.0) > 1e-5 or not -1.0 <= value <= 1.0:
                raise ValueError("Expected policy mass 1 and a value label between -1 and 1.")
            yield split, tuple(state), (tuple(routing), tuple(actions), tuple(policy), value)
