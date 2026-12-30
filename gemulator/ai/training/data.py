"""Collect and read labeled positions with whole-game training and validation splits."""

import gzip
import json
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import islice
from math import isfinite
from os import fsync
from pathlib import Path

from gemulator.ai.mcts.action_ids import action_indices, noble_slots
from gemulator.ai.mcts.board import STATE_WIDTH, encode_entity_board, noble_entities
from gemulator.ai.training.adapter import analyze_positions, load_adapter
from gemulator.ai.training.files import _replace_with_retry, file_hash, run_lock, write_json
from gemulator.ai.training.search import SeedStream, run_seed
from gemulator.ai.training.workers import check_worker_cancelled, process_workers, work_results
from gemulator.compat import make_rng
from gemulator.engine import new_game, score
from gemulator.rules import advance, legal_moves

_worker = None
_STAGES = ("early", "mid", "late")
_EXAMPLE_STEMS = {"all": "examples", **{stage: f"examples-{stage}" for stage in _STAGES}}
_EXAMPLE_NAMES = {f"{stem}.jsonl.gz" for stem in _EXAMPLE_STEMS.values()}


@dataclass(frozen=True)
class _Focus:
    stages: tuple[str, ...] = ()
    midgame_turn: int = 16
    late_game_score: int = 7

    def stage(self, board):
        if board["final_round"] or any(score(player) >= self.late_game_score for player in board["players"]):
            return "late"
        return "mid" if board["turn"] >= self.midgame_turn else "early"


def add_focus_arguments(parser, positive):
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("all", *_STAGES),
        action="extend",
        type=lambda value: "early" if value == "opening" else value,
        help="Collect all positions in one file, or write one file per selected stage (default: all)",
    )
    parser.add_argument(
        "--midgame-turn",
        type=positive,
        default=_Focus.midgame_turn,
        help="First midgame turn, counting one completed turn per player (default: %(default)s)",
    )
    parser.add_argument(
        "--late-game-score",
        type=positive,
        default=_Focus.late_game_score,
        help="Either player's prestige threshold for the late game (default: %(default)s)",
    )


def _start_source(path, args, rollout_simulations, deep_simulations, deep_positions, leaf_batch, focus):
    global _worker
    _worker = load_adapter(path, args), rollout_simulations, deep_simulations, deep_positions, leaf_batch, focus


def _example(split, board, moves, targets, value):
    slots = noble_slots(board)
    actions = action_indices(board, moves, slots)
    ordered = sorted(zip(actions, targets, strict=True))
    return (
        split,
        encode_entity_board(board),
        noble_entities(board, slots),
        tuple(action for action, _ in ordered),
        tuple(target for _, target in ordered),
        value,
    )


def _spread(positions, count, rng):
    for index in range(count):
        left = index * len(positions) // count
        right = (index + 1) * len(positions) // count
        yield positions[rng.randrange(left, right)]


def _stratified(buckets, budget, rng):
    groups = list(buckets.values())
    rng.shuffle(groups)
    counts = [0] * len(groups)
    for _ in range(min(budget, sum(map(len, groups)))):
        index = min((i for i, group in enumerate(groups) if counts[i] < len(group)), key=counts.__getitem__)
        counts[index] += 1
    for group, count in zip(groups, counts, strict=True):
        yield from _spread(group, count, rng)


def _rollout(case, deep, deep_positions, focus):
    seed, split = case
    board = new_game(seed=seed)
    rng = make_rng(SeedStream.DISTILL.derive(seed))
    examples, choices, mapped = defaultdict(list), 0, 0
    candidates = {}
    staged = bool(focus.stages)
    labeled = 0
    step = 0
    while board["phase"] != "finished" and step < 180:
        moves = legal_moves(board)
        targets, value, covered = yield board, moves, rng.getrandbits(31)
        stage = focus.stage(board) if staged else "all"
        if not staged or stage in focus.stages:
            if deep:
                if len(moves) > 1:
                    candidates.setdefault((stage, board["current_player"]), []).append((board, moves))
            else:
                choices += len(moves)
                mapped += covered
                labeled += 1
                if covered == len(moves):
                    examples[stage].append(_example(split, board, moves, targets, value))
        if rng.random() < 0.03:
            chosen = rng.randrange(len(moves))
        else:
            weights = targets if board["turn"] <= 8 else tuple(p**1.4 for p in targets)
            chosen = rng.choices(range(len(moves)), weights)[0]
        board = advance(board, moves[chosen])
        step += 1
    finished = board["phase"] == "finished"
    if not deep:
        return examples, choices, mapped, labeled, step, finished
    selector = make_rng(SeedStream.DEEP.derive(seed))
    positions = []
    if staged:
        for board, moves in _stratified(candidates, deep_positions, selector):
            positions.append((split, board, moves, selector.getrandbits(31)))
    else:
        for seat in (0, 1):
            seat_positions = candidates.get(("all", seat), ())
            count = min(len(seat_positions), (deep_positions + int(seat == seed % 2)) // 2)
            for board, moves in _spread(seat_positions, count, selector):
                positions.append((split, board, moves, selector.getrandbits(31)))
    return positions, step, finished


def _collect_games(cases):
    check_worker_cancelled()
    if _worker is None:
        raise RuntimeError("Collection worker is not initialized.")
    adapter, simulations, deep, deep_positions, leaf_batch, focus = _worker
    rollouts = {index: _rollout(case, deep, deep_positions, focus) for index, case in enumerate(cases)}
    active = [(index, next(rollout)) for index, rollout in rollouts.items()]
    completed = {}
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
    results = [completed[index] for index in range(len(cases))]
    examples = defaultdict(list)
    if not deep:
        games, choices, mapped, labeled, steps, finished = zip(*results, strict=True)
        for game in games:
            for stage, rows in game.items():
                examples[stage].extend(rows)
        return examples, sum(choices), sum(mapped), sum(labeled), sum(steps), sum(finished)
    pending, rollout_steps, finished = [], 0, 0
    for positions, steps, complete in results:
        pending.extend(positions)
        rollout_steps += steps
        finished += complete
    choices, mapped = 0, 0
    for start in range(0, len(pending), leaf_batch):
        check_worker_cancelled()
        batch = pending[start : start + leaf_batch]
        predictions = analyze_positions(adapter, [entry[1:] for entry in batch], simulations=deep)
        for (split, board, legal, _), (targets, value, covered) in zip(batch, predictions, strict=True):
            choices += len(legal)
            mapped += covered
            if covered == len(legal):
                stage = focus.stage(board) if focus.stages else "all"
                examples[stage].append(_example(split, board, legal, targets, value))
    return examples, choices, mapped, len(pending), rollout_steps, finished


def collect(args):
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    with run_lock(run / ".collect.lock"):
        _collect(args, run)


def _collect(args, run):
    requested = set(getattr(args, "stages", None) or ("all",))
    if "all" in requested and len(requested) > 1:
        raise ValueError("--stages all must be used on its own.")
    focus = _Focus(
        stages=tuple(stage for stage in _STAGES if stage in requested),
        midgame_turn=getattr(args, "midgame_turn", _Focus.midgame_turn),
        late_game_score=getattr(args, "late_game_score", _Focus.late_game_score),
    )
    stems = {stage: _EXAMPLE_STEMS[stage] for stage in focus.stages or ("all",)}
    paths = {stage: run / f"{stem}.jsonl.gz" for stage, stem in stems.items()}
    partials = {stage: run / f"{stem}.partial.jsonl.gz" for stage, stem in stems.items()}
    progress = run / "collection.resume.json"
    saved = json.loads(progress.read_text(encoding="utf-8")) if args.resume else None
    seed = run_seed(args.seed, saved["settings"]["seed"] if saved else None)
    if not args.resume and not args.overwrite and (progress.exists() or any(path.exists() for path in paths.values())):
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
    if focus.stages:
        settings["focus"] = dict(vars(focus), stages=list(focus.stages))
    if saved:
        if focus.stages and "focus" in saved["settings"] and "sizes" not in saved:
            raise ValueError("The saved run combined stage data. Use a new --run directory to collect separate files.")
        if saved["settings"] != settings:
            raise ValueError("Collection settings or adapter files changed since the saved run.")
    rng = make_rng(seed)
    seeds = rng.sample(range(2**31), args.games + args.validation_games)
    cases = [(seed, "train" if i < args.games else "validation") for i, seed in enumerate(seeds)]
    deep = args.deep_simulations
    group_size = args.rollout_batch
    work = [cases[i : i + group_size] for i in range(0, len(cases), group_size)]
    initializer = (args.adapter, args.adapter_arg, args.simulations, deep, args.deep_positions, args.search_batch, focus)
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
    if focus.stages:
        metrics["files"] = {path.name: {"train": 0, "validation": 0} for path in paths.values()}
    if saved is None:
        saved = {"settings": settings, "groups": 0, "sizes": dict.fromkeys(paths, 0), "metrics": metrics}
        write_json(progress, saved)
    if "sizes" not in saved:
        saved["sizes"] = {"all": saved.pop("size")}
    groups, sizes, metrics = saved["groups"], saved["sizes"], saved["metrics"]
    if not 0 <= groups <= len(work) or sizes.keys() != paths.keys() or any(size < 0 for size in sizes.values()):
        raise ValueError("Invalid saved collection position.")
    if groups < len(work):
        for stage, partial in partials.items():
            size = sizes[stage]
            if size and (not partial.is_file() or partial.stat().st_size < size):
                raise ValueError(f"{partial.name} is missing or shorter than the saved collection position.")
        with (
            ExitStack() as files,
            process_workers(args.threads, initializer=_start_source, initargs=initializer) as pool,
        ):
            streams = {}
            for stage, partial in partials.items():
                data = files.enter_context(partial.open("r+b" if partial.exists() else "w+b"))
                data.seek(sizes[stage])
                data.truncate()
                streams[stage] = data
            completed = min(groups * group_size, len(cases))
            for index, (item, result) in enumerate(
                work_results(pool, _collect_games, islice(work, groups, None), jobs=args.threads),
                groups + 1,
            ):
                records, choices, mapped, labeled, steps, finished = result
                previous = completed
                completed += len(item)
                for stage, data in streams.items():
                    rows = records.get(stage, ())
                    for sample in rows:
                        split = sample[0]
                        key = "training_examples" if split == "train" else "validation_examples"
                        metrics[key] += 1
                        if focus.stages:
                            metrics["files"][paths[stage].name][split] += 1
                    if rows or (completed == len(cases) and data.tell() == 0):
                        lines = "".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in rows)
                        data.write(gzip.compress(lines.encode("utf-8"), compresslevel=3, mtime=0))
                metrics["moves"] += choices
                metrics["mapped_moves"] += mapped
                metrics["steps"] += steps
                metrics["labeled_positions"] += labeled
                metrics["skipped_examples"] += labeled - sum(map(len, records.values()))
                metrics["finished_games"] += finished
                if completed // 25 != previous // 25 or completed == len(cases):
                    for stage, data in streams.items():
                        data.flush()
                        fsync(data.fileno())
                        sizes[stage] = data.tell()
                    write_json(progress, dict(saved, groups=index, sizes=sizes, metrics=metrics))
                    print(json.dumps(dict(event="collection", completed=completed, **metrics)), flush=True)
    if not focus.stages and not (metrics["training_examples"] and metrics["validation_examples"]):
        raise RuntimeError("Collection produced no usable examples for one or both data splits.")
    sources = {stage: partial if partial.exists() else paths[stage] for stage, partial in partials.items()}
    for stage, source in sources.items():
        if source.stat().st_size != sizes[stage]:
            raise ValueError(f"{source.name} size differs from the completed progress record.")
    for stage, source in sources.items():
        if source != paths[stage]:
            _replace_with_retry(source, paths[stage])
    write_json(run / "collection.json", metrics)


def example_manifest_path(path):
    manifest = path.with_name("collection.json")
    if path.name in _EXAMPLE_NAMES and manifest.is_file():
        return manifest
    return None


def example_counts(path):
    manifest = example_manifest_path(path)
    if manifest is not None:
        stats = json.loads(manifest.read_text(encoding="utf-8"))
        if "files" in stats:
            if path.name in stats["files"]:
                return stats["files"][path.name]
        elif path.name == "examples.jsonl.gz":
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
