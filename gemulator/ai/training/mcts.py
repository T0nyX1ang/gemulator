"""Self-play, supervised updates, and a seat-swapped arena for the MCTS model."""

import argparse
import json
import math
import random
import struct
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from queue import SimpleQueue
from threading import local
from time import perf_counter

from gemulator import engine
from gemulator.ai.mcts.board import symmetries
from gemulator.ai.mcts.checkpoint import DEFAULT_MODEL, read_state, state_bytes
from gemulator.ai.mcts.policy import Model
from gemulator.ai.mcts.search import MCTSSearch, SearchSettings, outcome, terminal_winners
from gemulator.ai.training.files import atomic_write_bytes, write_json
from gemulator.ai.training.optimization import AdamW, TrainingExample
from gemulator.ai.training.products import ParallelProducts
from gemulator.rules import advance

_LENGTH = struct.Struct("<I")
_REPLAY_MAGIC = b"MCTSR1\n"


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    games: int = 300
    history_iterations: int = 3
    max_examples: int = 1_666_666
    epochs: int = 2
    batch_size: int = 32
    learning_rate: float = 1e-5
    q_weight: float = 0.837
    augmentation: bool = True
    arena_games: int = 30
    update_threshold: float = 0.6
    stop_after_failures: int = 3
    dropout: float = 0.403
    parallel_inferences: int = 1

    def __post_init__(self):
        positive = (
            self.games,
            self.history_iterations,
            self.max_examples,
            self.epochs,
            self.batch_size,
            self.parallel_inferences,
        )
        counts = (*positive, self.arena_games, self.stop_after_failures)
        if (
            any(type(n) is not int for n in counts)
            or min(positive) < 1
            or self.arena_games < 0
            or self.arena_games % 2
            or self.stop_after_failures < 0
        ):
            raise ValueError("Invalid MCTS training sizes; arena games must be an even number.")
        values = (self.learning_rate, self.q_weight, self.update_threshold, self.dropout)
        if (
            any(not math.isfinite(n) for n in values)
            or self.learning_rate <= 0
            or self.q_weight < 0
            or not 0 <= self.update_threshold <= 1
            or not 0 <= self.dropout < 1
        ):
            raise ValueError("Invalid MCTS optimizer, dropout, or arena settings.")


def _pack(example):
    payload = [example.board.hex(), example.actions, example.policy, example.outcome, example.q]
    return zlib.compress(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(), 1)


def _unpack(data):
    board, actions, policy, expected, q = json.loads(zlib.decompress(data))
    if not actions or type(actions[0]) is not int:
        raise ValueError("MCTS training samples must use complete-action IDs.")
    return TrainingExample(bytes.fromhex(board), tuple(actions), tuple(policy), tuple(expected), tuple(q))


def _write_examples(path, examples):
    buffer = bytearray(_REPLAY_MAGIC)
    for example in examples:
        buffer.extend(_LENGTH.pack(len(example)))
        buffer.extend(example)
    atomic_write_bytes(path, buffer)


def _read_examples(path):
    data = path.read_bytes()
    if not data.startswith(_REPLAY_MAGIC):
        raise ValueError(f"Unknown MCTS replay format at {path}.")
    examples = []
    index = len(_REPLAY_MAGIC)
    while index < len(data):
        if index + _LENGTH.size > len(data):
            raise ValueError(f"Truncated MCTS replay at {path}.")
        (size,) = _LENGTH.unpack_from(data, index)
        index += _LENGTH.size
        if not size or index + size > len(data):
            raise ValueError(f"Invalid MCTS example length at {path}.")
        examples.append(data[index : index + size])
        index += size
    return examples


def play_match(seed, models, search_settings, *, candidate_seat=0, selfplay=False, augment=True):
    """Play one real deal. Policy targets are saved only on full-search turns."""
    started = perf_counter()
    game = engine.new_game(seed=seed)
    agents = models if candidate_seat == 0 else models[::-1]
    rng = random.Random(f"mcts-search:{seed}")
    trees = tuple(
        MCTSSearch(model, settings=search_settings, seed=rng.getrandbits(64), selfplay=selfplay, noble_order=game["nobles"])
        for model in agents
    )
    winners, samples, turns = (), [], 0
    full_moves = 0
    while not winners:
        seat = game["current_player"]
        view = engine.snapshot(game, seat)
        temperature = None if selfplay else search_settings.arena_temperature(turns + 1)
        result = trees[seat].search(
            view, temperature=temperature, details=False, greedy=not selfplay and search_settings.arena_temperature_turns >= 0
        )
        if selfplay and result.full_search:
            full_moves += 1
            samples.append((seat, result.board, result.action_specs, result.policy_target, result.q))
        game = advance(game, result.decision.action)
        turns = sum(player["turns"] for player in game["players"])
        winners = terminal_winners(game, search_settings.max_turns)
    examples = []
    for seat, board, actions, target, q in samples:
        expected = outcome(winners, seat)
        positions = symmetries(board, actions) if augment else ((board, actions),)
        examples.extend(_pack(TrainingExample(encoded, specs, target, expected, q)) for encoded, specs in positions)
    result = {
        "seed": seed,
        "candidate_seat": candidate_seat,
        "scores": [engine.score(p) for p in game["players"]],
        "winners": list(winners),
        "turns": turns,
        "turn_cap": game["phase"] != "finished",
        "full_search_moves": full_moves,
        "examples": len(examples),
        "seconds": round(perf_counter() - started, 3),
    }
    return result, examples


def _start_worker(models, settings, selfplay, augment):
    global _worker_options
    _worker_options = (models, settings, selfplay, augment)


def _worker(case):
    models, settings, selfplay, augment = _worker_options
    seed, seat = case
    return play_match(seed, models, settings, candidate_seat=seat, selfplay=selfplay, augment=augment)


class _BatchedPredictor:
    """Group one leaf from each active self-play game into one forward pass."""

    def __init__(self, model):
        self.model = model
        self.requests = SimpleQueue()
        self.replies = local()

    def predict_actions(self, board, actions):
        reply = getattr(self.replies, "queue", None)
        if reply is None:
            reply = self.replies.queue = SimpleQueue()
        # Each game waits for one result before submitting its next position.
        self.requests.put(((board, actions), reply))
        result = reply.get()
        if isinstance(result, Exception):
            raise result
        return result

    def serve(self, active):
        while active:
            positions, callers = [], []
            while len(positions) < active:
                request = self.requests.get()
                if request is None:
                    active -= 1
                else:
                    position, result = request
                    positions.append(position)
                    callers.append(result)
            if callers:
                try:
                    predictions = self.model.predict_actions_batch(positions)
                    if len(predictions) != len(callers):
                        raise RuntimeError("MCTS did not return one prediction per position.")
                except Exception as error:
                    for caller in callers:
                        caller.put(error)
                else:
                    for caller, prediction in zip(callers, predictions, strict=True):
                        caller.put(prediction)

    def play(self, seed, settings, augment):
        try:
            return play_match(seed, (self, self), settings, selfplay=True, augment=augment)
        finally:
            self.requests.put(None)


def _play_batch(cases, model, settings, augment):
    if len(cases) == 1:
        return [play_match(cases[0][0], (model, model), settings, selfplay=True, augment=augment)]
    predictor = _BatchedPredictor(model)
    with ThreadPoolExecutor(max_workers=len(cases) + 1) as pool:
        server = pool.submit(predictor.serve, len(cases))
        games = [pool.submit(predictor.play, seed, settings, augment) for seed, _ in cases]
        server.result()
        return [game.result() for game in games]


def _batch_worker(cases):
    models, settings, _, augment = _worker_options
    return _play_batch(cases, models[0], settings, augment)


def _balanced_batches(cases, jobs, limit):
    # Reduce the tail without changing the seed order or batch-size limit.
    capacity = jobs * limit
    waves = (len(cases) + capacity - 1) // capacity
    count = min(len(cases), jobs * waves)
    if not count:
        return []
    size, extra = divmod(len(cases), count)
    batches, start = [], 0
    for i in range(count):
        stop = start + size + (i < extra)
        batches.append(cases[start:stop])
        start = stop
    return batches


def _run_matches(cases, models, settings, jobs, *, selfplay=False, augment=True, parallel_inferences=1):
    if selfplay and parallel_inferences > 1:
        if jobs > 1 and getattr(models[0], "backend", None) == "numpy":
            batches = _balanced_batches(cases, jobs, parallel_inferences)
        else:
            batches = [cases[i : i + parallel_inferences] for i in range(0, len(cases), parallel_inferences)]
        if jobs == 1 or len(batches) <= 1:
            for batch in batches:
                yield from _play_batch(batch, models[0], settings, augment)
        else:
            with ProcessPoolExecutor(
                max_workers=min(jobs, len(batches)), initializer=_start_worker, initargs=(models, settings, selfplay, augment)
            ) as pool:
                for batch in pool.map(_batch_worker, batches):
                    yield from batch
        return
    if jobs == 1 or len(cases) <= 1:
        for seed, seat in cases:
            yield play_match(seed, models, settings, candidate_seat=seat, selfplay=selfplay, augment=augment)
        return
    # Install each model once per worker; tasks carry only their opening seeds.
    with ProcessPoolExecutor(
        max_workers=min(jobs, len(cases)), initializer=_start_worker, initargs=(models, settings, selfplay, augment)
    ) as pool:
        yield from pool.map(_worker, cases)


def one_cycle(step, total, maximum):
    first_end = 0.3 * total - 1
    initial = maximum / 25
    if step <= first_end:
        gain = (1 - math.cos(math.pi * step / first_end)) / 2 if first_end else 1
        return initial + gain * (maximum - initial), 0.95 - 0.10 * gain
    mix = (1 - math.cos(math.pi * (step - first_end) / (total - 1 - first_end))) / 2
    return maximum + mix * (initial / 10_000 - maximum), 0.85 + 0.10 * mix


def fit_weights(model, examples, settings, seed, *, jobs=1):
    """Train the model's trainable weights with AdamW and shuffled minibatches."""
    if not examples:
        raise ValueError("MCTS training needs full-search examples.")
    if type(jobs) is not int or jobs < 1:
        raise ValueError("MCTS training jobs must be a positive integer.")
    rng = random.Random(seed)
    optimizer = AdamW(model)
    batches = max(1, len(examples) // settings.batch_size)
    total_steps = batches * settings.epochs
    order = list(range(len(examples)))
    losses = {"policy": 0.0, "value": 0.0}
    pool = (
        ParallelProducts(jobs, min(len(examples), settings.batch_size))
        if jobs > 1 and model.backend == "python"
        else nullcontext()
    )
    arrays = nullcontext()
    if model.backend == "numpy":
        from gemulator.ai.backend.numpy_training import parameter_arrays

        arrays = parameter_arrays(model)
    with pool as products, arrays:
        for _ in range(settings.epochs):
            rng.shuffle(order)
            for batch in range(batches):
                start = batch * settings.batch_size
                samples = [_unpack(examples[i]) for i in order[start : start + settings.batch_size]]
                loss = model.gradients(samples, q_weight=settings.q_weight, rng=rng, products=products)
                for name in losses:
                    losses[name] += loss[name]
                rate, beta1 = one_cycle(optimizer.step_number, total_steps, settings.learning_rate)
                optimizer.step(rate, beta1)
    return {name: value / total_steps for name, value in losses.items()}


def _arena(rng, pairs, models, settings, jobs, report):
    cases = [(seed, seat) for seed in (rng.getrandbits(64) for _ in range(pairs)) for seat in (0, 1)]
    games = []
    by_seat = [{"wins": 0, "losses": 0, "draws": 0} for _ in range(2)]
    for result, _ in _run_matches(cases, models, settings, jobs):
        seat = result["candidate_seat"]
        winners = result["winners"]
        label = "draws" if len(winners) == 2 else "wins" if winners == [seat] else "losses"
        by_seat[seat][label] += 1
        games.append(result)
        report(result)
    totals = {key: sum(seat[key] for seat in by_seat) for key in by_seat[0]}
    decisive = totals["wins"] + totals["losses"]
    return {**totals, "decisive_win_rate": totals["wins"] / decisive if decisive else None, "by_seat": by_seat, "games": games}


def _emit(event, **data):
    print(json.dumps({"event": event, **data}, ensure_ascii=False, allow_nan=False), flush=True)


def _settings(cls, args, saved=None):
    saved = saved or {}
    values = {field.name: saved[field.name] for field in fields(cls) if field.name in saved}
    values.update(
        {field.name: getattr(args, field.name) for field in fields(cls) if getattr(args, field.name, None) is not None}
    )
    return cls(**values)


def train(args):
    checkpoint = args.run / "checkpoint.json.gz"
    if args.resume:
        if args.initial is not None:
            raise ValueError("Use the saved checkpoint, or start a new MCTS run with --initial.")
        state = read_state(checkpoint)
        if not isinstance(state, dict) or state.get("schema") != "mcts-run-1":
            raise ValueError("Invalid MCTS training checkpoint.")
        champion = Model.from_dict(state, backend=args.backend)
        training = _settings(TrainingSettings, args, state["training"])
        search = _settings(SearchSettings, args, state["search"])
        if args.seed is not None and args.seed != state["seed"]:
            raise ValueError("A resumed MCTS run uses its stored seed.")
    else:
        if checkpoint.exists():
            raise ValueError("This run already exists. Use --resume to continue it.")
        seed = args.seed if args.seed is not None else random.SystemRandom().getrandbits(64)
        initial = read_state(args.initial if args.initial is not None else DEFAULT_MODEL)
        champion = Model.from_dict(initial, backend=args.backend)
        training = _settings(TrainingSettings, args, dict(initial.get("training", {}), dropout=champion.dropout))
        search = _settings(SearchSettings, args, initial.get("search"))
        state = {
            "schema": "mcts-run-1",
            "seed": seed,
            "iterations": [],
            "replay": [],
            "consecutive_failures": 0,
            "training": asdict(training),
            "search": asdict(search),
            "model": champion.to_dict(),
        }
        atomic_write_bytes(checkpoint, state_bytes(state))

    history = state["iterations"]
    start = len(history) + 1
    target = args.iterations if args.iterations is not None else start
    if target < len(history):
        raise ValueError("--iterations is the target total of completed iterations.")
    replay = (
        []
        if args.forget_examples
        else [(generation, _read_examples(args.run / f"examples-{generation}.mctsr")) for generation in state["replay"]]
    )
    for iteration in range(start, target + 1):
        rng = random.Random(f"mcts-training:{state['seed']}:{iteration}")
        cases = [(rng.getrandbits(64), 0) for _ in range(training.games)]
        _emit(
            "iteration_started",
            iteration=iteration,
            games=training.games,
            jobs=args.jobs,
            backend=args.backend,
            policy=champion.schema,
            policy_width=champion.policy_width,
            policy_outputs=champion.action_size,
            selfplay_source="champion",
        )
        selfplay_start = perf_counter()
        games, examples = [], []
        for result, records in _run_matches(
            cases,
            (champion, champion),
            search,
            args.jobs,
            selfplay=True,
            augment=training.augmentation,
            parallel_inferences=training.parallel_inferences,
        ):
            games.append(result)
            examples.extend(records)
            _emit("selfplay_finished", iteration=iteration, **result)

        examples = examples[-training.max_examples :]
        _write_examples(args.run / f"examples-{iteration}.mctsr", examples)
        replay = [*replay, (iteration, examples)][-training.history_iterations :]
        window = [example for _, batch in replay for example in batch][-training.max_examples :]
        seconds = {"selfplay": round(perf_counter() - selfplay_start, 3), "fit": 0.0, "arena": 0.0}
        loss = arena = accepted = None
        if window:
            candidate = deepcopy(champion)
            candidate._inference = None
            candidate.dropout = training.dropout
            _emit("fit_started", iteration=iteration, examples=len(window), epochs=training.epochs, jobs=args.jobs)
            fit_start = perf_counter()
            loss = fit_weights(candidate, window, training, rng.getrandbits(64), jobs=args.jobs)
            seconds["fit"] = round(perf_counter() - fit_start, 3)
            _emit("fit_finished", iteration=iteration, loss=loss, seconds=seconds["fit"])
            if training.arena_games:
                arena_start = perf_counter()
                arena = _arena(
                    rng,
                    training.arena_games // 2,
                    (candidate, champion),
                    search,
                    args.jobs,
                    lambda result, number=iteration: _emit("arena_game_finished", iteration=number, **result),
                )
                seconds["arena"] = round(perf_counter() - arena_start, 3)
                rate = arena["decisive_win_rate"]
                accepted = rate is not None and rate >= training.update_threshold
            else:
                accepted = True
            if accepted:
                champion = candidate
            state["consecutive_failures"] = 0 if accepted else state["consecutive_failures"] + 1
        summary = {
            "iteration": iteration,
            "new_examples": len(examples),
            "examples": len(window),
            "loss": loss,
            "arena": arena,
            "accepted": accepted,
            "games": games,
            "seconds": seconds,
            "selfplay_source": "champion",
        }
        history.append(summary)
        state.update(
            model=champion.to_dict(),
            replay=[generation for generation, _ in replay],
            training=asdict(training),
            search=asdict(search),
        )
        atomic_write_bytes(checkpoint, state_bytes(state))
        _emit("iteration_finished", **{key: value for key, value in summary.items() if key != "games"})
        if training.stop_after_failures and state["consecutive_failures"] >= training.stop_after_failures:
            break
    _emit("training_finished", iterations=len(history), checkpoint=str(checkpoint))


def evaluate(args):
    state = read_state(args.weights)
    model = Model.from_dict(state, backend=args.backend)
    opponent = Model.load(args.opponent_weights, backend=args.backend)
    opponent_name = str(args.opponent_weights)
    settings = _settings(SearchSettings, args, state.get("search"))
    seed = args.seed if args.seed is not None else random.SystemRandom().getrandbits(64)
    report = _arena(
        random.Random(seed),
        args.pairs,
        (model, opponent),
        settings,
        args.jobs,
        lambda result: _emit("game_finished", **result),
    )
    summary = {"seed": seed, "candidate": str(args.weights), "opponent": opponent_name, "settings": asdict(settings), **report}
    if args.output is not None:
        write_json(args.output, summary)
    _emit("evaluation_finished", **summary)


def _positive(string):
    number = int(string)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def _add_settings(parser, cls):
    for field in fields(cls):
        option = "--" + field.name.replace("_", "-")
        kind = type(field.default)
        if kind is bool:
            parser.add_argument(option, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(option, type=kind, default=None, help=f"Default: {field.default}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training, evaluation = commands.add_parser("train"), commands.add_parser("evaluate")
    for command in (training, evaluation):
        command.add_argument("--seed", type=int)
        help_text = "Maximum processes for games and network updates." if command is training else "Concurrent games."
        command.add_argument("--jobs", type=_positive, default=1, help=help_text)
        command.add_argument(
            "--backend",
            choices=("python", "numpy"),
            default="python",
            help="Choose the standard-library or optional NumPy network backend.",
        )
        _add_settings(command, SearchSettings)
    _add_settings(training, TrainingSettings)
    training.add_argument("--run", type=Path, required=True)
    training.add_argument("--initial", type=Path, help="Gemulator checkpoint (defaults to the bundled model).")
    training.add_argument("--resume", action="store_true")
    training.add_argument("--forget-examples", action="store_true", help="Clear the saved sample window when resuming.")
    training.add_argument("--iterations", type=_positive, help="Target total of completed iterations.")
    evaluation.add_argument("--weights", type=Path, required=True)
    evaluation.add_argument("--pairs", type=_positive, default=4)
    evaluation.add_argument("--output", type=Path)
    evaluation.add_argument("--opponent-weights", type=Path, default=DEFAULT_MODEL)
    try:
        args = parser.parse_args(argv)
        (train if args.command == "train" else evaluate)(args)
    except (OSError, ValueError, zlib.error) as error:
        print(f"MCTS: {error}", file=sys.stderr)
        return 1
    return 0
