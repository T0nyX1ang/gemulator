"""Fit an entity checkpoint to labeled positions from any compatible source."""

import json
from math import isfinite
from random import Random
from time import perf_counter

from gemulator.ai.backend.numpy_inference import load_numpy
from gemulator.ai.mcts.checkpoint import state_bytes
from gemulator.ai.training.data import example_counts, iter_examples
from gemulator.ai.training.files import atomic_write_bytes, write_json


def _prepare(paths, replay, replay_count, rng, *, max_examples=None):
    from gemulator.ai.backend.numpy_training import Dataset

    unique_paths = {path.resolve() for path in paths}
    if len(unique_paths) != len(paths):
        raise ValueError("Each primary dataset must be supplied once.")
    counts = {"train": 0, "validation": 0}
    file_counts = [example_counts(path) for path in paths]
    for file_count in file_counts:
        for split, count in file_count.items():
            counts[split] += count
    if min(counts.values()) <= 0:
        raise ValueError("The primary datasets must provide both training and validation examples.")
    discard = 0 if max_examples is None else max(0, counts["train"] - max_examples)
    counts["train"] -= discard
    primary_train_count = counts["train"]
    replay_samples = set()
    if replay:
        if replay.resolve() in unique_paths:
            raise ValueError("Replay examples must come from a separate dataset.")
        candidates = example_counts(replay)["train"]
        replay_samples = set(rng.sample(range(candidates), min(replay_count, candidates)))
        counts["train"] += len(replay_samples)
    splits = {split: Dataset(count) for split, count in counts.items()}
    sources = []
    for path, file_count in zip(paths, file_counts, strict=True):
        train_count = file_count["train"]
        indices = range(discard, train_count) if discard else None
        sources.append(iter_examples(path, indices, include_validation=True))
        discard = max(0, discard - train_count)
    if replay_samples:
        sources.append(iter_examples(replay, replay_samples))
    for source in sources:
        for split, state, example in source:
            dataset = splits[split]
            index = len(dataset.examples)
            if index >= counts[split]:
                raise ValueError(f"Too many {split} examples. Check the collection manifest.")
            dataset.append(state, example)
            if (index + 1) % 100_000 == 0:
                print(
                    json.dumps(
                        {
                            "event": "fit_prepared",
                            "split": split,
                            "completed": index + 1,
                            "total": counts[split],
                        }
                    ),
                    flush=True,
                )
    for split, count in counts.items():
        if len(splits[split].examples) != count:
            raise ValueError(f"Expected {count} {split} examples. Check the collection manifest.")
    return splits["train"], splits["validation"], primary_train_count


def _batches(data, indices, size, trainer, *, epoch=None):
    totals = {}
    count = 0
    interval = max(20_000, len(indices) // 20)
    next_report = interval
    started = perf_counter()
    for start in range(0, len(indices), size):
        rows = indices[start : start + size]
        metrics = trainer.batch(data, rows, training=epoch is not None)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value * len(rows)
        count += len(rows)
        if epoch is not None and count >= next_report:
            print(
                json.dumps(
                    {
                        "event": "fit_progress",
                        "epoch": epoch,
                        "completed": count,
                        "total": len(indices),
                        **{key: value / count for key, value in totals.items()},
                        "seconds": round(perf_counter() - started, 2),
                    }
                ),
                flush=True,
            )
            next_report += interval
    return {key: value / count for key, value in totals.items()}


def fit(args, *, select_initial=True, max_examples=None):
    if not isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Provide a positive learning rate.")
    if args.epochs == 0 and not args.initial:
        raise ValueError("Evaluation without fitted epochs requires --initial.")
    load_numpy(threads=1)
    from gemulator.ai.backend.numpy_training import Trainer, export_model, initialize

    weights, heads = initialize(args.seed, args.initial)
    paths = args.examples or [args.run / "examples.jsonl.gz"]
    prepared_at = perf_counter()
    train, validation, primary_count = _prepare(
        paths,
        args.replay,
        args.replay_count,
        Random(f"replay:{args.seed}"),
        max_examples=max_examples,
    )
    train_indices = list(range(len(train.examples))) + list(range(primary_count)) * (args.primary_repeat - 1)
    validation_indices = list(range(len(validation.examples)))
    metrics = {
        "history": [],
        "initialization": "checkpoint" if args.initial else "random",
        "training_examples": len(train.examples),
        "validation_examples": len(validation_indices),
        "replay_examples": len(train.examples) - primary_count,
        "samples_per_epoch": len(train_indices),
        "primary_repeat": args.primary_repeat,
        "datasets": [str(path) for path in paths],
        "replay_dataset": str(args.replay) if args.replay else None,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "initial_learning_rate": args.learning_rate,
        "preparation_seconds": round(perf_counter() - prepared_at, 2),
    }
    rng = Random(args.seed)
    best = float("inf")
    started = perf_counter()
    output = args.run / "checkpoint.json.gz"
    with Trainer(weights, heads, args.learning_rate, args.threads) as trainer:
        for epoch in range(args.epochs + 1):
            training = None
            if epoch:
                rng.shuffle(train_indices)
                training = _batches(train, train_indices, args.batch_size, trainer, epoch=epoch)
                trainer.optimizer.learning_rate = args.learning_rate * (0.2 + 0.8 * (1 - epoch / args.epochs))
            result = _batches(validation, validation_indices, args.batch_size, trainer)
            objective = result["policy_kl"] + result["value_mse"]
            if args.epochs and (epoch or (args.initial and select_initial)) and objective < best:
                best = objective
                metrics["selected_epoch"] = epoch
                atomic_write_bytes(output, state_bytes(export_model(weights, heads)))
            point = {"epoch": epoch, "training": training, "validation": result, "seconds": round(perf_counter() - started, 2)}
            metrics["history"].append(point)
            write_json(args.run / "fit.json", metrics)
            print(json.dumps(dict(event="fit", **point)), flush=True)
