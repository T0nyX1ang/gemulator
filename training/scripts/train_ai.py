"""Offline training CLI. All installed-runtime dependencies are standard library."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

# Also supports executing the frozen copy directly when the live AI changes.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.training import Gene, TrainingConfig, evaluate_run, initialize, load_run, status, train
from training.training_common import read_json
from training.training_matches import TrainingStopped


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Same-depth self-play evolution; separate frozen depth-4 evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "train"):
        command = commands.add_parser(name)
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--config", type=Path, help="TrainingConfig JSON, used only for a new run")
        command.add_argument("--initial", type=Path, help="Shared AIParams JSON or [first, second] policies")
        command.add_argument("--promotion-pairs", type=int, help="Fresh paired seeds against this generation's frozen champion before each seat update")
        command.add_argument("--promotion-alpha", type=float, help="Per-seat win-test p-value threshold; default 0.10 without seat correction")
        command.add_argument("--space", type=Path,
                             help="Optional mutation bounds JSON; omitted uses the built-in 43-dimension space, including integer jumps")
        command.add_argument("--depth", type=int, choices=(2, 3))
        command.add_argument("--generations", type=int, help="Target total completed generations, including a resumed run")
        command.add_argument("--population", type=int,
                             help="Total new candidates per generation; hybrid training splits this evenly between seats")
        command.add_argument("--optimizer", choices=("evolution", "hybrid_spsa"),
                             help="New runs default to independent-seat random/SPSA hybrid training")
        command.add_argument("--screen-pairs", type=int, nargs="+", help="Increasing cumulative screening seed counts")
        command.add_argument("--spsa-fraction", type=float, help="Candidate slots reserved for SPSA probes and guided proposals")
        command.add_argument("--spsa-probe-pairs", type=int, help="Paired independent seeds for each seat's +/- probes")
        command.add_argument("--spsa-learning-rate", type=float, help="Initial normalized SPSA learning rate")
        command.add_argument("--spsa-perturbation", type=float, help="Initial SPSA perturbation as a fraction of each parameter range")
        command.add_argument("--behavior-samples", type=int, help="Fixed diagnostic positions per seat; 0 disables diagnostics")
        command.add_argument("--jobs", type=int, help="Concurrent games")
        command.add_argument("--workers", type=int, help="AI search process limit per game, 1..8")
        command.add_argument("--seed", type=int)
        command.add_argument("--max-turns", type=int)
        if name == "train":
            command.add_argument("--resume", action="store_true")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluate.add_argument("--jobs", type=int)
    evaluate.add_argument("--workers", type=int)
    for name in ("status", "stop"):
        command = commands.add_parser(name)
        command.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(arguments)
    run = args.run.resolve()

    # Resume the saved rules/search/trainer without rewriting its snapshot.
    frozen = run / "frozen/training/scripts/train_ai.py"
    if not frozen.is_file():
        frozen = run / "frozen/scripts/train_ai.py"
    if args.command in ("train", "evaluate") and frozen.is_file() and Path(__file__).resolve() != frozen.resolve():
        process = subprocess.Popen([sys.executable, "-S", str(frozen), *arguments])
        try:
            return process.wait()
        except KeyboardInterrupt:
            (run / "STOP").touch(exist_ok=True)
            # The frozen trainer owns and reaps all its search workers.
            # Let its cancellation path save progress before this wrapper exits.
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                parser.exit(130, "Stop requested; the frozen trainer is still saving its checkpoint.\n")
            return 130
    try:
        if args.command in ("init", "train"):
            existing = (run / "manifest.json").exists()
            if existing:
                if args.command == "init" or not args.resume:
                    raise ValueError("Run already exists; use train --resume")
                if any(getattr(args, key) is not None for key in ("config", "initial", "space", "depth", "population", "optimizer", "seed", "max_turns", "promotion_pairs", "promotion_alpha", "screen_pairs", "spsa_fraction", "spsa_probe_pairs", "spsa_learning_rate", "spsa_perturbation", "behavior_samples")):
                    raise ValueError("Resume keeps the frozen configuration; only generations/jobs/workers may be overridden")
                load_run(run)
            else:
                if args.command == "train" and args.resume:
                    raise ValueError("No saved training run exists to resume")
                values = read_json(args.config) if args.config else {}
                values = {**values, **{key: getattr(args, key) for key in
                          ("depth", "generations", "population", "optimizer", "jobs", "workers", "seed", "max_turns", "promotion_pairs", "promotion_alpha", "screen_pairs", "spsa_fraction", "spsa_probe_pairs", "spsa_learning_rate", "spsa_perturbation", "behavior_samples") if getattr(args, key) is not None}}
                values.setdefault("optimizer", "hybrid_spsa")
                if values["optimizer"] == "hybrid_spsa":
                    population = values.setdefault("population", 24)
                    default_finalists = min(4, max(1, population // 2)) if type(population) is int else 4
                    defaults = {"screen_pairs": [4, 8, 16], "finalists": default_finalists,
                                "anchor_pairs": 16, "workers": 1, "jobs": min(12, os.cpu_count() or 1)}
                    for key, value in defaults.items():
                        values.setdefault(key, value)
                config = TrainingConfig.from_dict(values)
                initial = read_json(args.initial) if args.initial else None
                space = tuple(Gene(**entry) for entry in read_json(args.space)) if args.space else None
                initialize(run, config, initial, space)
            if args.command == "train":
                result = train(run, generations=args.generations, jobs=args.jobs, workers=args.workers, notify=emit)
                emit(status(run))
                return 130 if result["status"] == "stopped" else 0
            emit(status(run))
        elif args.command == "evaluate":
            report = evaluate_run(run, args.split, jobs=args.jobs, workers=args.workers)
            emit({key: value for key, value in report.items() if key != "models"})
        elif args.command == "status":
            emit(status(run))
        else:
            if not (run / "manifest.json").is_file():
                raise ValueError("Training run does not exist")
            (run / "STOP").touch(exist_ok=True)
            emit({"stop_requested": True, "run": str(run)})
    except (TrainingStopped, KeyboardInterrupt):
        emit({"status": "stopped", "run": str(run), "resume": "Repeat the command to continue completed-game progress"})
        return 130
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"Training error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
