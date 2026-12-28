"""Train the entity model through distillation or MCTS self-play and run paired arenas."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _nonnegative(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return value


def _seed(value):
    return None if value.lower() == "null" else _nonnegative(value)


def _adapter(parser, *, required=False):
    parser.add_argument("--adapter", type=Path, required=required, help="Python file that provides create_adapter(*args)")
    parser.add_argument("--adapter-arg", action="append", default=[], help="Positional argument passed to the adapter factory")


def _threads(parser, help_text, *, processes=False):
    from gemulator.ai.training.workers import default_threads

    parser.add_argument(
        "--threads", type=_positive, default=default_threads(processes=processes), help=f"{help_text} (default: %(default)s)"
    )
    if processes:
        parser.add_argument("--jobs", dest="threads", type=_positive, default=argparse.SUPPRESS, help=argparse.SUPPRESS)


def main(argv=None):
    from gemulator.ai.training.data import add_focus_arguments
    from gemulator.ai.training.evolve import add_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect", help="Generate train/validation positions from disjoint seeded games")
    _adapter(collect, required=True)
    collect.add_argument("--games", type=_positive, default=480)
    collect.add_argument("--validation-games", type=_positive, default=48)
    collect.add_argument("--simulations", type=_nonnegative, default=0, help="Simulation budget passed to the adapter")
    collect.add_argument(
        "--deep-simulations", type=_nonnegative, default=0, help="Relabel a small set from each rollout at this budget"
    )
    collect.add_argument(
        "--deep-positions", type=_positive, default=4, help="Deep labels per game, spread across stages and seats"
    )
    collect.add_argument(
        "--search-batch", type=_positive, default=12, help="Maximum simultaneous roots in a deep teacher batch"
    )
    collect.add_argument("--rollout-batch", type=_positive, default=4, help="Concurrent games per data collection process")
    add_focus_arguments(collect, _positive)
    _threads(collect, "Maximum number of data collection processes", processes=True)
    collect_mode = collect.add_mutually_exclusive_group()
    collect_mode.add_argument("--overwrite", action="store_true")
    collect_mode.add_argument("--resume", action="store_true", help="Continue from the saved collection batches")
    fit = commands.add_parser("fit", help="Fit the entity checkpoint to labeled positions")
    fit.add_argument("--epochs", type=_nonnegative, default=8, help="Use zero with --initial to evaluate a checkpoint")
    fit.add_argument("--batch-size", type=_positive, default=64)
    _threads(fit, "Maximum number of NumPy fitting threads")
    fit.add_argument("--learning-rate", type=float, default=0.0005)
    fit.add_argument("--initial", type=Path, help="Continue from a trained entity checkpoint")
    fit.add_argument(
        "--examples", type=Path, action="append", help="Read a dataset from another run. Repeat to combine datasets"
    )
    fit.add_argument("--replay", type=Path, help="Mix in training positions from a separate collection")
    fit.add_argument("--replay-count", type=_positive, default=8192, help="Maximum training positions sampled from replay")
    fit.add_argument("--primary-repeat", type=_positive, default=1, help="Weight primary positions more heavily than replay")
    fit.add_argument("--resume", action="store_true", help="Restore the latest saved epoch and AdamW state")
    arena = commands.add_parser("arena", help="Compare the fitted model over paired openings")
    _adapter(arena)
    arena.add_argument("--pairs", type=_positive, default=4)
    arena.add_argument(
        "--simulations", type=_positive, default=64, help="Opponent budget, also used by the student by default"
    )
    arena.add_argument("--student-simulations", type=_positive, help="Override the student's simulation budget")
    arena.add_argument(
        "--arena-mode",
        choices=("mcts", "full"),
        default="mcts",
        help="MCTS only (default), or live play with strict win proofs and MCTS",
    )
    arena.add_argument("--leaf-batch-size", type=_positive, help="Set the native MCTS leaf batch size")
    arena.add_argument("--chance-alpha", type=float, help="Offline MCTS widening exponent (default 0, full mode requires 0)")
    arena.add_argument("--prior-temperature", type=float, help="Student root prior temperature (positive, 1 disables)")
    arena.add_argument("--dirichlet-alpha", type=float, help="Student root Dirichlet concentration (default 0.3)")
    arena.add_argument("--dirichlet-epsilon", type=float, help="Student root Dirichlet fraction (0 to 1, default 0)")
    _threads(arena, "Maximum number of simultaneous game processes", processes=True)
    arena.add_argument("--opponent", choices=("adapter", "reference"), help="Defaults to the supplied opponent type")
    arena.add_argument("--checkpoint", type=Path, help="Evaluate this checkpoint and save results in --run")
    arena.add_argument("--reference", type=Path, help="Native opponent with a Gemulator checkpoint")
    arena.add_argument("--resume", action="store_true", help="Continue a matching arena from completed games")
    evolve = commands.add_parser("evolve", help="Generate self-play targets, fit a candidate, and challenge the champion")
    add_arguments(evolve, _positive)
    for command in (fit, evolve):
        command.add_argument(
            "--checkpoint-format",
            choices=("json.gz", "bin.gz"),
            help="Model checkpoint format for a new run (default: json.gz)",
        )
    for command in (collect, fit, arena, evolve):
        command.add_argument("--run", type=Path, required=True)
        command.add_argument(
            "--seed",
            type=_seed,
            help="Opening or training seed. Omit it or use null for system randomness in a new run "
            "and to reuse the saved seed on resume.",
        )
        command.add_argument(
            "--deps", type=Path, action="append", default=[], help="Add an existing offline dependency directory"
        )
    args = parser.parse_args(argv)
    sys.path.extend(str(path.resolve()) for path in args.deps)
    try:
        if args.command == "collect":
            from gemulator.ai.training.data import collect as run
        elif args.command == "fit":
            from gemulator.ai.training.fit import fit as run
        elif args.command == "evolve":
            from gemulator.ai.training.evolve import evolve as run
        else:
            from gemulator.ai.training.arena import arena as run
        run(args)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Entity training error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
