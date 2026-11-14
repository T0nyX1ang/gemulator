"""Single-parameter sensitivity CLI; all dependencies are Python stdlib."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.sensitivity import SensitivityConfig, execute, initialize, json_input, load_run
from training.sensitivity_report import write_report
from training.training import DEFAULT_SPACE, Gene, run_lock
from training.training_common import read_json


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def optional_seed(value):
    return None if value.lower() in ("none", "null") else int(value)


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="One coefficient at a time; paired win-rate sensitivity against frozen best")
    commands = parser.add_subparsers(dest="command", required=True)
    creation = ("baseline", "space", "parameters", "pairs", "depth", "seats", "small", "medium", "seed", "max_turns")
    for name in ("init", "run"):
        command = commands.add_parser(name)
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--baseline", type=Path, help="Default: config/ai_params_best.json")
        command.add_argument("--space", type=Path, help="Default: training/config/ai_training_space.json (43 bounded numeric parameters)")
        command.add_argument("--parameters", "--params", nargs="+", help="Optional subset, e.g. gold_value token_soft_cap")
        command.add_argument("--pairs", type=int, help="Seeds / games per tested seat and variant; default 32")
        command.add_argument("--depth", type=int, choices=(1, 2, 3, 4), help="Both players use full-depth search; default 2")
        command.add_argument("--seats", choices=("both", "first", "second"), help="Default both, with independent per-seat statistics")
        command.add_argument("--small", type=float, help="Fraction of distance toward a bound; default 0.10")
        command.add_argument("--medium", type=float, help="Fraction of distance toward a bound; default 0.35")
        command.add_argument("--seed", type=optional_seed, help="Integer or None; omitted/None uses system randomness")
        command.add_argument("--max-turns", type=int, help="Unfinished-game cutoff; default 600")
        command.add_argument("--jobs", type=int, help="Concurrent games; default min(12, logical CPU count)")
        command.add_argument("--workers", type=int, help="Search process limit per game; default 1")
        if name == "run":
            command.add_argument("--resume", action="store_true", help="Keep frozen best, bounds, seeds, and source code")
    for name in ("status", "report", "stop"):
        command = commands.add_parser(name)
        command.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(arguments)
    run = args.run.resolve()
    frozen = run / "frozen/training/scripts/sensitivity_ai.py"
    if not frozen.is_file():
        frozen = run / "frozen/scripts/sensitivity_ai.py"
    if args.command in ("run", "report") and frozen.is_file() and Path(__file__).resolve() != frozen.resolve():
        process = subprocess.Popen([sys.executable, "-S", str(frozen), *arguments],
                                   stdout=sys.stdout, stderr=sys.stderr,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            return process.wait()
        except KeyboardInterrupt:
            (run / "STOP").touch(exist_ok=True)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                parser.exit(130, "Stop requested; the saved evaluator is still saving progress.\n")
            return 130
    try:
        if args.command in ("init", "run"):
            existing = (run / "manifest.json").is_file()
            if existing:
                if args.command == "init" or not args.resume:
                    raise ValueError("Run exists; use run --resume")
                # None is an explicit seed choice as well; do not accept it as
                # an accidental request to reroll an existing experiment.
                if any(getattr(args, name) is not None for name in creation) or any(value == "--seed" or value.startswith("--seed=") for value in arguments):
                    raise ValueError("Resume preserves all experiment settings; only jobs/workers may change")
                load_run(run)
            else:
                if args.command == "run" and args.resume:
                    raise ValueError("No saved sensitivity experiment exists to resume")
                values = {name: getattr(args, name) for name in
                          ("pairs", "depth", "small", "medium", "max_turns", "seed", "jobs", "workers") if getattr(args, name) is not None}
                values["seats"] = {None: (0, 1), "both": (0, 1), "first": (0,), "second": (1,)}[args.seats]
                config = SensitivityConfig(**values)
                path = args.space or ROOT / "training/config/ai_training_space.json"
                space = tuple(Gene(**entry) for entry in json_input(path)) if path.is_file() or args.space else DEFAULT_SPACE
                if args.parameters:
                    if len(set(args.parameters)) != len(args.parameters):
                        raise ValueError("Parameter subset contains duplicates")
                    by_path = {gene.path: gene for gene in space}
                    unknown = set(args.parameters) - by_path.keys()
                    if unknown:
                        raise ValueError("Parameters not in space: " + ", ".join(sorted(unknown)))
                    space = tuple(by_path[path] for path in args.parameters)
                manifest, plan = initialize(run, config, space=space, baseline_path=args.baseline)
                emit({"event": "sensitivity_initialized", "run": str(run), "baseline": manifest["baseline"]["model_id"], **plan["cost"]})
            if args.command == "run":
                state = execute(run, jobs=args.jobs, workers=args.workers, notify=emit)
                return 130 if state["status"] == "stopped" else 0
        elif args.command == "report":
            with run_lock(run):
                summary = write_report(run)
            emit({"event": "report_written", "completed_games": summary["completed_games"], "report": str(run / "report.md")})
        elif args.command == "stop":
            load_run(run)
            (run / "STOP").touch(exist_ok=True)
            emit({"event": "stop_requested", "run": str(run)})
        else:
            manifest, state = load_run(run)
            progress = read_json(run / "progress.json") if (run / "progress.json").is_file() else None
            emit({"run": str(run), "status": state["status"], "baseline": manifest["baseline"]["model_id"],
                  "plan": read_json(run / "plan.json"), "last_progress": progress, "wall_seconds": state["wall_seconds"]})
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.exit(2, f"Sensitivity error: {exc}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
