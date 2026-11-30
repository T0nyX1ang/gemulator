"""Balanced sampled root searches on bounded standard-library worker processes.

Workers receive sampled states only, never the real server game. Each invocation
owns its children and drains their pipes; cancellation terminates and reaps them.
"""

import gc
import importlib.util
import os
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Queue
from threading import Lock
from time import process_time

from ..compat import json
from ..compat import merge_maps as _merge_maps
from . import __file__ as package_file
from .parallel import WorkerError, counters, prepare_search, root_score, root_tasks, validate_result

_group_lock = Lock()


def worker_limit():
    """Match the browser's ceil(75% of logical cores) default worker budget."""
    logical = max(1, os.cpu_count() or 1)
    try:
        configured = os.environ.get("gemulator_ai_workers")
        requested = (logical * 3 + 3) // 4 if configured is None else int(configured)
    except ValueError:
        return 0
    return max(0, min(requested, logical))


def available():
    return worker_limit() >= 2


def _worker_command():
    if getattr(sys, "frozen", False):
        # sys.executable is the bundled app, rather than a Python interpreter.
        return [sys.executable, "--ai-worker"]
    return [sys.executable, "-S", "-m", __package__ + ".native"]


@contextmanager
def _slot(search):
    while not _group_lock.acquire(timeout=0.025):
        search.check()
    try:
        search.check()
        yield
    finally:
        _group_lock.release()


def _receive(process):
    line = process.stdout.readline()
    if not line:
        raise WorkerError("Search worker exited without a result")
    try:
        result = json.loads(line)
        if not isinstance(result, dict):
            raise WorkerError("Invalid search worker message")
        return result
    except ValueError as exc:
        raise WorkerError(f"Invalid worker response: {line[:200]}") from exc


def _send(process, message):
    process.stdin.write(json.dumps(message, allow_nan=False) + "\n")
    process.stdin.flush()


def _drive(process, payload, queues, preferred):
    """Keep a process and its search caches alive while it takes root jobs."""
    records = []
    try:
        _send(process, payload)
        while True:
            task = None
            # Favor the same sampled world for cache locality, then steal work
            # from any world whose queue has not yet been drained.
            for world in (preferred,) + tuple(sorted((i for i in range(len(queues)) if i != preferred), key=lambda i: queues[i].qsize(), reverse=True)):
                try:
                    task = queues[world].get_nowait()
                    preferred = world
                    break
                except Empty:
                    pass
            if task is None:
                break
            _send(process, {"world": preferred, "index": task})
            result = _receive(process)
            if result.get("world") != preferred or result.get("index") != task:
                raise WorkerError("Search worker returned a different root job")
            records.append(result)
        _send(process, {"done": True})
        summary = _receive(process)
        if not summary.get("done"):
            raise WorkerError("Missing search worker summary")
        process.stdin.close()
        if process.wait():
            raise WorkerError("Search worker failed while shutting down")
        return dict(summary, records=records)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise WorkerError(f"Search worker communication failed: {type(exc).__name__}") from exc
    finally:
        for stream in (process.stdin, process.stdout):
            try:
                stream.close()
            except OSError:
                pass


def _drive_decisions(process, payload, queue, incumbent, lock):
    records = []
    try:
        _send(process, payload)
        while True:
            try:
                index = queue.get_nowait()
            except Empty:
                break
            with lock:
                best = incumbent[0]
            _send(process, {"index": index, "best": best})
            result = _receive(process)
            if result.get("index") != index or type(result.get("exact")) is not bool:
                raise WorkerError("Search worker returned a different decision job")
            if result["exact"]:
                with lock:
                    incumbent[0] = result["value"] if incumbent[0] is None else max(incumbent[0], result["value"])
            records.append(result)
        _send(process, {"done": True})
        summary = _receive(process)
        if not summary.get("done"):
            raise WorkerError("Missing decision worker summary")
        process.stdin.close()
        if process.wait():
            raise WorkerError("Decision worker failed while shutting down")
        return dict(summary, records=records)
    finally:
        for stream in (process.stdin, process.stdout):
            try:
                stream.close()
            except OSError:
                pass


def _stop_processes(processes):
    for process in processes:
        if process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
    for process in processes:
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _run_decisions(worlds, moves, search, depth, ai_path, engine_path):
    """Share a proven incumbent while workers compare roots across worlds."""
    processes, summaries = [], []
    values, exact = [None] * len(moves), [False] * len(moves)
    queue, lock = Queue(), Lock()
    workers = min(worker_limit(), max(1, len(moves)))
    with _slot(search), ThreadPoolExecutor(max_workers=workers, thread_name_prefix="decision-pipe") as pipes:
        try:
            # Workers establish the first exact incumbent concurrently. A stale
            # (weaker) incumbent costs extra work but cannot change correctness.
            incumbent = [None]
            for index in range(len(moves)):
                queue.put(index)
            payload = {"stream": True, "decision_roots": True, "worlds": worlds, "moves": moves,
                       "root": search.root, "depth": depth, "large_search": search.large_search,
                       "settings": search.settings, "recent": list(search.recent.elements()),
                       "params": search.params.to_dict(),
                       "ai_path": str(Path(ai_path or Path(__file__).with_name("core.py")).resolve()),
                       "engine_path": str(Path(engine_path or Path(__file__).parent.parent / "engine.py").resolve()),
                       "parallel_path": str(Path(__file__).resolve())}
            futures = []
            for _ in range(workers):
                search.check()
                process = subprocess.Popen(_worker_command(),
                                           cwd=str(Path(package_file).resolve().parents[len(__package__.split("."))]),
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           universal_newlines=True,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                processes.append(process)
                futures.append(pipes.submit(_drive_decisions, process, payload, queue, incumbent, lock))
            pending = set(futures)
            while pending:
                search.check()
                done, pending = wait(pending, timeout=0.025, return_when=FIRST_COMPLETED)
                for future in done:
                    summary = future.result()
                    summaries.append(summary)
                    for result in summary["records"]:
                        index = result["index"]
                        values[index], exact[index] = result["value"], result["exact"]
            result = {"root_values": values, "root_exact": exact,
                      "counters": {key: sum(row["counters"][key] for row in summaries) for key in counters(search)},
                      "workers": workers, "tasks": len(moves), "merged_roots": 0,
                      "worker_params_ids": sorted({row["params_id"] for row in summaries}),
                      "worker_tasks": [len(row["records"]) for row in summaries],
                      "cpu_ms": round(sum(row["cpu_ms"] for row in summaries), 2)}
            return validate_result(result, len(worlds), len(moves), search.params.fingerprint, root_pruning=True)
        finally:
            _stop_processes(processes)


def run_worlds(worlds, moves, search, depth, ai_path=None, engine_path=None, root_keys=None):
    """Return exact values, retaining every command while sharing equal states."""
    if callable(engine_path):
        # Only the process transport needs the source of the active rule function.
        engine_path = sys.modules[engine_path.__module__].__file__
    if getattr(search, "root_pruning", False) and len(worlds) >= 6 and len(moves) >= max(3, worker_limit()):
        return _run_decisions(worlds, moves, search, depth, ai_path, engine_path)
    processes = []
    aliases, tasks = root_tasks(len(worlds), len(moves), root_keys, search.check)
    queues = [Queue() for _ in worlds]
    for world, move in tasks:
        queues[world].put(move)
    unique = len(tasks)
    del tasks
    position = worlds[0]
    crowded = (sum(len(p["cards"]) for p in position["players"]) >= 6
               or any(sum(p["tokens"].values()) >= 8 for p in position["players"]))
    limit = worker_limit()
    workers = max(1, min(limit if crowded else min(len(worlds), limit), unique))
    values = [[None] * len(moves) for _ in worlds]
    summaries = []
    with _slot(search), ThreadPoolExecutor(max_workers=workers, thread_name_prefix="search-pipe") as pipes:
        try:
            payload = {"stream": True, "worlds": worlds, "moves": moves, "root": search.root, "depth": depth,
                       "large_search": getattr(search, "large_search", False),
                       "settings": search.settings, "recent": list(search.recent.elements()),
                       "ai_path": str(Path(ai_path or Path(__file__).with_name("core.py")).resolve()),
                       "engine_path": str(Path(engine_path or Path(__file__).parent.parent / "engine.py").resolve()),
                       "parallel_path": str(Path(__file__).resolve())}
            if hasattr(search, "params"):
                payload["params"] = search.params.to_dict()
            futures = []
            for index in range(workers):
                search.check()
                process = subprocess.Popen(_worker_command(),
                                           cwd=str(Path(package_file).resolve().parents[len(__package__.split("."))]),
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           universal_newlines=True,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                processes.append(process)
                futures.append(pipes.submit(_drive, process, payload, queues, index % len(worlds)))
            pending = set(futures)
            while pending:
                search.check()
                done, pending = wait(pending, timeout=0.025, return_when=FIRST_COMPLETED)
                for future in done:
                    summary = future.result()
                    summaries.append(summary)
                    for result in summary["records"]:
                        values[result["world"]][result["index"]] = result["value"]
            search.check()
            for world_index, mapping in enumerate(aliases):
                for index, representative in enumerate(mapping):
                    value = values[world_index][representative]
                    if value is None:
                        raise WorkerError("Incomplete search worker result")
                    values[world_index][index] = value
            totals = {key: sum(summary["counters"][key] for summary in summaries) for key in counters(search)}
            result = {"values": values, "counters": totals, "workers": workers, "tasks": unique,
                      "merged_roots": len(worlds) * len(moves) - unique,
                      "worker_params_ids": sorted({summary["params_id"] for summary in summaries if "params_id" in summary}),
                      "worker_tasks": [len(summary["records"]) for summary in summaries],
                      "cpu_ms": round(sum(summary["cpu_ms"] for summary in summaries), 2)}
            params_id = search.params.fingerprint if hasattr(search, "params") else None
            return validate_result(result, len(worlds), len(moves), params_id)
        finally:
            # No persistent worker survives cancellation, server exit, a broken
            # pipe or a failed sibling. Drain threads only after stopping jobs.
            _stop_processes(processes)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _search_modules(payload):
    from . import core as ai
    from .. import engine
    if not getattr(sys, "frozen", False):
        # Importing the AI package already prepared these modules. Reuse them
        # only for the same files; explicitly supplied alternate sources stay isolated.
        if Path(payload["ai_path"]).resolve() != Path(ai.__file__).resolve():
            ai = _load(payload["ai_path"], __package__ + "._parallel_core")
        if Path(payload["engine_path"]).resolve() != Path(engine.__file__).resolve():
            engine = _load(payload["engine_path"], __package__.rsplit(".", 1)[0] + "._parallel_engine")
    for name in ("RuleError", "apply_action", "default_payment", "legal_actions", "legal_takes"):
        setattr(ai, name, getattr(engine, name))
    return ai, engine


def _worker(payload):
    ai, engine = _search_modules(payload)
    search = prepare_search(payload, ai.Search, workload=False)
    world, depth = payload["world"], payload["depth"]
    values = []
    for move in payload["moves"]:
        values.append(root_score(search, world, move, depth))
    return _merge_maps({'values': values, 'counters': counters(search)}, {'params_id': search.params.fingerprint} if hasattr(search, 'params') else {}, {'cpu_ms': round(process_time() * 1000, 2)})


def _serve(payload):
    # This dedicated process lasts one decision. The search creates acyclic
    # states and explicitly breaks its recursive helper closures; reference
    # counting reclaims them without rescanning all large search caches.
    # The HTTP process never enters this function or changes its GC setting.
    if not payload.get("large_search", False):
        return _serve_search(payload)
    enabled = gc.isenabled()
    gc.disable()
    try:
        return _serve_search(payload)
    finally:
        if enabled:
            gc.enable()


def _serve_search(payload):
    ai, engine = _search_modules(payload)
    # Full search keys include the sampled deck. Sharing one bounded searcher
    # across stolen jobs therefore keeps samples isolated without extra tables.
    search = prepare_search(payload, ai.Search)
    for line in sys.stdin:
        job = json.loads(line)
        if job.get("done"):
            result = {"done": True, "counters": counters(search), "cpu_ms": round(process_time() * 1000, 2)}
            if hasattr(search, "params"):
                result["params_id"] = search.params.fingerprint
        else:
            index = job["index"]
            if payload.get("decision_roots"):
                worlds = payload["worlds"]
                children = [search.transition(world, payload["moves"][index]) for world in worlds]
                best = -float("inf") if job["best"] is None else job["best"]
                value = search.root_value(worlds, children, payload["depth"], best, scout=True)
                exact = not search.root_was_pruned
                result = {"index": index, "value": value if exact else best - 1e-7, "exact": exact}
            else:
                world_index = job["world"]
                world = payload["worlds"][world_index]
                value = root_score(search, world, payload["moves"][index], payload["depth"])
                result = {"world": world_index, "index": index, "value": value}
        sys.stdout.write(json.dumps(result, allow_nan=False) + "\n")
        sys.stdout.flush()
        if job.get("done"):
            break


def worker_main():
    payload = json.loads(sys.stdin.readline())
    implementation = sys.modules[__name__]
    if not getattr(sys, "frozen", False) and Path(payload["parallel_path"]).resolve() != Path(__file__).resolve():
        implementation = _load(payload["parallel_path"], __package__ + "._parallel_impl")
    if payload.get("stream"):
        implementation._serve(payload)
    else:
        json.dump(implementation._worker(payload), sys.stdout, allow_nan=False)


if __name__ == "__main__":
    worker_main()
