"""Native multiprocessing for independent root branches of an exact proof."""

import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory
from signal import SIG_IGN, SIGINT, signal
from threading import Lock
from time import perf_counter

from gemulator.ai.checkmate.solver import NO_CHECKMATE, _Search, evaluate_batch, root_batches

_POOLS = {}
_LOCK = Lock()
_worker_search = None


def default_jobs(requested=0):
    maximum = max(1, (os.cpu_count() or 1) * 3 // 4)
    if os.name == "nt":
        maximum = min(maximum, 61)  # ProcessPoolExecutor's Windows handle limit.
    configured = os.environ.get("GEMULATOR_CHECKMATE_JOBS", "")
    if not requested and configured.isdecimal():
        requested = int(configured)
    return min(maximum, requested or maximum)


def _pool(jobs):
    with _LOCK:
        if jobs not in _POOLS:
            _POOLS[jobs] = ProcessPoolExecutor(
                max_workers=jobs,
                mp_context=get_context("spawn"),
                initializer=signal,
                initargs=(SIGINT, SIG_IGN),
            )
        return _POOLS[jobs]


class _Cancelled(Exception):
    pass


def _batch(attacker, depth, plans, flag_name, decisive, group_slots, ignore_defender_blind=False):
    global _worker_search
    try:
        flag = SharedMemory(name=flag_name)
    except FileNotFoundError:
        return 0, {}
    buffer = flag.buf
    if buffer is None:
        flag.close()
        return 0, {}

    if _worker_search is None or _worker_search[0] != flag_name:
        _worker_search = (flag_name, _Search(attacker, 0, None, ignore_defender_blind=ignore_defender_blind))
    search = _worker_search[1]
    start_nodes = search.nodes
    results = {}

    try:
        for index, position, move, refills in plans:
            if buffer[0]:
                break
            group = group_slots.get(index)
            if group is not None and buffer[group]:
                continue

            def check_cancelled(group=group):
                if buffer[0] or (group is not None and buffer[group]):
                    raise _Cancelled()

            search.check_cancelled = check_cancelled
            try:
                verdict, line = search.after(position, move, depth, refills)
            except _Cancelled:
                continue
            results[index] = (verdict, line)
            if verdict == NO_CHECKMATE and group is not None:
                # Refuting any draw settles this move. Other moves still run.
                buffer[group] = 1
            if verdict == decisive:
                break
        return search.nodes - start_nodes, results
    finally:
        search.check_cancelled = None
        flag.close()


def evaluate_roots(
    attacker,
    depth,
    plans,
    worker_count,
    decisive,
    deadline=None,
    parts=None,
    ignore_defender_blind=False,
    *,
    check_cancelled=None,
):
    """Return completed branches and cancel outstanding work at the deadline."""
    jobs = min(worker_count, len(plans))
    # Long searches return each finished part immediately. The worker retains
    # its proof cache across tasks from the same evaluation.
    batches = ((plan,) for plan in plans) if depth >= 3 else root_batches(plans, jobs)
    split_moves = [indices for indices in (parts or {}).values() if len(indices) > 1]
    group_slots = {index: slot for slot, indices in enumerate(split_moves, 1) for index in indices}
    pool = _pool(worker_count)
    flag = SharedMemory(create=True, size=1 + len(split_moves))
    buffer = flag.buf
    if buffer is None:
        flag.close()
        flag.unlink()
        raise RuntimeError("Checkmate cancellation buffer could not be opened.")
    pending = set()
    results = {}
    nodes = 0
    try:
        buffer[:] = bytes(len(buffer))
        while True:
            if deadline is not None and perf_counter() >= deadline:
                return nodes, results, jobs, True
            while len(pending) < jobs * 2:
                batch = next(batches, None)
                if batch is None:
                    break
                pending.add(
                    pool.submit(_batch, attacker, depth, batch, flag.name, decisive, group_slots, ignore_defender_blind)
                )
            if not pending:
                return nodes, results, jobs, False
            if check_cancelled is not None:
                check_cancelled()
            delay = 0.05 if deadline is None else min(0.05, max(0, deadline - perf_counter()))
            completed, pending = wait(pending, timeout=delay, return_when=FIRST_COMPLETED)
            for future in completed:
                count, batch_results = future.result()
                nodes += count
                results.update(batch_results)
                if any(verdict == decisive for verdict, _ in batch_results.values()):
                    return nodes, results, jobs, False
    except BrokenProcessPool:
        # A worker can fail to start in an embedded Python session. Complete
        # the same proof serially, retaining any branches already returned.
        with _LOCK:
            if _POOLS.get(worker_count) is pool:
                _POOLS.pop(worker_count)
        pool.shutdown(wait=False, cancel_futures=True)
        if deadline is not None:
            # The caller's serial fallback shares the original deadline.
            return None
        remaining = [plan for plan in plans if plan[0] not in results]
        count, fallback = evaluate_batch(
            attacker,
            depth,
            remaining,
            decisive,
            check_cancelled,
            ignore_defender_blind=ignore_defender_blind,
        )
        results.update(fallback)
        return nodes + count, results, 1, False
    finally:
        buffer[0] = 1
        for future in pending:
            future.cancel()
        flag.close()
        flag.unlink()
