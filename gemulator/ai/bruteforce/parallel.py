"""Native multiprocessing for independent root branches of an exact proof."""

import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory
from threading import Lock
from time import perf_counter

from gemulator.ai.bruteforce.solver import evaluate_batch, root_batches

_POOLS = {}
_LOCK = Lock()


def default_jobs(requested=0):
    maximum = max(1, (os.cpu_count() or 1) * 3 // 4)
    if os.name == "nt":
        maximum = min(maximum, 61)  # ProcessPoolExecutor's Windows handle limit.
    configured = os.environ.get("GEMULATOR_MATE_JOBS", "")
    if not requested and configured.isdecimal():
        requested = int(configured)
    return min(maximum, requested or maximum)


def _pool(jobs):
    with _LOCK:
        if jobs not in _POOLS:
            _POOLS[jobs] = ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn"))
        return _POOLS[jobs]


class _Cancelled(Exception):
    pass


def _batch(attacker, depth, plans, flag_name, decisive):
    try:
        flag = SharedMemory(name=flag_name)
    except FileNotFoundError:
        return 0, {}

    def check_cancelled():
        if flag.buf[0]:
            raise _Cancelled()

    try:
        return evaluate_batch(attacker, depth, plans, decisive, check_cancelled)
    except _Cancelled:
        return 0, {}
    finally:
        flag.close()


def evaluate_roots(attacker, depth, plans, worker_count, decisive, deadline=None, *, check_cancelled=None):
    """Return completed branches and cancel outstanding work at the deadline."""
    jobs = min(worker_count, len(plans))
    batches = root_batches(plans, jobs)
    pool = _pool(worker_count)
    flag = SharedMemory(create=True, size=1)
    flag.buf[0] = 0
    pending = set()
    results = {}
    nodes = 0
    try:
        while True:
            if deadline is not None and perf_counter() >= deadline:
                return nodes, results, jobs, True
            while len(pending) < jobs * 2:
                batch = next(batches, None)
                if batch is None:
                    break
                pending.add(pool.submit(_batch, attacker, depth, batch, flag.name, decisive))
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
        count, fallback = evaluate_batch(attacker, depth, remaining, decisive, check_cancelled)
        results.update(fallback)
        return nodes + count, results, 1, False
    finally:
        flag.buf[0] = 1
        for future in pending:
            future.cancel()
        flag.close()
        flag.unlink()
