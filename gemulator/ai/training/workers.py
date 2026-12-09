"""Keep worker cancellation coordinated with the training process."""

from concurrent.futures import FIRST_COMPLETED, CancelledError, ProcessPoolExecutor, wait
from contextlib import contextmanager
from itertools import islice
from multiprocessing import get_context
from signal import SIG_IGN, SIGINT, signal

from gemulator.ai.backend.numpy_inference import load_numpy

_stop = None


def _initialize(stop, initializer, initargs):
    global _stop
    signal(SIGINT, SIG_IGN)
    _stop = stop
    load_numpy(threads=1)
    initializer(*initargs)


def worker_cancelled():
    return _stop is not None and bool(_stop.value)


def check_worker_cancelled():
    if worker_cancelled():
        raise CancelledError()


@contextmanager
def process_workers(max_workers, *, initializer, initargs):
    context = get_context("spawn")
    stop = context.RawValue("b", 0)
    pool = ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=context,
        initializer=_initialize,
        initargs=(stop, initializer, initargs),
    )
    try:
        yield pool
    finally:
        stop.value = 1
        pool.shutdown(cancel_futures=True)


def work_results(pool, job, cases, *, jobs, ordered=True):
    cases = iter(cases)
    pending = {pool.submit(job, case): case for case in islice(cases, 2 * jobs)}
    while pending:
        awaited = (next(iter(pending)),) if ordered else pending
        # Windows Python 3.10 cannot handle Ctrl+C in an indefinite wait on a future.
        done, _ = wait(awaited, timeout=0.1, return_when=FIRST_COMPLETED)
        for future in done:
            yield pending.pop(future), future.result()
        pending.update((pool.submit(job, case), case) for case in islice(cases, len(done)))
