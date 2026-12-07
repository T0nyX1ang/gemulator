"""Process-parallel dense products for MCTS minibatch training."""

import math
import multiprocessing
import os
from array import array
from concurrent.futures import ProcessPoolExecutor
from itertools import chain

from gemulator.ai.mcts.board import COLUMNS, ROWS
from gemulator.ai.mcts.network import _dot, _products_in_order, _row_products
from gemulator.ai.mcts.policy import Model

_MIN_PRODUCT = 200_000
_MIN_PARALLEL_WORK = 500_000
_WORK_PER_TILE = 120_000


def _view(storage):
    return memoryview(storage).cast("B").cast("d")


def _init_worker(storage):
    global _left, _right, _destination
    _left, _right, _destination = map(_view, storage)


def _write_tile(task):
    left_at, right_at, out_at, rows_start, rows_stop, cols_start, cols_stop, width, stride = task
    right = _right[right_at + cols_start * width : right_at + cols_stop * width].tolist()
    right = [right[i : i + width] for i in range(0, len(right), width)]
    for i in range(rows_start, rows_stop):
        row = _left[left_at + i * width : left_at + (i + 1) * width].tolist()
        output = array("d", (_dot(row, column) for column in right))
        start = out_at + i * stride + cols_start
        _destination[start : start + len(output)] = output


def _tiles(rows, columns, width, offsets, tasks):
    row_parts = max(1, min(rows, tasks, round(math.sqrt(tasks * rows / columns))))
    col_parts = min(columns, max(1, tasks // row_parts))
    return [
        (
            *offsets,
            i * rows // row_parts,
            (i + 1) * rows // row_parts,
            j * columns // col_parts,
            (j + 1) * columns // col_parts,
            width,
            columns,
        )
        for i in range(row_parts)
        for j in range(col_parts)
    ]


class ParallelProducts:
    """Share operands once, then keep workers alive across all minibatches."""

    def __init__(self, jobs, batch_size):
        # ProcessPoolExecutor limits Windows pools to 61 workers.
        self.jobs = min(jobs, 61) if os.name == "nt" else jobs
        self.capacity = 2 * max(ROWS * COLUMNS * Model.policy_width, ROWS * 3 * COLUMNS * batch_size)
        self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.pool is not None:
            try:
                self.pool.shutdown()
            finally:
                self.pool = None
                del self.left, self.right, self.destination

    def _start(self):
        context = multiprocessing.get_context()
        storage = tuple(context.RawArray("d", self.capacity) for _ in range(3))
        self.left, self.right, self.destination = map(_view, storage)
        self.pool = ProcessPoolExecutor(
            max_workers=self.jobs, mp_context=context, initializer=_init_worker, initargs=(storage,)
        )

    def __call__(self, *pairs):
        # dW and dX use the same incoming gradient and can run together.
        pending, total = [], 0
        for i, (left, right) in enumerate(pairs):
            shape = len(left), len(right), len(left[0])
            work = math.prod(shape)
            if work >= _MIN_PRODUCT:
                pending.append((i, shape, work))
                total += work
        if self.jobs <= 1 or total < _MIN_PARALLEL_WORK:
            return _products_in_order(*pairs)
        if self.pool is None:
            self._start()
        results = [None] * len(pairs)
        shared = {}
        tiles = []
        left_at = right_at = out_at = 0
        tasks = min(self.jobs, max(2, total // _WORK_PER_TILE))
        for slot, (i, (rows, columns, width), work) in enumerate(pending):
            reserve = len(pending) - slot - 1
            count = max(1, min(tasks - reserve, round(tasks * work / total)))
            offsets = left_at, right_at, out_at
            tiles.extend(_tiles(rows, columns, width, offsets, count))
            left_end, right_end = left_at + rows * width, right_at + columns * width
            left, right = pairs[i]
            self.left[left_at:left_end] = array("d", chain.from_iterable(left))
            self.right[right_at:right_end] = array("d", chain.from_iterable(right))
            shared[i] = (out_at, rows, columns)
            left_at, right_at = left_end, right_end
            out_at += rows * columns
            tasks -= count
            total -= work
        # Each tile writes distinct cells, and complete dot products keep the
        # serial summation order. The next layer starts after all tiles return.
        workers = self.pool.map(_write_tile, tiles)
        for i, (left, right) in enumerate(pairs):
            if i not in shared:
                results[i] = _row_products(left, right)
        for _ in workers:
            pass
        for i, (start, rows, columns) in shared.items():
            flat = self.destination[start : start + rows * columns].tolist()
            results[i] = [flat[j : j + columns] for j in range(0, len(flat), columns)]
        return tuple(results)
