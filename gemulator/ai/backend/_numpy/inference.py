"""Lazy NumPy loading for the native backend."""

import os
import sys
from functools import cache


@cache
def load_numpy(threads=None):
    if "numpy" not in sys.modules:
        for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            if threads is None:
                os.environ.setdefault(setting, "1")
            else:
                os.environ[setting] = str(threads)
    try:
        import numpy
    except ImportError as error:
        raise ValueError("MCTS's numpy backend requires NumPy. Run uv sync --extra speedup.") from error
    return numpy
