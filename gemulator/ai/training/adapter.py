"""Load optional sources of labels for the acting player's view."""

import sys
from importlib.util import module_from_spec, spec_from_file_location

from gemulator.engine import snapshot


def load_adapter(path, args):
    spec = spec_from_file_location("_gemulator_label_adapter", path.resolve())
    if spec is None or spec.loader is None:
        raise ValueError("The training adapter must be a Python source file.")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    factory = getattr(module, "create_adapter", None)
    if not callable(factory):
        raise ValueError("The adapter must define create_adapter(*args).")
    adapter = factory(*args)
    if not callable(getattr(adapter, "analyze_batch", None)):
        raise ValueError("The adapter must provide analyze_batch().")
    return adapter


def analyze_positions(adapter, positions, *, simulations, prior_weight=0.15):
    views = [(snapshot(board), moves, seed) for board, moves, seed in positions]
    return adapter.analyze_batch(views, simulations=simulations, prior_weight=prior_weight)
