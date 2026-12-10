"""Optional numerical backends for neural inference and training."""

from gemulator.compat import IS_MICROPYTHON


def load_model(path=None, backend="auto"):
    if IS_MICROPYTHON:
        from gemulator.ai.backend.browser import BrowserModel

        return BrowserModel()
    if backend not in ("auto", "numpy"):
        raise ValueError("The native entity model requires the NumPy backend.")

    from gemulator.ai.backend._numpy.inference import NumPyModel, load_numpy
    from gemulator.ai.mcts.checkpoint import DEFAULT_MODEL, read_state

    load_numpy()
    return NumPyModel.from_dict(read_state(DEFAULT_MODEL if path is None else path))
