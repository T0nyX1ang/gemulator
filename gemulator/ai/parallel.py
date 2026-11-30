"""Shared parallel search jobs and evaluation, with lazy platform transports."""
from ..compat import INF, IS_MICROPYTHON
from .runtime import process_candidate


class WorkerError(RuntimeError):
    pass


def counters(search, baseline=None):
    result = {"nodes": search.nodes, "child_cache_hits": search.child_cache_hits,
              "cached_positions": len(search.children_cache), "cutoffs": search.cutoffs,
              "tactical_probes": search.tactical_probes, "transposition_hits": search.transposition_hits,
              "transposition_cutoffs": search.transposition_cutoffs, "cached_values": len(search.transpositions),
              "lazy_children": search.lazy_children, "merged_exchanges": search.merged_exchanges,
              "probed_children": search.probed_children, "probe_cutoffs": search.probe_cutoffs,
              "root_cutoffs": search.root_cutoffs, "root_samples_skipped": search.root_samples_skipped,
              "direct_leaf_nodes": getattr(search, "direct_leaf_nodes", 0),
              "take_cache_hits": getattr(search, "take_cache_hits", 0),
              "deduplicated_moves": getattr(search, "deduplicated_moves", 0),
              "deferred_children": getattr(search, "deferred_children", 0),
              "materialized_children": getattr(search, "materialized_children", 0)}
    result["public_frontier_hits"] = getattr(search, "public_frontier_hits", 0)
    result["leaf_context_hits"] = getattr(search, "leaf_context_hits", 0)
    for name in ("root_scouts", "root_scout_cutoffs", "root_scout_researches"):
        result[name] = getattr(search, name, 0)
    if baseline is not None:
        for name in result:
            if name not in ("cached_positions", "cached_values"):
                result[name] -= baseline[name]
    return result


def root_tasks(world_count, move_count, root_keys=None, check=None):
    """Keep every command's representative and schedule each distinct result once."""
    aliases, tasks = [], []
    for world in range(world_count):
        seen, mapping = {}, []
        for move in range(move_count):
            if check is not None:
                check()
            key = move if root_keys is None else root_keys[world][move]
            representative = seen.setdefault(key, move)
            mapping.append(representative)
            if representative == move:
                tasks.append([world, move])
        aliases.append(mapping)
    return aliases, tasks


def tuples(value):
    return tuple(tuples(item) for item in value) if isinstance(value, list) else value


def prepare_search(payload, search_type, *, workload=True):
    search = search_type(payload["root"], payload["settings"], None,
                         recent_positions=tuples(payload["recent"]),
                         **({"params": payload["params"]} if "params" in payload else {}))
    if workload and hasattr(search, "configure_workload"):
        search.configure_workload(128 if payload.get("large_search") else 0)
    return search


def root_score(search, world, move, depth):
    """Exact score for one action in one sampled world, including its turn cost."""
    child = search.transition(world, move)
    return search.minimax(child, depth - 1) - search.transition_cost(world, child)


def validate_result(result, world_count, move_count, params_id, *, root_pruning=False):
    if "error" in result:
        raise WorkerError(result["error"])
    if "root_values" in result:
        values, exact = result["root_values"], result.get("root_exact", [])
        if (not root_pruning or len(values) != move_count or len(exact) != move_count or not any(exact)
                or any(type(flag) is not bool for flag in exact)
                or any(not isinstance(value, (int, float)) or not -INF < value < INF for value in values)):
            raise WorkerError("Incomplete parallel decision scores")
        best = max(value for value, flag in zip(values, exact) if flag)
        if any(value >= best for value, flag in zip(values, exact) if not flag):
            raise WorkerError("An unproven parallel root could win")
    else:
        values = result.get("values", [])
        if len(values) != world_count or any(len(row) != move_count or any(
                not isinstance(value, (int, float)) or not -INF < value < INF
                for value in row) for row in values):
            raise WorkerError("Incomplete parallel root scores")
    if params_id is not None and result.get("worker_params_ids") != [params_id]:
        raise WorkerError("Parallel root scores used a different policy")
    return result


def _transport():
    # Deferred imports also let either transport import this shared module first.
    if IS_MICROPYTHON:
        from . import browser as implementation
    else:
        from . import native as implementation
    return implementation


def available():
    return _transport().available()


def should_parallel(search, depth, world_count, root_count, view):
    if not search.full_width or search.deadline is not None or search.max_nodes is not None:
        return False
    if IS_MICROPYTHON:
        from .micro import parallel_candidate
    else:
        parallel_candidate = process_candidate
    return parallel_candidate(depth, world_count, root_count, view) and available()


def position_context(signature, factory):
    return _transport().position_context(signature, factory) if IS_MICROPYTHON else factory()


def run_worlds(worlds, moves, search, depth, ai_path=None, engine_path=None, root_keys=None):
    return _transport().run_worlds(worlds, moves, search, depth, ai_path, engine_path, root_keys)


def worker_main():
    from .native import worker_main as serve
    serve()


if __name__ == "__main__":
    worker_main()
