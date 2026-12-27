"""State and calculation RPCs served by separate MicroPython workers."""

import gc
import json

from pyscript import sync  # pyright: ignore[reportMissingImports]

from gemulator.ai import Decision
from gemulator.ai.checkmate.solver import _Position, batch_steps, root_batches
from gemulator.ai.runtime import analyze_position_steps, choose_action_steps
from gemulator.api import API_ERRORS, Application, RequestError, error_response
from gemulator.compat import asdict, perf_counter

application = None
computation = None
checkmate_computation = None


def continue_computation(result=None):
    global computation
    if computation is None:
        raise RuntimeError("No browser computation to resume.")
    try:
        work = computation.send(result)
    except StopIteration as done:
        computation = None
        value = done.args[0]
        return {"result": asdict(value) if isinstance(value, Decision) else value}

    if work is None:
        gc.collect()
        return {"paused": True}
    attacker, depth, plans, jobs, decisive, deadline, _, ignore_defender_blind = work
    positions, indices, packed = [], {}, []
    for index, position, move, refills in plans:
        key = id(position)
        if key not in indices:
            indices[key] = len(positions)
            positions.append((position.board, position.hidden))
        packed.append((index, indices[key], move, refills))
    jobs = min(jobs, len(plans))
    batches = list(root_batches(packed, jobs))
    remaining_ms = None if deadline is None else max(0, (deadline - perf_counter()) * 1000)
    return {
        "checkmate": {
            "attacker": attacker,
            "depth": depth,
            "jobs": jobs,
            "decisive": decisive,
            "ignore_defender_blind": ignore_defender_blind,
            "pools": plans[0][1].pools,
            "positions": positions,
            "batches": batches,
            "remaining_ms": remaining_ms,
        }
    }


def checkmate_batch(message):
    global checkmate_computation
    pools = {tier: tuple(cards) for tier, cards in message["pools"].items()}
    positions = {int(index): _Position(board, pools, tuple(hidden)) for index, (board, hidden) in message["positions"].items()}
    plans = [(index, positions[position], move, refills) for index, position, move, refills in message["plans"]]
    checkmate_computation = batch_steps(
        message["attacker"],
        message["depth"],
        plans,
        message["decisive"],
        ignore_defender_blind=message["ignore_defender_blind"],
    )
    return resume_checkmate()


def resume_checkmate():
    global checkmate_computation
    if checkmate_computation is None:
        raise RuntimeError("No browser checkmate computation to resume.")
    try:
        next(checkmate_computation)
    except StopIteration as done:
        checkmate_computation = None
        nodes, results = done.args[0]
        return {"nodes": nodes, "results": [(index, verdict, line) for index, (verdict, line) in results.items()]}
    # The WASM port collects only once control returns to JavaScript. Keep
    # the search suspended so it can resume after that collection.
    gc.collect()
    return {"paused": True}


def execute(message):
    global application, computation
    operation = message["op"]
    if operation == "compute-turn":
        job = message["job"]
        computation = choose_action_steps(
            job["view"],
            job["level"],
            jobs=message["jobs"],
            ignore_defender_blind=job["ignore_defender_blind"],
        )
        return continue_computation()
    if operation == "compute-analysis":
        job = message["job"]
        computation = analyze_position_steps(
            job["view"],
            job["level"],
            jobs=message["jobs"],
            actual_operation=job["actual_operation"],
            previous_turn=job["previous_turn"],
        )
        return continue_computation()
    if operation == "resume-compute":
        reply = message["result"]
        if reply is None:
            return continue_computation()
        results = {index: (verdict, line) for index, verdict, line in reply["results"]}
        return continue_computation((reply["nodes"], results, reply["jobs"], reply["timed_out"]))
    if operation == "checkmate-batch":
        return checkmate_batch(message)
    if operation == "resume-checkmate":
        return resume_checkmate()
    if operation == "initialize":
        application = Application()
        if message.get("session") is not None:
            try:
                application.restore_session(message["session"])
                return {"restored": True}
            except RequestError:
                pass
        return {"restored": False}
    if application is None:
        raise RequestError("牌桌尚未初始化。", 503)
    if operation == "request":
        return application.request(message["path"], message.get("method", "GET"), message.get("query"), message.get("body"))
    if operation == "prepare-ai":
        return application.begin_ai(message["body"])
    if operation == "complete-ai":
        return application.complete_ai(message["id"], message["result"])
    if operation == "cancel-ai":
        return application.cancel_ai(message["id"])
    if operation == "prepare-analysis":
        return application.begin_analysis(message["query"])
    if operation == "complete-analysis":
        return application.complete_analysis(message["id"], message["result"])
    if operation == "cancel-analysis":
        return application.cancel_analysis_job(message["id"])
    if operation == "export":
        return application.export_session()
    raise RequestError("未知的浏览器请求。", 404)


def handle(raw):
    try:
        result = {"status": 200, "body": execute(json.loads(raw))}
    except API_ERRORS as error:
        status, body = error_response(error)
        result = {"status": status, "body": body}
    except Exception as error:
        result = {"status": 500, "body": {"detail": type(error).__name__ + ": " + str(error)}}
    return json.dumps(result)


sync.handle = handle
