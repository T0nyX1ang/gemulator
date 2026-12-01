"""The same module serves short state RPCs and isolated AI calculation RPCs."""
from pyscript import sync

from gemulator.ai import analyze_position
from gemulator.ai import browser as parallel_browser
from gemulator.ai.parallel import tuples
from gemulator.ai.params import normalize_params
from gemulator.api import API_ERRORS, Application, RequestError, error_response
from gemulator.compat import asdict, json, perf_counter
from gemulator.storage import GameStore

application = None
calculation = None
calculation_started = 0.0


def execute(message):
    global application, calculation, calculation_started
    operation = message["op"]
    if operation in ("compute-turn", "compute-analysis"):
        calculation = message
        calculation_started = perf_counter()
        parallel_browser.configure(message.get("parallel_workers", 1))
        return calculate()
    if operation == "resume-compute":
        if calculation is None:
            raise RequestError("计算已取消。", 409)
        parallel_browser.complete(message["result"])
        return calculate()
    if operation == "initialize":
        with open("params.json") as stream:
            params = json.loads(stream.read())
        application = Application(params)
        restored = False
        if message.get("session") is not None:
            try:
                application.restore_session(message["session"])
                restored = True
            except (ValueError, KeyError, TypeError):
                application = Application(params)
        return {"state": application.store.read(), "restored": restored}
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
    if operation == "export":
        return application.export_session()
    raise RequestError("未知的浏览器请求。", 404)


def calculate():
    global calculation
    parallel_browser.rewind()
    job = calculation["job"]
    if calculation["op"] == "compute-turn":
        job["params"] = normalize_params(job["params"])
        job["recent_positions"] = tuples(job["recent_positions"])
        decision, transitions, followups, _ = GameStore.calculate_ai_step(job)
        decision.stats["elapsed_ms"] = round((perf_counter() - calculation_started) * 1000)
        transitions[0][3]["elapsed_ms"] = decision.stats["elapsed_ms"]
        result = {"decision": asdict(decision), "followups": followups,
                  "steps": [{"command": command, "metadata": metadata} for before, after, command, metadata in transitions]}
    else:
        result = analyze_position(job["view"], level=job["level"], params=job["params"],
                                  player_policies=job["player_policies"],
                                  recent_positions=tuples(job["recent_positions"]), actual_operation=job["actual_operation"])
        result["stats"]["elapsed_ms"] = round((perf_counter() - calculation_started) * 1000)
    calculation = None
    parallel_browser.configure()
    return result


def handle(raw):
    global calculation
    deferred = False
    try:
        result = {"status": 200, "body": execute(json.loads(raw))}
    except parallel_browser.DeferredSearch as pending:
        result = {"status": 200, "body": {"parallel_request": pending.request}}
        deferred = True
    except API_ERRORS as error:
        status, body = error_response(error)
        result = {"status": status, "body": body}
    except Exception as error:
        result = {"status": 500, "body": {"detail": type(error).__name__ + ": " + str(error)}}
    if not deferred:
        calculation = None
        parallel_browser.configure()
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


sync.handle = handle
