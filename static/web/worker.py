"""State and calculation RPCs served by separate MicroPython workers."""
import json

from pyscript import sync

from gemulator.ai import analyze_position, choose_action
from gemulator.api import API_ERRORS, Application, RequestError, error_response
from gemulator.compat import asdict

application = None


def execute(message):
    global application
    operation = message["op"]
    if operation == "compute-turn":
        job = message["job"]
        return asdict(choose_action(job["view"], job["level"]))
    if operation == "compute-analysis":
        job = message["job"]
        return analyze_position(job["view"], job["level"], actual_operation=job["actual_operation"])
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
