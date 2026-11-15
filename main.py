"""HTTP, desktop and bundled AI-worker entrypoint for gemulator."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import argparse
import errno
import json
import logging
import mimetypes
import os
from pathlib import Path
import socket
import sys
from threading import Timer
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser

if __package__:
    from .gemulator.compat import read_text, read_bytes, is_relative_to
    from .gemulator.storage import GameStore
    from .gemulator.api import API_ERRORS, Application, RequestError, error_response, _reject_constant
else:
    # Direct execution from an independently copied game directory.
    from gemulator.compat import read_text, read_bytes, is_relative_to
    from gemulator.storage import GameStore
    from gemulator.api import API_ERRORS, Application, RequestError, error_response, _reject_constant

ROOT = Path(__file__).resolve().parent
STATIC_ROOT = ROOT / "static"
MAX_BODY_BYTES = 1024 * 1024


class GameHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def __init__(self, address, store=None, quiet=False):
        self.application = Application(store=store)
        self.store = self.application.store
        self.quiet = quiet
        super().__init__(address, GameRequestHandler)

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def server_close(self):
        self.store.cancel_pending()
        super().server_close()


class GameRequestHandler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, format, *args):
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send(self, status, content, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store" if content_type.startswith("application/json") else "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def _json(self, status, value):
        try:
            self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # Cancelling a long search also closes its browser connection.
            pass

    def _read_json(self):
        if self.headers.get_content_type() != "application/json":
            raise RequestError("请使用 application/json 提交请求。", 415)
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise RequestError("请求缺少 Content-Length。", 411)
        try:
            length = int(length_header)
        except ValueError:
            raise RequestError("Content-Length 格式不正确。", 400) from None
        if length < 0:
            raise RequestError("Content-Length 不能为负数。", 400)
        limit = 16 * MAX_BODY_BYTES + 1024 if urlsplit(self.path).path == "/api/record/import" else MAX_BODY_BYTES
        if length > limit:
            raise RequestError("请求内容过大。", 413)
        try:
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Incomplete body")
            return json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise RequestError("请求内容必须是有效的 UTF-8 JSON。", 400) from None

    def _static_file(self, path):
        if path == "/":
            asset = STATIC_ROOT / "index.html"
        elif path.startswith("/static/"):
            try:
                asset = (STATIC_ROOT / unquote(path[len("/static/"):])).resolve()
            except (OSError, ValueError):
                raise RequestError("页面不存在。", 404) from None
            if not is_relative_to(asset, STATIC_ROOT.resolve()):
                raise RequestError("页面不存在。", 404)
        else:
            raise RequestError("页面不存在。", 404)
        if not asset.is_file():
            raise RequestError("页面不存在。", 404)
        content_type = {".js": "text/javascript", ".css": "text/css", ".html": "text/html"}.get(asset.suffix)
        content_type = content_type or mimetypes.guess_type(asset.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in ("application/javascript", "application/json"):
            content_type += "; charset=utf-8"
        self._send(200, read_bytes(asset), content_type)

    def _dispatch(self):
        try:
            url = urlsplit(self.path)
            if self.command in ("GET", "HEAD") and not url.path.startswith("/api/"):
                self._static_file(url.path)
            else:
                method = "GET" if self.command == "HEAD" else self.command
                body = self._read_json if method == "POST" else None
                self._json(200, self.server.application.request(
                    url.path, method, parse_qs(url.query, keep_blank_values=True), body))
        except API_ERRORS as error:
            self._json(*error_response(error))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception:
            logging.exception("Unhandled request error")
            self._json(500, {"detail": "服务端处理请求时发生错误。"})

    do_GET = _dispatch
    do_HEAD = _dispatch
    do_POST = _dispatch
    do_PUT = _dispatch
    do_PATCH = _dispatch
    do_DELETE = _dispatch
    do_OPTIONS = _dispatch


def create_server(host="127.0.0.1", port=8000, store=None, quiet=False):
    return GameHTTPServer((host, port), store=store, quiet=quiet)


def default_params_path():
    name = "ai_params_bundle.json" if getattr(sys, "frozen", False) else "ai_params_best.json"
    return ROOT / "config" / name


def launch(host="127.0.0.1", port=8000, *, params_path=None, open_browser=False):
    params_path = default_params_path() if params_path is None else Path(params_path)
    params = json.loads(read_text(params_path, encoding="utf-8-sig"))
    if not isinstance(params, (dict, list)):
        raise ValueError("Expected a shared parameter object or [first, second] parameter list")
    store = GameStore(ai_params=params)
    try:
        server = create_server(host, port, store=store)
    except OSError as error:
        if error.errno not in (errno.EADDRINUSE, errno.EACCES):
            raise
        server = create_server(host, 0, store=store)
    address = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{address}:{server.server_port}"
    opener = Timer(0.25, webbrowser.open, args=(url,)) if open_browser else None
    with server:
        print(f"gemulator: {url}", flush=True)
        print(f"AI parameters loaded from: {params_path}", flush=True)
        print("Close this console window or press Ctrl+C to stop the server.", flush=True)
        print("Game state is kept in memory and is cleared on exit.", flush=True)
        if opener is not None:
            opener.daemon = True
            opener.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if opener is not None:
                opener.cancel()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv == ["--ai-worker"]:
        if __package__:
            from .gemulator.ai.parallel import worker_main
        else:
            from gemulator.ai.parallel import worker_main
        worker_main()
        return
    parser = argparse.ArgumentParser(description="Start the gemulator web server or desktop app.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=os.environ.get("PORT", "8000"))
    parser.add_argument("--ai-params", type=Path, default=default_params_path(),
                        help="AI parameters JSON: shared object or [first, second]; defaults to best/bundled policies")
    browser = parser.add_mutually_exclusive_group()
    browser.add_argument("--open-browser", dest="open_browser", action="store_true", help="Open the game in a browser")
    browser.add_argument("--no-browser", dest="open_browser", action="store_false", help="Start without opening a browser")
    parser.set_defaults(open_browser=bool(getattr(sys, "frozen", False)))
    args = parser.parse_args(argv)
    try:
        launch(args.host, args.port, params_path=args.ai_params, open_browser=args.open_browser)
    except (OSError, ValueError) as error:
        parser.error(f"Cannot start gemulator: {error}")


if __name__ == "__main__":
    main()
