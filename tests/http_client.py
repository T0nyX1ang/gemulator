"""Small standard-library client shared by HTTP API and replay tests."""

import json as json_module
from http.client import HTTPConnection
from threading import Thread
from unittest import TestCase
from urllib.parse import urlsplit

from main import create_server


class Response:
    def __init__(self, status, headers, content):
        self.status_code = status
        self.headers = {key.lower(): value for key, value in headers}
        self.content = content
        self.text = content.decode("utf-8", errors="replace")

    def json(self):
        return json_module.loads(self.content)


class Client:
    def __init__(self, base_url):
        self.address = urlsplit(base_url)

    def request(self, method, path, *, json=None, body=None, headers=None):
        headers = dict(headers or {})
        if json is not None:
            body = json_module.dumps(json, ensure_ascii=False).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")
        hostname = self.address.hostname
        if hostname is None:
            raise ValueError("HTTP address must include a hostname")
        connection = HTTPConnection(hostname, self.address.port, timeout=30)
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            return Response(response.status, response.getheaders(), response.read())
        finally:
            connection.close()

    def get(self, path):
        return self.request("GET", path)

    def post(self, path, **kwargs):
        return self.request("POST", path, **kwargs)


class HTTPTestCase(TestCase):
    """Give each HTTP test a fresh table, including when setup fails halfway."""

    def setUp(self):
        self.server = create_server(port=0, quiet=True)
        self.addCleanup(self.server.server_close)
        thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.server.shutdown)
        self.client = Client(f"http://127.0.0.1:{self.server.server_port}")
