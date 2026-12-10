"""Small standard-library client shared by HTTP and optional browser checks."""

import json as json_module
from http.client import HTTPConnection
from urllib.parse import urlsplit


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

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
