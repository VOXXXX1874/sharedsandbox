"""Verified TLS client with bounded requests and reconnect-safe submissions."""

import json
from pathlib import Path
import socket
import ssl
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, HTTPSHandler, Request, build_opener

from .contracts import TERMINAL


class ServiceError(RuntimeError):
    def __init__(self, status, payload):
        self.status = status
        self.payload = payload
        super().__init__(f"pool HTTP {status}: {payload}")


class PoolClient:
    def __init__(self, url: str, token: str, ca_file: str | Path, request_timeout=15, retries=2):
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.path not in {"", "/"} or parsed.query or parsed.fragment or parsed.username:
            raise ValueError("pool URL must be an HTTPS origin")
        self.url = url.rstrip("/")
        self.token = token
        self.request_timeout = request_timeout
        self.retries = retries
        context = ssl.create_default_context(cafile=str(ca_file))
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        self.opener = build_opener(ProxyHandler({}), HTTPSHandler(context=context))

    def request(self, method, path, payload=None):
        body = json.dumps(payload, allow_nan=False).encode() if payload is not None else None
        request = Request(self.url + path, data=body, method=method,
                          headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        for attempt in range(self.retries + 1):
            try:
                with self.opener.open(request, timeout=self.request_timeout) as response:
                    return response.status, json.load(response)
            except HTTPError as error:
                raise ServiceError(error.code, json.load(error)) from error
            except (URLError, TimeoutError, socket.timeout, ConnectionError):
                if attempt == self.retries:
                    raise
                time.sleep(min(0.2 * 2**attempt, 2))

    def register_run(self, **payload):
        return self.request("POST", "/v1/runs", payload)[1]

    def submit(self, **payload):
        return self.request("POST", "/v1/executions", payload)[1]

    def get(self, execution_id):
        return self.request("GET", f"/v1/executions/{execution_id}")[1]

    def cancel(self, execution_id):
        return self.request("POST", f"/v1/executions/{execution_id}/cancel", {})[1]

    def result(self, execution_id):
        return self.request("GET", f"/v1/executions/{execution_id}/result")

    def health(self):
        return self.request("GET", "/v1/health")[1]

    def wait(self, execution_id, timeout=3600, poll_seconds=0.5):
        deadline = time.monotonic() + timeout
        while True:
            try:
                execution = self.get(execution_id)
            except (URLError, TimeoutError, ConnectionError) as error:
                cause = error.reason if isinstance(error, URLError) else error
                if not isinstance(cause, (TimeoutError, ConnectionError)):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"could not query execution {execution_id}; query or cancel by ID") from error
                time.sleep(min(poll_seconds, remaining))
                continue
            if execution["state"] in TERMINAL:
                return execution["result"]
            if execution["state"] == "cleanup_failed":
                raise ServiceError(409, execution["result"])
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"execution {execution_id} is still {execution['state']}; query or cancel by ID")
            time.sleep(min(poll_seconds, remaining))
