"""Authenticated HTTPS boundary; resource ownership stays in the service."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import logging
from pathlib import Path
import ssl
from urllib.parse import urlsplit

from .contracts import RequestError


log = logging.getLogger(__name__)


class PoolHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, ledger, token, certificate: Path, private_key: Path, health=None):
        if len(token) < 24 or token.strip() != token:
            raise ValueError("pool token must contain at least 24 characters without surrounding whitespace")
        self.ledger = ledger
        self.token = token
        self.health = health or (lambda: {"ready": True})
        super().__init__(address, PoolHandler)
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.minimum_version = ssl.TLSVersion.TLSv1_2
        self.context.load_cert_chain(str(certificate), str(private_key))

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(15)
        try:
            return self.context.wrap_socket(connection, server_side=True), address
        except BaseException:
            connection.close()
            raise


class PoolHandler(BaseHTTPRequestHandler):
    server_version = "SharedSandbox/1"

    def log_message(self, message, *args):
        log.debug("pool request %s", message % args)

    def _reply(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            raise RequestError("Content-Type must be application/json")
        if self.headers.get("Transfer-Encoding"):
            raise RequestError("chunked requests are not supported")
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError as error:
            raise RequestError("invalid Content-Length") from error
        if not 0 <= length <= 3_000_000:
            raise RequestError("request body exceeds bounds")
        try:
            payload = json.loads(self.rfile.read(length), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        except (ValueError, UnicodeDecodeError) as error:
            raise RequestError("invalid JSON") from error
        if not isinstance(payload, dict):
            raise RequestError("request must be an object")
        return payload

    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle()

    def _handle(self):
        expected = f"Bearer {self.server.token}".encode()
        provided = self.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(provided, expected):
            self._reply(401, {"error": "unauthorized"})
            return
        try:
            status, payload = self._route()
            self._reply(status, payload)
        except RequestError as error:
            self._reply(error.status, {"error": str(error)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            log.exception("pool request failed")
            self._reply(500, {"error": "internal service error"})

    def _route(self):
        parsed = urlsplit(self.path)
        if parsed.query or parsed.fragment:
            raise RequestError("queries are not supported")
        path = parsed.path
        ledger = self.server.ledger
        if self.command == "GET" and path == "/v1/health":
            snapshot = ledger.snapshot()
            health = self.server.health()
            return 200, {**health, "mode": snapshot["mode"], "devices": snapshot["devices"], "counts": snapshot["counts"]}
        if self.command == "POST" and path == "/v1/runs":
            return 200, ledger.register_run(self._body())
        if self.command == "POST" and path == "/v1/executions":
            return 202, ledger.submit(self._body())
        parts = path.strip("/").split("/")
        if len(parts) in {3, 4} and parts[:2] == ["v1", "executions"]:
            execution_id = parts[2]
            if len(parts) == 3 and self.command == "GET":
                return 200, ledger.get(execution_id)
            if len(parts) == 4 and parts[3] == "cancel" and self.command == "POST":
                if self._body():
                    raise RequestError("cancel body must be empty")
                return 202, ledger.cancel(execution_id)
            if len(parts) == 4 and parts[3] == "result" and self.command == "GET":
                execution = ledger.get(execution_id)
                if execution["state"] == "cleanup_failed":
                    return 409, {"state": execution["state"], "result": execution["result"]}
                if execution["finished"] is None:
                    return 202, {"state": execution["state"]}
                return 200, execution["result"]
        return 404, {"error": "unknown endpoint"}
