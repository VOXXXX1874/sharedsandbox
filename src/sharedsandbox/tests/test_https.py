from pathlib import Path
import ssl
import subprocess
import tempfile
import threading
import unittest
from urllib.error import URLError
from unittest.mock import patch

from ..client import PoolClient, ServiceError
from ..config import PoolConfig
from ..http_service import PoolHTTPServer
from ..ledger import Ledger


class HTTPSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.certificate = cls.root / "server.crt"
        cls.key = cls.root / "server.key"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                        "-keyout", str(cls.key), "-out", str(cls.certificate), "-subj", "/CN=localhost",
                        "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1"], check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        public = root / "public"
        public.mkdir()
        self.ledger = Ledger(PoolConfig(root=root / "pool", gpu_uuids=("GPU-one",), cpu_ids=(0, 1),
                                       input_roots={"dataset": public}, worker_backend="fake"))
        self.token = "test-token-with-at-least-24-characters"
        self.server = PoolHTTPServer(("127.0.0.1", 0), self.ledger, self.token, self.certificate, self.key)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join, 3)
        self.addCleanup(self.server.shutdown)
        self.url = f"https://localhost:{self.server.server_port}"
        self.client = PoolClient(self.url, self.token, self.certificate, retries=0)

    def test_https_lifecycle_and_reconnection(self):
        self.assertTrue(self.client.health()["ready"])
        self.client.register_run(run_id="run", input_ref="dataset")
        request = {"run_id": "run", "candidate_id": "one", "attempt_id": "one", "code": "print(1)"}
        execution = self.client.submit(**request)
        self.assertEqual(self.client.result(execution["id"])[0], 202)
        reconnected = PoolClient(self.url, self.token, self.certificate)
        self.assertEqual(reconnected.submit(**request)["id"], execution["id"])
        self.assertEqual(reconnected.get(execution["id"])["state"], "queued")
        self.client.cancel(execution["id"])
        self.assertEqual(self.client.wait(execution["id"], timeout=1)["state"], "cancelled")
        self.assertEqual(self.client.result(execution["id"])[0], 200)

    def test_wrong_token_is_rejected(self):
        client = PoolClient(self.url, "wrong", self.certificate, retries=0)
        with self.assertRaises(ServiceError) as caught:
            client.health()
        self.assertEqual(caught.exception.status, 401)

    def test_wrong_ca_is_rejected(self):
        other_key = self.root / "other.key"
        other_cert = self.root / "other.crt"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                        "-keyout", str(other_key), "-out", str(other_cert), "-subj", "/CN=other"], check=True, capture_output=True)
        client = PoolClient(self.url, self.token, other_cert, retries=0)
        with self.assertRaises(URLError) as caught:
            client.health()
        self.assertIsInstance(caught.exception.reason, ssl.SSLCertVerificationError)

    def test_plain_http_is_rejected_by_client(self):
        with self.assertRaises(ValueError):
            PoolClient("http://localhost:1234", self.token, self.certificate)

    def test_wait_timeout_preserves_execution(self):
        self.client.register_run(run_id="run", input_ref="dataset")
        execution = self.client.submit(run_id="run", candidate_id="one", attempt_id="one", code="print(1)")
        with self.assertRaises(TimeoutError):
            self.client.wait(execution["id"], timeout=0.02, poll_seconds=0.01)
        self.assertEqual(self.client.get(execution["id"])["state"], "queued")

    def test_wait_recovers_after_status_request_timeout(self):
        result = {"state": "succeeded"}
        responses = [URLError(TimeoutError()), {"state": "succeeded", "result": result}]
        with patch.object(self.client, "get", side_effect=responses) as get:
            self.assertEqual(self.client.wait("candidate", timeout=1, poll_seconds=0.01), result)
            self.assertEqual(get.call_count, 2)

    def test_wait_does_not_retry_certificate_errors(self):
        with patch.object(self.client, "get", side_effect=URLError(ssl.SSLCertVerificationError())) as get:
            with self.assertRaises(URLError):
                self.client.wait("candidate", timeout=1)
            get.assert_called_once_with("candidate")


if __name__ == "__main__":
    unittest.main()
