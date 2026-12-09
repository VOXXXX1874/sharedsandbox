import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sharedsandbox.gateway import Gateway, PortCollision


class GatewayStartupTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        (Path(temporary) / "runtime").mkdir()
        self.spec = {"workspace": temporary, "attempt_directory": temporary, "gpu_uuid": "gpu"}
        self.enterContext(patch("sharedsandbox.gateway.driver_binds", return_value=[]))

    def test_collision_retries_within_one_startup_deadline(self):
        with patch.object(Gateway, "_start", side_effect=[PortCollision(), None]) as start:
            Gateway(self.spec)
            self.assertEqual(start.call_count, 2)
            self.assertEqual(*start.call_args_list)

    def test_collision_retry_is_bounded(self):
        with patch.object(Gateway, "_start", side_effect=PortCollision) as start:
            with self.assertRaises(PortCollision):
                Gateway(self.spec)
            self.assertEqual(start.call_count, 3)

    def test_retries_only_reported_collision_and_closes_its_output(self):
        collision_outputs = []

        def failed_start(command, **kwargs):
            port = command[0]
            output = io.StringIO(f"The port {port} is already in use, trying another port.\n")
            collision_outputs.append(output)
            return SimpleNamespace(stdout=output, poll=lambda: 1)

        with patch("sharedsandbox.gateway.build_command", side_effect=lambda spec, token, port, binds: [port]):
            with patch("sharedsandbox.gateway.subprocess.Popen", side_effect=failed_start):
                with self.assertRaises(PortCollision):
                    Gateway(self.spec)
            self.assertEqual(len(collision_outputs), 3)
            self.assertTrue(all(output.closed for output in collision_outputs))
            self.assertTrue((Path(self.spec["workspace"]) / "runtime/jupyter").is_dir())
            output = io.StringIO("unrelated startup failure\n")
            with patch("sharedsandbox.gateway.subprocess.Popen", return_value=SimpleNamespace(stdout=output, poll=lambda: 1)) as start:
                with self.assertRaisesRegex(RuntimeError, "Gateway exited during startup"):
                    Gateway(self.spec)
            start.assert_called_once()
            self.assertTrue(output.closed)
