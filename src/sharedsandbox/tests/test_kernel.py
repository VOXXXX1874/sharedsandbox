import importlib.util
import queue
import unittest
from unittest.mock import MagicMock, patch


@unittest.skipUnless(importlib.util.find_spec("dataclasses_json"), "requires the aira-dojo environment")
class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sharedsandbox.kernel import KernelSession, ObservedKernelClient
        from dojo.core.interpreters.jupyter.jupyter_client import JupyterKernelClient
        cls.session_class = KernelSession
        cls.observed_class = ObservedKernelClient
        cls.parent_class = JupyterKernelClient

    def test_parentless_dead_and_restarting_messages_fail_immediately(self):
        for state in ("dead", "restarting"):
            client = self.observed_class.__new__(self.observed_class)
            message = {"msg_type": "status", "parent_header": {}, "content": {"execution_state": state}}
            with self.subTest(state=state), patch.object(self.parent_class, "_receive_message", return_value=message):
                with self.assertRaisesRegex(RuntimeError, "execution state was lost"):
                    client._receive_message(1)

    def test_stream_is_emitted_before_execution_finishes(self):
        client = self.observed_class.__new__(self.observed_class)
        message = {"msg_type": "stream", "content": {"text": '{"stage":"training","steps":32}\n'}}
        with patch.object(self.parent_class, "_receive_message", return_value=message), patch("builtins.print") as output:
            self.assertEqual(client._receive_message(1), message)
            output.assert_called_once_with(message["content"]["text"], end="", flush=True)

    def test_closed_websocket_publishes_a_dead_message(self):
        client = self.observed_class.__new__(self.observed_class)
        client._message_queue = queue.Queue()
        client._on_close(None, 1006, "closed")
        with self.assertRaisesRegex(RuntimeError, "dead"):
            client._receive_message(0.01)

    def test_socket_close_failure_still_deletes_kernel(self):
        session = self.session_class.__new__(self.session_class)
        session.kernel = MagicMock()
        session.kernel.stop.side_effect = RuntimeError("socket close failed")
        session.client = MagicMock()
        session.kernel_id = "kernel-id"
        with self.assertRaisesRegex(RuntimeError, "socket close failed"):
            session.close()
        session.client.delete_kernel.assert_called_once_with("kernel-id")
        session.client._session.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
