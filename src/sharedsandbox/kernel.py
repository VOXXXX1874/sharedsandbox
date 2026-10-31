"""Small Dojo client extension for live feedback and lost-kernel detection."""

import json
import time

from dojo.core.interpreters.base import ExecutionResult
from dojo.core.interpreters.jupyter.jupyter_client import JupyterClient, JupyterKernelClient


class ObservedKernelClient(JupyterKernelClient):
    def _receive_message(self, timeout_seconds):
        message = super()._receive_message(timeout_seconds)
        if message is None:
            return None
        content = message.get("content", {})
        message_type = message.get("msg_type") or message.get("header", {}).get("msg_type")
        if message_type == "status" and content.get("execution_state") in {"dead", "restarting"}:
            raise RuntimeError(f"kernel execution state was lost: {content['execution_state']}")
        if message_type == "stream":
            print(content.get("text", ""), end="", flush=True)
        elif message_type == "error":
            print(json.dumps({"kernel_error": content}), flush=True)
        return message

    def _on_close(self, websocket, close_status_code, close_message):
        self._message_queue.put(json.dumps({"msg_type": "status", "content": {"execution_state": "dead"}}))


class ObservedJupyterClient(JupyterClient):
    def get_kernel_client(self, kernel_id):
        url = f"{self._get_ws_base_url()}/api/kernels/{kernel_id}/channels"
        return ObservedKernelClient(url, self._get_headers())


class KernelSession:
    def __init__(self, gateway, timeout):
        self.client = ObservedJupyterClient(gateway.connection_info)
        self.kernel_id = None
        self.kernel = None
        self.timeout = timeout
        try:
            specifications = self.client.list_kernel_specs()
            self.kernel_id = self.client.start_kernel(specifications["default"])
            self.kernel = self.client.get_kernel_client(self.kernel_id)
            if not self.kernel.wait_for_ready(timeout_seconds=min(60, timeout)):
                raise TimeoutError("kernel did not become ready")
        except BaseException:
            self.close()
            raise

    def execute(self, code):
        started = time.monotonic()
        result = self.kernel.execute(code, timeout_seconds=self.timeout)
        if result.timed_out:
            self.client.interrupt_kernel(self.kernel_id)
        output = list(result.output)
        for item in result.data_items:
            output.append(json.dumps({"mime_type": item.mime_type, "data": item.data}))
        return ExecutionResult(term_out=output, exec_time=time.monotonic() - started,
                               exit_code=0 if result.is_ok else 1, timed_out=result.timed_out)

    def close(self):
        try:
            if self.kernel is not None:
                self.kernel.stop()
        finally:
            try:
                if self.kernel_id is not None:
                    self.client.delete_kernel(self.kernel_id)
            finally:
                self.client._session.close()
