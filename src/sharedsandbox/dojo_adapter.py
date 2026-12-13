"""Per-run Interpreter implementation; never changes Dojo's global registry."""

from pathlib import Path
import shutil
import threading
import time
import uuid

from dojo.core.interpreters.base import ExecutionResult, Interpreter

from .client import PoolClient


class PoolInterpreter(Interpreter):
    local = False
    factory = True

    def __init__(self, client: PoolClient, run_id: str, input_ref: str, timeout=600, seed=42,
                 workspace=None, home_gpu=None, deadline=None):
        self.client = client
        self.run_id = run_id
        self.timeout = timeout
        self.seed = seed
        self.deadline = deadline
        self.active_execution = None
        self.last_result = None
        self.lock = threading.Lock()
        registration = {"run_id": run_id, "input_ref": input_ref}
        if workspace is not None:
            registration["workspace"] = str(Path(workspace).resolve())
        if home_gpu is not None:
            registration["home_gpu"] = home_gpu
        run = self.client.register_run(**registration)
        self.working_dir = Path(run["workspace"])

    def run(self, code, reset_session=True, persist_file=False, file_name="solution.py",
            execute_code=True, include_exec_time=True):
        if not execute_code:
            raise ValueError("pool interpreter accepts complete candidate executions only")
        if not reset_session:
            raise ValueError("candidate Python state is not retained across pool executions")
        if persist_file:
            path = Path(file_name)
            if path.is_absolute() or path.name != file_name:
                raise ValueError("persisted candidate file must be a simple filename")
            code = f"from pathlib import Path\nPath({file_name!r}).write_text({code!r})\n" + code
        return self._execute(code, ["submission.csv"], "candidate")

    def run_preview(self, code, artifact="data_preview.txt"):
        return self._execute(code, [artifact], "data_preview")

    def _execute(self, code, artifacts, purpose):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("one PoolInterpreter cannot execute two candidates concurrently")
        try:
            self.last_result = None
            attempt_id = uuid.uuid4().hex
            payload = {"run_id": self.run_id, "candidate_id": attempt_id, "attempt_id": "one", "code": code,
                       "seed": self.seed, "timeout_seconds": self.timeout, "queue_timeout_seconds": self.timeout,
                       "artifacts": artifacts, "metadata": {"purpose": purpose}}
            if self.deadline is not None:
                payload["deadline"] = self.deadline
                payload["queue_timeout_seconds"] = max(0.01, self.deadline - time.time())
            def wait_timeout():
                if self.deadline is None:
                    return self.timeout * 2 + 60
                return max(0.01, self.deadline - time.time()) + 60
            started = time.monotonic()
            execution = self.client.submit(**payload)
            self.active_execution = execution["id"]
            try:
                result = self.client.wait(execution["id"], timeout=wait_timeout())
                if result.get("oom_fallback") or result.get("oom_retry"):
                    payload["attempt_id"] = "oom-retry"
                    payload["metadata"] = {**payload["metadata"], "retry_of": execution["id"]}
                    if result.get("oom_retry"):
                        payload["metadata"]["oom_retry"] = True
                    execution = self.client.submit(**payload)
                    self.active_execution = execution["id"]
                    result = self.client.wait(execution["id"], timeout=wait_timeout())
            except BaseException:
                self.client.cancel(execution["id"])
                raise
            self.last_result = result
            output = result.get("term_out", [])
            if result.get("error"):
                output = [*output, result["error"]]
            if result["state"] != "succeeded":
                output = [*output, f"Pool execution ended with state={result['state']}; requested execution limit={self.timeout}s"]
                if result.get("attempt_directory"):
                    log_path = Path(result["attempt_directory"]) / "stdout.log"
                    if log_path.is_file():
                        with log_path.open("rb") as stream:
                            stream.seek(0, 2)
                            stream.seek(max(0, stream.tell() - 8192))
                            output.append(stream.read().decode(errors="replace"))
            return ExecutionResult(term_out=output, exec_time=time.monotonic() - started,
                                   exit_code=0 if result["state"] == "succeeded" else 1,
                                   timed_out=result["state"] in {"timed_out", "expired"},
                                   eval_return=result.get("eval_return"))
        finally:
            self.active_execution = None
            self.lock.release()

    def fetch_file(self, path):
        path = Path(path).resolve()
        relative = path.relative_to(self.working_dir.resolve()).as_posix()
        if not self.last_result or self.last_result["state"] != "succeeded":
            return None
        reference = self.last_result["artifacts"].get(relative)
        if reference is None:
            return None
        source = Path(reference)
        if source.resolve() == path:
            raise ValueError("archived artifact and mutable workspace destination overlap")
        shutil.copyfile(source, path)
        return str(path)

    def cleanup_session(self):
        if self.active_execution is not None:
            self.client.cancel(self.active_execution)

    def close(self):
        self.cleanup_session()
