"""Single controller loop; worker receipts make restarts non-duplicating."""

import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from .processes import atomic_json, descendants, identity, is_alive
from .telemetry import gpu_observation
from .admission_guard import AdmissionGuard
from .model_policy import ModelPolicy
from .observations import observe
from .hardware import HardwareSampler
from .workload_summary import historical_peaks


log = logging.getLogger(__name__)


class Engine:
    def __init__(self, ledger, agent_config=None):
        self.ledger = ledger
        self.config = ledger.config
        if (self.config.mode == "agent") != (agent_config is not None):
            raise ValueError("agent mode requires agent_config; fixed policies do not use it")
        self.agent_config = agent_config
        self.policy = None
        self.last_decision = None
        self.stopped = threading.Event()
        self.children = {}
        self.errors = []
        self.ready = False
        self.thread = None
        self.telemetry = None
        self.last_observation = 0
        self.unknown_processes = {}
        self.workload_peaks = {}
        if agent_config is not None and agent_config.workload_profile_file:
            profile = json.loads(Path(agent_config.workload_profile_file).read_text())
            self.workload_peaks = historical_peaks(profile['windows'])
        self.hardware = HardwareSampler(self.config.cpu_ids) if self.config.worker_backend == "singularity" else None
        self.lock_file = (self.config.root / "control" / "controller.lock").open("a+")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock_file.close()
            raise RuntimeError("another controller owns this pool") from None
        if agent_config is not None:
            self.policy = ModelPolicy(agent_config)
            self.guard = AdmissionGuard(ledger, agent_config)
        sources = ("engine.py", "ledger.py", "model_policy.py", "action_wire.py", "admission_guard.py", "observations.py",
                   "agent_config.py", "hardware.py", "workload_summary.py", "model_transport.py")
        package = Path(__file__).resolve().parent
        atomic_json(self.config.root / "control" / "controller.json", {
            "started": time.time(), "identity": identity(), "mode": self.config.mode,
            "max_capacity": self.config.max_capacity,
            "source_hashes": {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in sources}})

    def _schedule_agent(self):
        decision = self.policy.collect()
        if decision is not None:
            decision["applied_at"] = time.time()
            decision["outcomes"] = []
            if decision["error"] is None:
                try:
                    action = decision["response"]["action"]
                    decision["outcomes"] = self.guard.apply(action, self.telemetry, self._launch)
                    self.policy.defer(action["wait_seconds"])
                except Exception as error:
                    decision["error"] = f"{type(error).__name__}: {error}"
                    log.exception("scheduler action failed validation or application")
            with (self.config.root / "control" / "agent.jsonl").open("a") as output:
                output.write(json.dumps(decision, allow_nan=False) + "\n")
            with self.ledger.transaction() as database:
                self.ledger.event(database, "agent_decision", payload=decision)
            self.last_decision = {"applied_at": decision["applied_at"], "outcomes": decision["outcomes"],
                                  "error": decision["error"]}
        if self.agent_config.deadline is None or time.time() < self.agent_config.deadline:
            if self.policy.future is None and time.monotonic() >= self.policy.next_decision:
                self.policy.request(observe(self, self.agent_config))

    def attempt_directory(self, execution):
        request = execution["request"]
        return self.config.root / "runs" / request["run_id"] / "attempts" / execution["id"]

    def _launch(self, lease):
        execution_id = lease["execution_id"]
        execution = self.ledger.get(execution_id)
        run = self.ledger.run(lease["run_id"])
        directory = self.attempt_directory(execution)
        directory.mkdir(parents=True, mode=0o700)
        (directory / "runtime").mkdir(mode=0o700)
        neighbors = [other["execution_id"] for other in self.ledger.snapshot()["leases"]
                     if other["gpu_uuid"] == lease["gpu_uuid"] and other["execution_id"] != execution_id]
        specification = {**lease, "request": execution["request"], "workspace": run["workspace"],
                         "neighbors_at_admission": neighbors,
                         "input_directory": str(self.config.input_roots[run["input_ref"]]),
                         "attempt_directory": str(directory), "image": str(self.config.image) if self.config.image else None,
                         "backend": self.config.worker_backend}
        atomic_json(directory / "request.json", execution["request"])
        atomic_json(directory / "worker_spec.json", specification)
        environment = {name: value for name, value in os.environ.items()
                       if name in {"PATH", "LD_LIBRARY_PATH", "SLURM_JOB_ID", "SLURM_STEP_ID", "LANG", "LC_ALL"}}
        from .layout import PYTHONPATH
        environment["PYTHONPATH"] = PYTHONPATH
        with (directory / "worker.log").open("w") as output:
            try:
                process = subprocess.Popen([sys.executable, "-m", "sharedsandbox.worker", str(directory / "worker_spec.json")],
                                           env=environment, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as error:
                self.ledger.finish(execution_id, {"state": "failed", "error": str(error), "cleanup_verified": True})
                return
        self.children[execution_id] = process
        record = identity(process.pid)
        if record is not None:
            self.ledger.attach_worker(execution_id, record)
            (directory / "launch_authorized").touch()

    def _reconcile(self):
        unresolved = []
        for lease in self.ledger.snapshot()["leases"]:
            execution_id = lease["execution_id"]
            execution = self.ledger.get(execution_id)
            if execution["state"] == "cleanup_failed":
                unresolved.append(execution_id)
                continue
            directory = self.attempt_directory(execution)
            if execution_id in self.children:
                self.children[execution_id].poll()
            record = json.loads(lease["identity"]) if lease["identity"] else None
            published = directory / "worker_identity.json"
            if record is None and published.exists():
                record = json.loads(published.read_text())
                if record is not None and is_alive(record):
                    self.ledger.attach_worker(execution_id, record)
                    (directory / "launch_authorized").touch()
            if record and is_alive(record):
                if (directory / "cleaning_started").exists():
                    self.ledger.mark_cleaning(execution_id)
                if execution["cancel_requested"]:
                    (directory / "cancel_requested").touch()
                continue
            result_path = directory / "result.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
                result["attempt_directory"] = str(directory)
                agent_retry = (self.config.mode == "agent" and self.agent_config.prompt_variant == "compact_aggressive")
                if (self.config.mode == "colocated" or agent_retry) and result.get("state") == "failed" and result.get("cleanup_verified"):
                    output_path = directory / "stdout.log"
                    output = "\n".join(result.get("term_out", []))
                    if output_path.exists():
                        with output_path.open("rb") as stream:
                            stream.seek(0, 2)
                            stream.seek(max(0, stream.tell() - 65536))
                            output += stream.read().decode(errors="replace")
                    gpu_oom = any(marker in output.lower() for marker in
                                  ("cuda out of memory", "cuda error: out of memory", "torch.outofmemoryerror", "cuda_error_out_of_memory"))
                    if gpu_oom:
                        if agent_retry:
                            result["gpu_oom"] = True
                            result["oom_retry"] = not execution["request"]["metadata"].get("oom_retry", False)
                        else:
                            result["oom_fallback"] = True
                self.ledger.finish(execution_id, result)
                self.children.pop(execution_id, None)
                if self.ledger.get(execution_id)["state"] == "cleanup_failed":
                    unresolved.append(execution_id)
            else:
                reason = f"worker identity or cleanup receipt unavailable: {execution_id}"
                self.ledger.quarantine(lease["gpu_uuid"], reason)
                unresolved.append(execution_id)
        self.errors = unresolved
        self.ready = not unresolved

    def tick(self):
        if self.config.worker_backend == "singularity" and time.monotonic() - self.last_observation >= 1:
            self.telemetry = gpu_observation(self.config.gpu_uuids)
            self.last_observation = time.monotonic()
            owned_pids = set()
            owned_records = {os.getpid(): identity()}
            for lease in self.ledger.snapshot()["leases"]:
                if lease["identity"]:
                    record = json.loads(lease["identity"])
                    if is_alive(record):
                        owned_pids.add(record["pid"])
                        owned_records[record["pid"]] = record
                        for process in descendants(record["pid"]):
                            owned_pids.add(process["pid"])
                            owned_records[process["pid"]] = process
            self.telemetry["host"] = self.hardware.sample(list(owned_records.values()))
            with (self.config.root / "control" / "resources.jsonl").open("a") as output:
                output.write(json.dumps(self.telemetry) + "\n")
            previous = self.unknown_processes
            self.unknown_processes = {}
            for process in self.telemetry["compute_processes"]:
                if process["pid"] in owned_pids or identity(process["pid"]) is None:
                    continue
                key = (process["gpu_uuid"], process["pid"])
                self.unknown_processes[key] = process
                self.ledger.quarantine(process["gpu_uuid"], f"unowned GPU process: {process['pid']}")
                if key not in previous:
                    log.error("GPU %s quarantined: process %s has no active worker owner", *key)
        self._reconcile()
        if not self.ready:
            return
        if self.config.mode == "agent":
            self._schedule_agent()
            return
        while (lease := self.ledger.admit()) is not None:
            self._launch(lease)

    def run(self):
        while not self.stopped.is_set():
            try:
                self.tick()
            except Exception:
                self.ready = False
                log.exception("controller loop failed; no new admission in this tick")
            self.stopped.wait(self.config.poll_seconds)

    def start(self):
        self.thread = threading.Thread(target=self.run, name="pool-controller", daemon=True)
        self.thread.start()

    def close(self):
        self.stopped.set()
        if self.thread:
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise RuntimeError("controller did not stop; retain exclusive lock")
        if self.policy is not None:
            self.policy.close()
        children = list(self.children.values())
        if children:
            def reap_detached():
                for process in children:
                    process.wait()
            threading.Thread(target=reap_detached, name="detached-worker-reaper", daemon=True).start()
        self.lock_file.close()

    def health(self):
        devices = self.ledger.snapshot()["devices"]
        return {"ready": self.ready, "accepting": self.ready and any(not device["quarantined"] and device["capacity"] > 0 for device in devices),
                "unresolved_executions": self.errors, "telemetry": self.telemetry}
