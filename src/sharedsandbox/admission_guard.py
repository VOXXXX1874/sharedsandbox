"""Deterministic validation and memory reservations for model-proposed actions."""

import math
import time

from .contracts import RequestError
from .observations import host_memory


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RequestError(f"{name} must be a positive integer")
    return value


def validate_action(action, pool_config):
    if not isinstance(action, dict) or set(action) != {"capacities", "admissions", "wait_seconds", "reason"}:
        raise RequestError("scheduler action must have capacities, admissions, wait_seconds, reason")
    if not isinstance(action["reason"], str) or len(action["reason"]) > 2000:
        raise RequestError("reason must be a short string")
    wait = action["wait_seconds"]
    if isinstance(wait, bool) or not isinstance(wait, (int, float)) or not math.isfinite(wait) or not 0 <= wait <= 60:
        raise RequestError("wait_seconds must be finite and in 0..60")
    capacities, admissions = action["capacities"], action["admissions"]
    if not isinstance(capacities, list) or len(capacities) > len(pool_config.gpu_uuids):
        raise RequestError("invalid capacity action count")
    if not isinstance(admissions, list) or len(admissions) > pool_config.max_capacity * len(pool_config.gpu_uuids):
        raise RequestError("invalid admission action count")
    seen_gpus = set()
    seen_executions = set()
    for capacity in capacities:
        if not isinstance(capacity, dict) or set(capacity) != {"gpu_uuid", "capacity"}:
            raise RequestError("invalid capacity action fields")
        gpu_uuid = capacity["gpu_uuid"]
        if not isinstance(gpu_uuid, str) or gpu_uuid not in pool_config.gpu_uuids or gpu_uuid in seen_gpus:
            raise RequestError("unknown or repeated GPU in capacity action")
        seen_gpus.add(gpu_uuid)
        value = capacity["capacity"]
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= pool_config.max_capacity:
            raise RequestError("capacity exceeds configured bounds")
    for admission in admissions:
        if not isinstance(admission, dict) or set(admission) != {"execution_id", "gpu_uuid", "estimated_memory_mib", "estimated_host_memory_mib"}:
            raise RequestError("invalid admission action fields")
        execution_id = admission["execution_id"]
        if not isinstance(execution_id, str) or not execution_id or execution_id in seen_executions:
            raise RequestError("invalid or repeated execution ID")
        seen_executions.add(execution_id)
        if not isinstance(admission["gpu_uuid"], str) or admission["gpu_uuid"] not in pool_config.gpu_uuids:
            raise RequestError("admission GPU is outside the pool")
        positive_integer(admission["estimated_memory_mib"], "estimated_memory_mib")
        positive_integer(admission["estimated_host_memory_mib"], "estimated_host_memory_mib")
    return action


class AdmissionGuard:
    def __init__(self, ledger, config):
        self.ledger = ledger
        self.config = config

    def _memory_check(self, gpu_uuid, gpu_mib, host_mib, telemetry):
        if telemetry is None:
            return "GPU telemetry is missing or stale"
        age = time.time() - telemetry["timestamp"]
        if not math.isfinite(age) or not 0 <= age <= self.config.telemetry_max_age_seconds:
            return "GPU telemetry is missing or stale"
        device = telemetry["devices"].get(gpu_uuid)
        if device is None or any(not isinstance(device.get(name), (int, float)) or isinstance(device[name], bool)
                                 or not math.isfinite(device[name]) or device[name] < 0
                                 for name in ("memory_total_mib", "memory_used_mib")):
            return "GPU memory observation is unavailable"
        if device["memory_total_mib"] == 0 or device["memory_used_mib"] > device["memory_total_mib"]:
            return "GPU memory observation is inconsistent"
        snapshot = self.ledger.snapshot()
        with self.ledger.transaction() as database:
            reservations = {row["execution_id"]: dict(row) for row in database.execute("SELECT * FROM reservations")}
        if any(lease["execution_id"] not in reservations for lease in snapshot["leases"]):
            return "an active lease has no persisted memory reservation"
        memory = host_memory(snapshot["leases"])
        gpu_pending = 0
        host_pending = 0
        for lease in snapshot["leases"]:
            estimate = reservations[lease["execution_id"]]
            owned = memory["by_execution"].get(lease["execution_id"], {"pids": [], "rss_mib": 0})
            host_pending += max(0, estimate["host_mib"] - owned["rss_mib"])
            if lease["gpu_uuid"] == gpu_uuid:
                measured_gpu = sum(process["memory_used_mib"] for process in telemetry.get("compute_processes", [])
                                   if process["gpu_uuid"] == gpu_uuid and process["pid"] in owned["pids"]
                                   and process["memory_used_mib"] is not None
                                   and math.isfinite(process["memory_used_mib"]) and process["memory_used_mib"] >= 0)
                gpu_pending += max(0, estimate["gpu_mib"] - measured_gpu)
        if device["memory_used_mib"] + gpu_pending + gpu_mib + self.config.memory_headroom_mib > device["memory_total_mib"]:
            return "GPU memory use, reservations and safety headroom exceed the device budget"
        if memory["pool_process_rss_mib"] + host_pending + host_mib > self.config.host_memory_budget_mib:
            return "pool host RAM use and reservations exceed the budget"
        if host_pending + host_mib + self.config.minimum_host_available_mib > memory["host_available_mib"]:
            return "host available RAM would fall below the safety margin"
        return None

    def apply(self, action, telemetry, launch):
        validate_action(action, self.ledger.config)
        outcomes = []
        retry_gpus = set()
        for item in action["capacities"]:
            self.ledger.set_capacity(item["gpu_uuid"], item["capacity"])
            outcomes.append({"kind": "capacity", **item, "accepted": True})
        for item in action["admissions"]:
            rejection = None
            gpu_mib = max(item["estimated_memory_mib"], self.config.minimum_reservation_mib)
            host_mib = max(item["estimated_host_memory_mib"], 128)
            execution = self.ledger.get(item["execution_id"])
            oom_retry = execution["request"]["metadata"].get("oom_retry") is True
            if item["gpu_uuid"] in retry_gpus:
                rejection = "GPU reserved for an isolated OOM retry in this decision"
            if rejection is None and oom_retry:
                snapshot = self.ledger.snapshot()
                if any(lease["gpu_uuid"] == item["gpu_uuid"] for lease in snapshot["leases"]):
                    rejection = "OOM retry requires an otherwise idle GPU"
            if self.config.deadline is not None and time.time() >= self.config.deadline:
                rejection = rejection or "pool scheduling deadline has passed"
            if rejection is None:
                rejection = self._memory_check(item["gpu_uuid"], gpu_mib, host_mib, telemetry)
            lease = None
            if rejection is None:
                lease = self.ledger.admit(execution_id=item["execution_id"], gpu_uuid=item["gpu_uuid"], reservation=(gpu_mib, host_mib))
                if lease is None:
                    rejection = "request is no longer eligible, run is busy, GPU capacity is full or CPU slots are exhausted"
            if lease is not None:
                launch(lease)
                if oom_retry:
                    retry_gpus.add(item["gpu_uuid"])
            outcomes.append({"kind": "admission", **item, "reserved_gpu_mib": gpu_mib, "reserved_host_mib": host_mib,
                             "accepted": lease is not None, "rejection": rejection, "lease": lease})
        return outcomes
