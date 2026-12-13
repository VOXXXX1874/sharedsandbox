"""Bounded scheduling observations built from the service's resource ledger."""

import json
import time
from pathlib import Path

from .processes import descendants, is_alive
from .telemetry import process_resources
from .workload_summary import summarize, with_historical_peaks


def tail_text(path, limit):
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell() - limit * 4))
        return stream.read().decode(errors="replace")[-limit:]


def host_memory(leases):
    fields = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        fields[name] = int(value.split()[0])
    records = {}
    by_execution = {}
    for lease in leases:
        if not lease["identity"]:
            continue
        record = json.loads(lease["identity"])
        if is_alive(record):
            owned = [record, *descendants(record["pid"]) ]
            by_execution[lease["execution_id"]] = {"pids": [process["pid"] for process in owned],
                                                   "rss_mib": sum(process["rss_kib"] for process in process_resources(owned)) / 1024}
            for process in owned:
                records[process["pid"]] = process
    resources = process_resources(list(records.values()))
    return {"pool_process_rss_mib": sum(record["rss_kib"] for record in resources) / 1024,
            "host_available_mib": fields["MemAvailable"] / 1024,
            "host_total_mib": fields["MemTotal"] / 1024, "by_execution": by_execution}


def execution_view(engine, execution, config, include_feedback=False):
    request = execution["request"]
    compact = config.prompt_variant == "compact_aggressive"
    view = {"execution_id": execution["id"], "run_id": execution["run_id"], "candidate_id": execution["candidate_id"],
            "state": execution["state"], "queued_seconds": time.time() - execution["submitted"],
            "timeout_seconds": request["timeout_seconds"], "deadline": request.get("deadline"),
            "code_characters_total": len(request["code"])}
    if compact:
        view["workload"] = summarize(request["code"])
        view["purpose"] = request["metadata"].get("purpose", "candidate")
        view["oom_retry"] = request["metadata"].get("oom_retry") is True
    else:
        view["code"] = request["code"][:config.code_characters]
        view["metadata"] = request["metadata"]
    if execution["admitted"]:
        view["held_seconds"] = time.time() - execution["admitted"]
    if include_feedback:
        directory = engine.attempt_directory(execution)
        if not compact:
            view["stdout_tail"] = tail_text(directory / "stdout.log", config.feedback_characters)
            view["resources_tail"] = tail_text(directory / "resources.jsonl", config.feedback_characters)
        view["phase"] = "cleaning" if (directory / "cleaning_started").exists() else execution["state"]
        if execution["result"]:
            result = execution["result"]
            fields = ("state", "exit_code", "exec_time", "elapsed_seconds", "cleanup_verified", "gpu_oom")
            view["result"] = {name: result.get(name) for name in (fields if compact else (*fields, "error"))}
    return view


def observe(engine, config):
    snapshot = engine.ledger.snapshot()
    compact = config.prompt_variant == "compact_aggressive"
    with engine.ledger.transaction() as database:
        reservations = {row["execution_id"]: dict(row) for row in database.execute("SELECT * FROM reservations")}
        tasks = dict(database.execute("SELECT id, input_ref FROM runs")) if compact else {}
    active = []
    used_cpus = set()
    for lease in snapshot["leases"]:
        execution = engine.ledger.get(lease["execution_id"])
        view = execution_view(engine, execution, config, include_feedback=True)
        view["gpu_uuid"] = lease["gpu_uuid"]
        view["cpu_ids"] = json.loads(lease["cpu_ids"])
        view["memory_reservation"] = reservations.get(lease["execution_id"])
        used_cpus.update(view["cpu_ids"])
        active.append(view)
    with engine.ledger.transaction() as database:
        recent = database.execute("SELECT * FROM executions WHERE finished IS NOT NULL ORDER BY finished DESC LIMIT 6").fetchall()
    completed = [execution_view(engine, engine.ledger._execution(row), config, include_feedback=True) for row in recent]
    pending = [execution_view(engine, execution, config) for execution in snapshot["queued"][:config.pending_limit]]
    memory = host_memory(snapshot["leases"])
    if compact:
        for view in (*pending, *active, *completed):
            view['task'] = tasks.get(view['run_id'])
            if view['purpose'] == 'candidate':
                view['workload'] = with_historical_peaks(view['workload'], view['task'], engine.workload_peaks)
        processes = (engine.telemetry or {}).get("compute_processes", [])
        for view in active:
            owned = memory["by_execution"].get(view["execution_id"], {})
            pids = set(owned.get("pids", ()))
            readings = [process["memory_used_mib"] for process in processes
                        if process["gpu_uuid"] == view["gpu_uuid"] and process["pid"] in pids
                        and process["memory_used_mib"] is not None]
            view["sampled_gpu_mib"] = sum(readings) if readings else None
            view["sampled_rss_mib"] = owned.get("rss_mib")
    return {"timestamp": time.time(), "deadline": config.deadline,
            "remaining_seconds": max(0, config.deadline - time.time()) if config.deadline is not None else None,
            "devices": snapshot["devices"], "telemetry": engine.telemetry,
            "host_memory": memory, "host_memory_budget_mib": config.host_memory_budget_mib,
            "memory_headroom_mib": config.memory_headroom_mib,
            "minimum_reservation_mib": config.minimum_reservation_mib,
            "last_decision": engine.last_decision,
            "max_capacity": engine.config.max_capacity, "cpus_per_execution": engine.config.cpus_per_execution,
            "free_cpu_slots": (len(engine.config.cpu_ids) - len(used_cpus)) // engine.config.cpus_per_execution,
            "pending_total": len(snapshot["queued"]),
            "pending": pending,
            "active": active, "recent_completed": completed}
