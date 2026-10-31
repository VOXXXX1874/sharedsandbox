"""Summarize measured scheduling overhead, concurrency and useful work."""

import argparse
import json
from pathlib import Path
import statistics

from sharedsandbox.experiments.resource_timeline import summarize_timeline
from sharedsandbox.experiments.scheduling_timeline import summarize_schedule


def summarize(directory):
    summary = json.loads((directory / "summary.json").read_text())
    executions = json.loads((directory / "executions.json").read_text())
    marks = []
    candidates = []
    for execution_id, execution in executions.items():
        if execution["admitted"] is not None:
            marks.extend([(execution["admitted"], 1), (execution["finished"], -1)])
        result = execution["result"]
        work_path = result.get("artifacts", {}).get("work.json")
        work = json.loads(Path(work_path).read_text()) if work_path else None
        candidates.append({"execution_id": execution_id, "run_id": execution["run_id"], "state": execution["state"],
                           "queue_seconds": (execution["admitted"] or execution["finished"]) - execution["submitted"],
                           "startup_seconds": result.get("startup_seconds"), "kernel_execution_seconds": result.get("exec_time"),
                           "cleanup_seconds": result.get("cleanup_seconds"), "archive_seconds": result.get("archive_seconds"),
                           "work": work})
    active = 0
    maximum = 0
    for timestamp, change in sorted(marks):
        active += change
        maximum = max(maximum, active)
    decisions_path = directory / "agent_decisions.jsonl"
    decisions = [json.loads(line) for line in decisions_path.read_text().splitlines()] if decisions_path.exists() else []
    responses = [decision["response"] for decision in decisions if decision["response"]]
    latencies = [response["latency_seconds"] for response in responses]
    rejected = [outcome for decision in decisions for outcome in decision["outcomes"] if not outcome["accepted"]]
    admission_decisions = sum(any(outcome.get("kind") == "admission" and outcome["accepted"]
                                 for outcome in decision["outcomes"]) for decision in decisions)
    resource_path = directory / "resource_samples.jsonl"
    resources = [json.loads(line) for line in resource_path.read_text().splitlines()] if resource_path.exists() else []
    device_samples = {}
    for observation in resources:
        for gpu_uuid, device in observation["devices"].items():
            device_samples.setdefault(gpu_uuid, []).append(device)
    devices = {}
    for gpu_uuid, samples in device_samples.items():
        memory = [sample["memory_used_mib"] for sample in samples if sample["memory_used_mib"] is not None]
        utilization = [sample["gpu_utilization_percent"] for sample in samples if sample["gpu_utilization_percent"] is not None]
        power = [sample.get("power_watts") for sample in samples if sample.get("power_watts") is not None]
        devices[gpu_uuid] = {"sample_count": len(samples), "peak_memory_mib": max(memory) if memory else None,
                             "mean_gpu_utilization_percent": statistics.mean(utilization) if utilization else None,
                             "gpu_busy_at_least_90_percent_fraction": sum(value >= 90 for value in utilization) / len(utilization) if utilization else None,
                             "gpu_idle_below_10_percent_fraction": sum(value < 10 for value in utilization) / len(utilization) if utilization else None,
                             "mean_power_watts": statistics.mean(power) if power else None}
    host_samples = [record["host"] for record in resources if "host" in record]
    hardware = {"sample_count": len(host_samples)}
    for name in ("assigned_cpu_busy_percent", "assigned_cpu_iowait_percent", "pool_process_cpu_cores",
                 "pool_process_rss_mib", "pool_process_count", "pool_process_threads", "host_available_mib", "host_swap_used_mib"):
        values = [record[name] for record in host_samples if record.get(name) is not None]
        hardware[name] = {"mean": statistics.mean(values), "maximum": max(values), "minimum": min(values)} if values else None
    if host_samples:
        hardware["cpu_ids"] = host_samples[0]["cpu_ids"]
        hardware["physical_cores"] = host_samples[0]["physical_cores"]
    return {"directory": str(directory), "makespan_seconds": summary["makespan_seconds"],
            "executions": summary["executions"], "succeeded": summary["succeeded"],
            "maximum_concurrent_leases": maximum, "total_queue_seconds": summary["total_queue_seconds"],
            "model_decisions": len(decisions), "model_failures": sum(bool(decision["error"]) for decision in decisions),
            "model_latency_seconds_total": sum(latencies), "model_latency_seconds_mean": statistics.mean(latencies) if latencies else None,
            "prompt_tokens": sum(response["usage"].get("prompt_tokens", 0) for response in responses),
            "completion_tokens": sum(response["usage"].get("completion_tokens", 0) for response in responses),
            "decisions_with_accepted_admissions": admission_decisions,
            "decisions_without_accepted_admissions": len(decisions) - admission_decisions,
            "rejected_actions": rejected, "devices": devices, "hardware": hardware, "candidates": candidates,
            "scheduling_timeline": summarize_schedule(executions, summary["started"], summary["finished"]),
            "time_weighted_resources": summarize_timeline(resources)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.directory.resolve())
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
