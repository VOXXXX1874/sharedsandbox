"""Summarize real search outcomes without treating generated work as matched."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from sharedsandbox.contracts import TERMINAL
from sharedsandbox.processes import atomic_json
from sharedsandbox.experiments.analyze_agent_ablation import task_overlap
from sharedsandbox.experiments.model_lane_metrics import summarize_snapshots
from sharedsandbox.experiments.scheduling_timeline import summarize_schedule


def first_solution_seconds(path, window_started):
    if not path.exists() or window_started is None:
        return None
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if not records:
        return None

    def logged_timestamp(record):
        value = datetime.fromisoformat(record["timestamp"])
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()

    root = records[0]
    discrepancy = root["data"]["creation_time"] - logged_timestamp(root)
    offset = round(discrepancy / 900) * 900
    if abs(discrepancy - offset) >= 5:
        raise ValueError(f"cannot reconcile Dojo journal timestamp: {path}")
    valid = [logged_timestamp(record) + offset - window_started for record in records
             if not record["data"]["is_buggy"] and record["data"]["metric"] is not None]
    return min(valid, default=None)


def summarize_search_window(directory):
    directory = Path(directory)
    if (directory / "invalid.json").exists() or (directory / "unsafe_health.json").exists():
        raise ValueError(f"invalid search window: {directory}")
    summary = json.loads((directory / "summary.json").read_text())
    measurements = json.loads((directory / "measurements.json").read_text())
    plan = json.loads((directory / "plan.json").read_text())
    searches = json.loads((directory / "searches.json").read_text())
    environment = json.loads((directory / "environment.json").read_text())
    executions = json.loads((directory / "executions.json").read_text())
    if any(record["state"] not in TERMINAL or not (record.get("result") or {}).get("cleanup_verified")
           for record in executions.values()):
        raise ValueError(f"search window has unverified execution cleanup: {directory}")
    candidates = [record for record in executions.values() if record["request"]["metadata"]["purpose"] == "candidate"]
    tasks = {search["run_id"]: search["task"] for search in searches}
    task_executions = {execution_id: {**record, "request": {**record["request"], "metadata": {
        **record["request"]["metadata"], "task": tasks[record["run_id"]]}}}
        for execution_id, record in executions.items() if record["request"]["metadata"]["purpose"] == "candidate"}
    for search in searches:
        journal_path = directory / "searches" / search["run_id"] / "checkpoint/journal.jsonl"
        nodes = [json.loads(line) for line in journal_path.read_text().splitlines()] if journal_path.exists() else []
        valid = [node for node in nodes if not node["is_buggy"] and node["metric"] is not None]
        if valid:
            maximize = valid[0]["metric_maximize"]
            best = (max if maximize else min)(valid, key=lambda node: node["metric"])
            search["selected_validation_score"] = best["metric"]
            search["selected_private_score"] = best.get("metric_info", {}).get("score")
            search["selected_node_id"] = best["id"]
        else:
            search["selected_validation_score"] = None
            search["selected_private_score"] = None
        search["valid_nodes"] = len(valid)
        search["first_solution_seconds"] = first_solution_seconds(
            journal_path.parent.parent / "json/JOURNAL.jsonl", summary.get("started"))
        search["candidate_nodes"] = sum(bool(node.get("code")) for node in nodes)
        usages = [metric.get("usage", {}) for node in nodes for metric in node.get("operators_metrics", [])]
        search["generator_usage"] = {"calls": len(usages),
                                     "prompt_tokens": sum(usage.get("prompt_tokens", 0) for usage in usages),
                                     "completion_tokens": sum(usage.get("completion_tokens", 0) for usage in usages),
                                     "call_latency_seconds_sum": sum(usage.get("latency", 0) for usage in usages)}
        search["duration_seconds"] = (search["summary"]["finished"] - search["summary"]["started"]
                                      if search.get("summary") else None)
        search.pop("command", None)
    devices = measurements["time_weighted_resources"].get("devices", {})
    configuration = environment["pool_config"]
    policy = ("agent" if configuration["mode"] == "agent" else
              "naive" if configuration["colocated_capacity"] == 1 else "colocate")
    metric_paths = [*directory.glob("*-metrics-before.prom"), *directory.glob("*-metrics-after.prom")]
    model_lanes = None
    if metric_paths:
        if len(metric_paths) != 2:
            raise ValueError(f"expected two model metrics snapshots: {directory}")
        model_lanes = summarize_snapshots(directory / f"{directory.name}-metrics-before.prom",
                                          directory / f"{directory.name}-metrics-after.prom")
    solution_times = sorted(search["first_solution_seconds"] for search in searches
                            if search["first_solution_seconds"] is not None)
    candidate_states = dict(Counter(record["state"] for record in candidates))
    valid_nodes = sum(search["valid_nodes"] for search in searches)
    window_hours = summary["makespan_seconds"] / 3600
    task_outcomes = {}
    for task in dict.fromkeys(plan["tasks"]):
        task_searches = [search for search in searches if search["task"] == task]
        states = Counter(record["state"] for record in candidates if tasks[record["run_id"]] == task)
        task_nodes = sum(search["valid_nodes"] for search in task_searches)
        task_outcomes[task] = {
            "searches": len(task_searches),
            "searches_with_solution": sum(search["valid_nodes"] > 0 for search in task_searches),
            "candidate_states": dict(states),
            "candidate_successes_per_hour": states["succeeded"] / window_hours if window_hours > 0 else None,
            "valid_nodes": task_nodes,
            "valid_nodes_per_hour": task_nodes / window_hours if window_hours > 0 else None,
        }
    return {"directory": str(directory), "policy": policy, "tasks": plan["tasks"], "model_lanes": model_lanes,
            "solution_discovery_seconds": solution_times,
            "time_to_ten_seconds": solution_times[9] if len(solution_times) >= 10 else None,
            "time_to_all_seconds": solution_times[-1] if solution_times and len(solution_times) == len(searches) else None,
            "fixed_capacity": configuration["colocated_capacity"] if policy != "agent" else None,
            "resource_profile": plan.get("resource_profile", "natural"),
            "controls": {name: plan[name] for name in ("seed", "steps", "timeout", "budget", "wall_seconds")},
            "environment": environment, "makespan_seconds": summary["makespan_seconds"],
            "searches_completed": summary["searches_completed"],
            "searches_with_solution": sum(search["valid_nodes"] > 0 for search in searches),
            "candidate_states": candidate_states,
            "candidate_attempts": len(candidates),
            "candidate_successes_per_hour": candidate_states.get("succeeded", 0) / window_hours if window_hours > 0 else None,
            "valid_nodes": valid_nodes,
            "valid_nodes_per_hour": valid_nodes / window_hours if window_hours > 0 else None,
            "oom_fallbacks": sum(bool((record.get("result") or {}).get("oom_fallback")) for record in candidates),
            "agent_gpu_ooms": sum(bool((record.get("result") or {}).get("gpu_oom")) for record in candidates),
            "agent_oom_retries": sum(record["request"]["metadata"].get("oom_retry") is True for record in candidates),
            "candidate_queue_seconds": sum((record["admitted"] or record["finished"]) - record["submitted"] for record in candidates),
            "maximum_concurrent_leases": measurements["maximum_concurrent_leases"],
            "candidate_scheduling": summarize_schedule(task_executions, summary["started"], summary["finished"]) if task_executions else None,
            "candidate_task_overlap": task_overlap(task_executions, summary["started"], summary["finished"]) if task_executions else None,
            "time_weighted_gpu": devices, "time_weighted_host": measurements["time_weighted_resources"].get("host", {}),
            "scheduler": {name: measurements[name] for name in
                          ("model_decisions", "model_failures", "model_latency_seconds_total", "prompt_tokens", "completion_tokens")},
            "task_outcomes": task_outcomes, "searches": searches}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    windows = [summarize_search_window(directory) for directory in args.directories]
    groups = {}
    for window in windows:
        key = (tuple(window["tasks"]), window["resource_profile"], window["controls"]["seed"])
        controls = window["controls"]
        if key in groups and groups[key] != controls:
            raise ValueError("same-task windows must have identical search controls")
        groups[key] = controls
    atomic_json(args.output, {"matched_candidate_work": False,
                             "limitation": "Adaptive stochastic generation changes candidates; single runs do not establish causal speedup or confidence intervals.",
                             "windows": windows})
    for window in windows:
        print(json.dumps({name: window[name] for name in
                          ("directory", "policy", "makespan_seconds", "searches_with_solution", "candidate_states", "maximum_concurrent_leases")}))


if __name__ == "__main__":
    main()
