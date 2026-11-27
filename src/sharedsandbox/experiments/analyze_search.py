"""Summarize real search outcomes without treating generated work as matched."""

import argparse
from collections import Counter
import json
from pathlib import Path

from sharedsandbox.contracts import TERMINAL
from sharedsandbox.processes import atomic_json
from sharedsandbox.experiments.analyze_agent_ablation import task_overlap
from sharedsandbox.experiments.scheduling_timeline import summarize_schedule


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
    return {"directory": str(directory), "policy": policy, "tasks": plan["tasks"],
            "fixed_capacity": configuration["colocated_capacity"] if policy != "agent" else None,
            "resource_profile": plan.get("resource_profile", "natural"),
            "controls": {name: plan[name] for name in ("seed", "steps", "timeout", "budget", "wall_seconds")},
            "environment": environment, "makespan_seconds": summary["makespan_seconds"],
            "searches_completed": summary["searches_completed"], "searches_with_solution": summary["searches_with_solution"],
            "candidate_states": dict(Counter(record["state"] for record in candidates)),
            "candidate_attempts": len(candidates),
            "oom_fallbacks": sum(bool((record.get("result") or {}).get("oom_fallback")) for record in candidates),
            "candidate_queue_seconds": sum((record["admitted"] or record["finished"]) - record["submitted"] for record in candidates),
            "maximum_concurrent_leases": measurements["maximum_concurrent_leases"],
            "candidate_scheduling": summarize_schedule(task_executions, summary["started"], summary["finished"]) if task_executions else None,
            "candidate_task_overlap": task_overlap(task_executions, summary["started"], summary["finished"]) if task_executions else None,
            "time_weighted_gpu": devices, "time_weighted_host": measurements["time_weighted_resources"].get("host", {}),
            "scheduler": {name: measurements[name] for name in
                          ("model_decisions", "model_failures", "model_latency_seconds_total", "prompt_tokens", "completion_tokens")},
            "searches": searches}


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
