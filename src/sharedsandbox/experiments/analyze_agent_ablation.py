"""Attribute observed idle intervals without subtracting overlapped model time."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from sharedsandbox.experiments.scheduling_timeline import summarize_schedule
from sharedsandbox.processes import atomic_json


def merge_intervals(intervals):
    merged = []
    for started, finished in sorted(intervals):
        if finished < started:
            raise ValueError("interval end precedes start")
        if merged and started <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(finished, merged[-1][1]))
        else:
            merged.append((started, finished))
    return merged


def overlap_seconds(first, second):
    return sum(max(0, min(end_first, end_second) - max(start_first, start_second))
               for start_first, end_first in merge_intervals(first)
               for start_second, end_second in merge_intervals(second))


def attribute_intervals(executions, started, finished, calls):
    schedule = summarize_schedule(executions, started, finished)
    events = defaultdict(lambda: [0, 0])
    for execution in executions.values():
        events[execution["submitted"]][1] += 1
        admitted = execution["admitted"]
        if admitted is None:
            events[execution["finished"]][1] -= 1
        else:
            events[admitted][0] += 1
            events[admitted][1] -= 1
            events[execution["finished"]][0] -= 1
    events[finished]
    idle = []
    active = 0
    pending = 0
    previous = started
    for timestamp, (active_change, pending_change) in sorted(events.items()):
        if not active and pending and timestamp > previous:
            idle.append((previous, timestamp))
        active += active_change
        pending += pending_change
        previous = timestamp
    clipped = [(max(started, begin), min(finished, end)) for begin, end in calls
               if begin < finished and end > started]
    call_seconds = sum(end - begin for begin, end in merge_intervals(clipped))
    overlap = overlap_seconds(idle, clipped)
    return {"scheduling": schedule, "model_call_union_seconds": call_seconds,
            "model_call_during_zero_active_pending_seconds": overlap,
            "model_call_outside_zero_active_pending_seconds": call_seconds - overlap,
            "zero_active_pending_intervals": idle,
            "trace_seconds_after_deleting_all_zero_active_pending":
                finished - started - schedule["idle_with_pending_seconds"]}


def task_overlap(executions, started, finished):
    summarize_schedule(executions, started, finished)
    events = defaultdict(list)
    for execution in executions.values():
        task = execution["request"]["metadata"]["task"]
        events[execution["submitted"]].append((task, 0, 1))
        if execution["admitted"] is None:
            events[execution["finished"]].append((task, 0, -1))
        else:
            events[execution["admitted"]].append((task, 1, -1))
            events[execution["finished"]].append((task, -1, 0))
    events[finished]
    active = Counter()
    pending = Counter()
    combinations = defaultdict(float)
    waiting = defaultdict(float)
    previous = started
    for timestamp, changes in sorted(events.items()):
        duration = timestamp - previous
        running_tasks = sorted(task for task, count in active.items() if count)
        combinations["|".join(running_tasks) or "none"] += duration
        if running_tasks:
            for task, count in pending.items():
                if count and not active[task]:
                    waiting[task] += duration
        for task, active_change, pending_change in changes:
            active[task] += active_change
            pending[task] += pending_change
        previous = timestamp
    return {"active_task_combinations_seconds": dict(combinations),
            "task_pending_while_only_other_tasks_active_seconds": dict(waiting)}


def capacity_retry(decision):
    response = decision.get("response")
    if not response:
        return False
    observation = decision["observation"]
    capacities = {device["uuid"]: device["capacity"] for device in observation["devices"]}
    capacities.update({item["gpu_uuid"]: item["capacity"] for item in response["action"]["capacities"]})
    active = Counter(item["gpu_uuid"] for item in observation["active"])
    return observation["free_cpu_slots"] > 0 and any(
        outcome["kind"] == "admission" and not outcome["accepted"]
        and active[outcome["gpu_uuid"]] >= capacities[outcome["gpu_uuid"]]
        for outcome in decision["outcomes"])


def analyze_window(directory):
    summary = json.loads((directory / "summary.json").read_text())
    executions = json.loads((directory / "executions.json").read_text())
    if summary["succeeded"] != summary["executions"] or any(
            execution["state"] != "succeeded" for execution in executions.values()):
        raise ValueError("analysis requires a complete successful window")
    path = directory / "agent_decisions.jsonl"
    decisions = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    responses = [decision["response"] for decision in decisions if decision.get("response")]
    calls = [(response["started"], response["finished"]) for response in responses]
    result = attribute_intervals(executions, summary["started"], summary["finished"], calls)
    result["task_overlap"] = task_overlap(executions, summary["started"], summary["finished"])
    result.update({"directory": str(directory), "makespan_seconds": summary["makespan_seconds"],
                   "executions": len(executions), "decisions": len(decisions),
                   "decisions_with_admission": sum(any(outcome.get("kind") == "admission" and outcome["accepted"]
                                                       for outcome in decision["outcomes"]) for decision in decisions),
                   "full_capacity_retries_with_free_cpu_slots": [
                       {"applied_seconds": decision["applied_at"] - summary["started"],
                        "action": decision["response"]["action"]}
                       for decision in decisions if capacity_retry(decision)],
                   "rejections": dict(Counter(outcome.get("rejection") for decision in decisions
                                              for outcome in decision["outcomes"] if not outcome["accepted"])),
                   "action_reasons": [response["action"]["reason"] for response in responses],
                   "unique_code_hashes": len({hashlib.sha256(execution["request"]["code"].encode()).hexdigest()
                                               for execution in executions.values()}),
                   "task_counts": dict(Counter(execution["request"]["metadata"]["task"]
                                               for execution in executions.values())),
                   "seeds": sorted({execution["request"]["seed"] for execution in executions.values()})})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("windows", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"method": "Observed interval intersection, not a simulated zero-latency policy. "
                        "Deleting zero-active gaps holds the remaining observed trace fixed; "
                        "it does not bound effects of earlier admissions while other work runs.",
              "windows": [analyze_window(directory.resolve()) for directory in args.windows]}
    atomic_json(args.output, result)
    for window in result["windows"]:
        print(Path(window["directory"]).name, json.dumps({key: value for key, value in window.items()
              if key in ("makespan_seconds", "model_call_union_seconds", "model_call_during_zero_active_pending_seconds",
                         "decisions", "decisions_with_admission", "unique_code_hashes", "task_counts")}))


if __name__ == "__main__":
    main()
