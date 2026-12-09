"""Compare archived split and shared windows with the same search controls."""

import argparse
import json
from pathlib import Path

from sharedsandbox.processes import atomic_json


WORKLOADS = ("mixed", "random", "same")


def candidate_wait_breakdown(executions):
    groups = {"admitted": {"count": 0, "total_seconds": 0.0},
              "never_admitted": {"count": 0, "total_seconds": 0.0}}
    for execution in executions.values():
        if execution["request"]["metadata"]["purpose"] != "candidate":
            continue
        admitted = execution["admitted"]
        group = groups["never_admitted" if admitted is None else "admitted"]
        group["count"] += 1
        group["total_seconds"] += (execution["finished"] if admitted is None else admitted) - execution["submitted"]
    for group in groups.values():
        group["mean_seconds"] = group["total_seconds"] / group["count"] if group["count"] else None
    return groups


def match_controls(window):
    environment = window["environment"]
    pool = environment["pool_config"]
    policy = window["archived_policy"]
    agent = {key: value for key, value in policy["agent_config"].items()
             if key not in {"model_url", "token_file", "deadline"}}
    return (window["tasks"], window["controls"], window["resource_profile"],
            [(search["task"], search["seed"]) for search in window["searches"]],
            {key: environment[key] for key in ("model_id", "model_revision", "model_name", "source_hashes")},
            {key: pool[key] for key in ("mode", "max_capacity", "cpus_per_execution", "image")},
            len(pool["cpu_ids"]), len(pool["gpu_uuids"]), agent, policy["source_hashes"])


def summarize(window):
    scheduler = window["scheduler"]
    successes = scheduler["model_decisions"] - scheduler["model_failures"]
    states = window["candidate_states"]
    attempts = window["candidate_attempts"]
    queue_seconds = window["candidate_queue_seconds"]
    hours = window["makespan_seconds"] / 3600
    schedule = window["candidate_scheduling"] or {}
    return {
        "directory": window["directory"], "window_hours": hours,
        "endpoint_metrics": window["model_lanes"],
        "scheduler_calls": scheduler["model_decisions"], "scheduler_failures": scheduler["model_failures"],
        "scheduler_success_mean_seconds": scheduler["model_latency_seconds_total"] / successes if successes else None,
        "candidate_states": states, "candidate_attempts": attempts,
        "candidate_successes_per_hour": states.get("succeeded", 0) / hours,
        "candidate_queue_seconds_total": queue_seconds,
        "candidate_queue_seconds_per_submission": queue_seconds / attempts if attempts else None,
        "candidate_wait_breakdown": window["candidate_wait_breakdown"],
        "idle_with_pending_seconds": schedule.get("idle_with_pending_seconds", 0),
        "mean_active_leases": schedule.get("mean_active_leases", 0),
        "max_active_leases": max((int(count) for count in schedule.get("lease_concurrency_seconds", {})), default=0),
        "valid_nodes": sum(search["valid_nodes"] for search in window["searches"]),
        "searches_completed": window["searches_completed"],
        "searches_with_solution": len(window["solution_discovery_seconds"]),
        "time_to_first_seconds": next(iter(window["solution_discovery_seconds"]), None),
        "time_to_ten_seconds": window["time_to_ten_seconds"],
        "time_to_all_seconds": window["time_to_all_seconds"],
    }


def compare(windows, label):
    expected = {(workload, mode): f"{label}-{workload}-{mode}" for workload in WORKLOADS for mode in ("split", "shared")}
    indexed = {Path(window["directory"]).name: window for window in windows}
    if len(windows) != len(expected) or indexed.keys() != set(expected.values()):
        raise ValueError("expected one archived split and shared window for each matrix workload")
    pairs = {}
    for workload in WORKLOADS:
        split, shared = (indexed[expected[workload, mode]] for mode in ("split", "shared"))
        if match_controls(split) != match_controls(shared) or any(window["policy"] != "agent" for window in (split, shared)):
            raise ValueError(f"non-matching search controls: {workload}")
        if set(split["model_lanes"] or {}) != {"generator", "scheduler"} or set(shared["model_lanes"] or {}) != {"shared"}:
            raise ValueError(f"unexpected model metric endpoints: {workload}")
        pairs[workload] = {"split": summarize(split), "shared": summarize(shared)}
    return {"pairs": pairs, "matched_candidate_work": False,
            "notes": ["Shared endpoint metrics combine generation and scheduling; use the scheduler-side success latency and failure counts for role-specific comparison.",
                      "Candidate waits include waiting until expiry for requests never admitted.",
                      "Generated candidates vary; one run per condition cannot establish causal speedup."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path, help="analysis.json written after all six windows finish")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text())
    for window in matrix["windows"]:
        archive = args.matrix.parent.parent / Path(window["directory"]).name
        window["archived_policy"] = json.loads((archive / "policy.json").read_text())
        window["candidate_wait_breakdown"] = candidate_wait_breakdown(json.loads((archive / "executions.json").read_text()))
    atomic_json(args.output, compare(matrix["windows"], args.matrix.parent.name))


if __name__ == "__main__":
    main()
