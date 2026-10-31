"""Replay fixed code and arrival offsets through the same HTTPS service."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from sharedsandbox.client import PoolClient
from sharedsandbox.contracts import TERMINAL
from sharedsandbox.experiments.window_evidence import collect, save_policy


def replay(directory, manifest_path, output_directory, url="https://localhost:18443", require_idle=False):
    client = PoolClient(url, (directory / "tls/token").read_text().strip(), directory / "tls/server.crt")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1:
        raise ValueError("unsupported replay manifest")
    output_directory.mkdir(parents=True, exist_ok=False)
    initial_health = client.health()
    initial_active = sum(count for state, count in initial_health["counts"].items() if state not in TERMINAL)
    if require_idle and initial_active:
        raise RuntimeError("controlled replay requires an idle pool")
    configuration = json.loads((directory / "config.json").read_text())
    image = Path(configuration["image"])
    image_stat = image.stat()
    package = Path(__file__).resolve().parents[1]
    execution_files = ("worker.py", "runner.py", "kernel.py", "gateway.py", "processes.py", "contracts.py", "config.py", "telemetry.py")
    environment = {"gpu_uuids": configuration["gpu_uuids"], "cpu_ids": configuration["cpu_ids"],
                   "cpus_per_execution": configuration["cpus_per_execution"], "image": str(image),
                   "image_size_bytes": image_stat.st_size, "image_mtime_ns": image_stat.st_mtime_ns,
                   "execution_source_hashes": {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in execution_files}}
    (output_directory / "environment.json").write_text(json.dumps(environment, indent=2))
    save_policy(directory, output_directory)
    (output_directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    submitted = []
    prepared = []
    for candidate in sorted(manifest["candidates"], key=lambda item: item["arrival_seconds"]):
        code = (manifest_path.parent / candidate["code_file"]).resolve().read_text()
        run_id = f"{output_directory.name}-{candidate['run_id']}"
        registration = {"run_id": run_id, "input_ref": candidate["task"]}
        if manifest.get("home_gpu"):
            registration["home_gpu"] = manifest["home_gpu"]
        client.register_run(**registration)
        prepared.append((candidate, code, run_id))
    started = time.time()
    for candidate, code, run_id in prepared:
        remaining = started + candidate["arrival_seconds"] - time.time()
        if remaining > 0:
            time.sleep(remaining)
        execution = client.submit(run_id=run_id, candidate_id=candidate["candidate_id"], attempt_id=candidate["attempt_id"],
                                  code=code, seed=candidate["seed"], timeout_seconds=candidate["timeout_seconds"],
                                  queue_timeout_seconds=manifest.get("queue_timeout_seconds", 3600), artifacts=candidate.get("artifacts", ["submission.csv"]),
                                  metadata={"replay": output_directory.name, "task": candidate["task"], "arrival_seconds": candidate["arrival_seconds"]})
        item = {**candidate, "manifest_run_id": candidate["run_id"], "run_id": run_id, "execution_id": execution["id"],
                "code_sha256": hashlib.sha256(code.encode()).hexdigest(), "actual_arrival_seconds": execution["submitted"] - started,
                "acknowledgement_seconds": time.time() - started}
        submitted.append(item)
        (output_directory / "submitted.json").write_text(json.dumps(submitted, indent=2))
        print(json.dumps({"event": "submitted", **item}), flush=True)
    pending = {item["execution_id"] for item in submitted}
    outcomes = {}
    while pending:
        for execution_id in list(pending):
            execution = client.get(execution_id)
            if execution["state"] == "cleanup_failed":
                raise RuntimeError(f"cleanup failed; inspect {execution_id} before continuing")
            if execution["state"] in TERMINAL:
                outcomes[execution_id] = execution
                pending.remove(execution_id)
                (output_directory / "executions.json").write_text(json.dumps(outcomes, indent=2))
                print(json.dumps({"event": "finished", "execution_id": execution_id, "state": execution["state"]}), flush=True)
        if pending:
            time.sleep(0.5)
    ended = max(outcome["finished"] for outcome in outcomes.values())
    final_health = client.health()
    observed_completions = sum(final_health["counts"].get(state, 0) - initial_health["counts"].get(state, 0) for state in TERMINAL)
    summary = {"started": started, "finished": ended, "makespan_seconds": ended - started,
               "executions": len(outcomes), "succeeded": sum(outcome["state"] == "succeeded" for outcome in outcomes.values()),
               "total_queue_seconds": sum((outcome["admitted"] or outcome["finished"]) - outcome["submitted"] for outcome in outcomes.values()),
               "initial_health": initial_health, "initial_active_executions": initial_active,
               "foreign_completions": observed_completions - len(outcomes),
               "max_arrival_lateness_seconds": max(item["actual_arrival_seconds"] - item["arrival_seconds"] for item in submitted),
               "health": final_health}
    (output_directory / "summary.json").write_text(json.dumps(summary, indent=2))
    collect(directory, output_directory, started, time.time())
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="https://localhost:18443")
    parser.add_argument("--require-idle", action="store_true")
    args = parser.parse_args()
    replay(args.directory.resolve(), args.manifest.resolve(), args.output.resolve(), args.url, args.require_idle)


if __name__ == "__main__":
    main()
