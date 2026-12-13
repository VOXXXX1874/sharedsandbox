"""Bounded concurrent real Dojo searches, with immutable pool evidence."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import sqlite3
import ssl
import subprocess
import sys
import time
from urllib.error import URLError

from sharedsandbox.client import PoolClient
from sharedsandbox.contracts import TERMINAL
from sharedsandbox.experiments.window_evidence import collect, save_policy
from sharedsandbox.experiments.summarize_window import summarize
from sharedsandbox.processes import atomic_json


def query_health(client, timeout=120):
    deadline = time.monotonic() + timeout
    while True:
        try:
            return client.health()
        except (URLError, TimeoutError, ConnectionError) as error:
            cause = error.reason if isinstance(error, URLError) else error
            if isinstance(cause, ssl.SSLError) or not isinstance(cause, (TimeoutError, ConnectionError)):
                raise
            if time.monotonic() >= deadline:
                raise
            print(f'Transient pool health failure; retrying: {error}', file=sys.stderr, flush=True)
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--budget", type=int, default=1500)
    parser.add_argument("--wall-seconds", type=int, default=2400)
    parser.add_argument("--pool-url", default="https://localhost:18443")
    parser.add_argument("--model-url", default=os.environ.get("MODEL_URL", "http://127.0.0.1:18080/v1"))
    parser.add_argument("--resource-profile", choices=("natural", "complementary"), default="natural")
    args = parser.parse_args()
    if not 0 < args.budget < args.wall_seconds <= 10800 or args.timeout <= 0 or args.steps < 0:
        parser.error("require 0 < budget < wall-seconds <= 10800, timeout > 0, steps >= 0")
    directory = args.directory.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    client = PoolClient(args.pool_url, (directory / "tls/token").read_text().strip(), directory / "tls/server.crt")
    readiness_deadline = time.monotonic() + 120
    while True:
        try:
            initial = client.health()
            if initial["ready"]:
                break
        except OSError:
            pass
        if time.monotonic() >= readiness_deadline:
            raise TimeoutError("pool did not become ready")
        time.sleep(1)
    if not initial["ready"] or any(count for state, count in initial["counts"].items() if state not in TERMINAL):
        raise RuntimeError("search window requires a healthy idle pool")
    save_policy(directory, output)
    package = Path(__file__).resolve().parents[1]
    sources = ("dojo_adapter.py", "dojo_solver.py", "dojo_task.py", "gateway.py", "experiments/dojo_search.py", "experiments/search_window.py")
    atomic_json(output / "environment.json", {
        "pool_config": json.loads((directory / "config.json").read_text()),
        "model_id": os.environ.get("MODEL_ID"), "model_revision": os.environ.get("MODEL_REVISION"),
        "model_name": os.environ.get("MODEL_NAME"),
        "source_hashes": {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in sources}})
    atomic_json(output / "plan.json", {**vars(args), "directory": str(directory), "output": str(output)})
    started = time.time()
    processes = []
    handles = []
    searches = []
    unsafe_health = None
    failure = None
    wall_stopped = set()
    try:
        for index, task in enumerate(args.tasks):
            run_id = f"{output.name}-s{args.seed + index}-{index}"
            search_output = output / "searches" / run_id
            search_output.parent.mkdir(exist_ok=True)
            handle = (output / f"search-{index}.log").open("w")
            handles.append(handle)
            command = [sys.executable, "-m", "sharedsandbox.experiments.dojo_search", "--directory", str(directory),
                       "--output", str(search_output), "--task", task, "--seed", str(args.seed + index),
                       "--steps", str(args.steps), "--timeout", str(args.timeout), "--budget", str(args.budget),
                       "--pool-url", args.pool_url, "--model-url", args.model_url, "--data-preview"]
            command.extend(["--resource-profile", args.resource_profile])
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(process)
            searches.append({"run_id": run_id, "task": task, "seed": args.seed + index, "pid": process.pid,
                             "command": command, "launched": time.time()})
        atomic_json(output / "searches.json", searches)
        while any(process.poll() is None for process in processes) and time.time() - started < args.wall_seconds:
            time.sleep(5)
            health = query_health(client, timeout=min(120, max(0, args.wall_seconds - (time.time() - started))))
            if health.get("unresolved_executions"):
                unsafe_health = health
                break
    except BaseException as error:
        failure = error
    finally:
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    if unsafe_health is None and failure is None and time.time() - started >= args.wall_seconds:
                        wall_stopped.add(process.pid)
                except ProcessLookupError:
                    pass
        for process in processes:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        for handle in handles:
            handle.close()
    database = sqlite3.connect(f"file:{directory / 'pool/control/ledger.sqlite3'}?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    run_ids = {search["run_id"] for search in searches}
    rows = database.execute("SELECT id,run_id FROM executions").fetchall()
    database.close()
    executions = {row["id"]: client.get(row["id"]) for row in rows if row["run_id"] in run_ids}
    for execution_id, execution in executions.items():
        if execution["state"] not in TERMINAL:
            client.cancel(execution_id)
    cleanup_deadline = time.monotonic() + 90
    while any(execution["state"] not in TERMINAL for execution in executions.values()):
        if unsafe_health is not None:
            atomic_json(output / "unsafe_health.json", unsafe_health)
            atomic_json(output / "executions.json", executions)
            collect(directory, output, started, time.time())
            raise RuntimeError("unverified pool cleanup; stop experiments and preserve this invalid window")
        if time.monotonic() >= cleanup_deadline:
            raise RuntimeError("pool cleanup did not finish; do not start another window")
        time.sleep(1)
        executions = {execution_id: client.get(execution_id) for execution_id in executions}
        if any(execution["state"] == "cleanup_failed" for execution in executions.values()):
            raise RuntimeError("unverified pool cleanup; stop experiments")
    finished = time.time()
    for execution_id, execution in executions.items():
        archived = output / "attempts" / execution_id
        archived.mkdir(parents=True)
        if execution.get("request", {}).get("code"):
            (archived / "candidate.py").write_text(execution["request"]["code"])
        result = execution.get("result") or {}
        archived_artifacts = {}
        for relative, source in result.get("artifacts", {}).items():
            destination = archived / "artifacts" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            archived_artifacts[relative] = str(destination)
        execution["archived_artifacts"] = archived_artifacts
        if result.get("attempt_directory"):
            for name in ("stdout.log", "runner_result.json", "worker_spec.json", "result.json"):
                source = Path(result["attempt_directory"]) / name
                if source.exists():
                    shutil.copyfile(source, archived / name)
    for search, process in zip(searches, processes):
        search["returncode"] = process.returncode
        search["wall_stopped"] = process.pid in wall_stopped and process.returncode in (-signal.SIGTERM, -signal.SIGKILL)
        summary_path = output / "searches" / search["run_id"] / "summary.json"
        search["summary"] = json.loads(summary_path.read_text()) if summary_path.exists() else None
    atomic_json(output / "searches.json", searches)
    atomic_json(output / "executions.json", executions)
    summary = {"started": started, "finished": finished, "makespan_seconds": finished - started,
               "executions": len(executions), "succeeded": sum(record["state"] == "succeeded" for record in executions.values()),
               "total_queue_seconds": sum((record["admitted"] or record["finished"]) - record["submitted"] for record in executions.values()),
               "searches_completed": sum(search["returncode"] == 0 for search in searches),
               "searches_with_solution": sum(bool(search["summary"] and search["summary"]["has_solution"]) for search in searches)}
    atomic_json(output / "summary.json", summary)
    collect(directory, output, started, finished)
    atomic_json(output / "measurements.json", summarize(output))
    print(json.dumps(summary), flush=True)
    if failure is not None:
        atomic_json(output / "invalid.json", {"reason": f"{type(failure).__name__}: {failure}"})
        raise failure
    if unsafe_health is not None:
        atomic_json(output / "unsafe_health.json", unsafe_health)
        raise RuntimeError("pool reported unresolved executions during the window")
    if any(search["returncode"] != 0 and not search["wall_stopped"] for search in searches):
        atomic_json(output / "invalid.json", {"reason": "search exited unsuccessfully without reaching the wall limit"})
        raise SystemExit(1)


if __name__ == "__main__":
    main()
