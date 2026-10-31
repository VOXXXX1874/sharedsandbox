"""One lease supervisor: survives controller disconnects and owns cleanup."""

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from .processes import atomic_json, become_subreaper, clean_descendants, descendants, identity
from .telemetry import process_resources


def artifact_path(workspace, relative):
    path = workspace / relative
    if not path.parent.resolve().is_relative_to(workspace.resolve()):
        raise ValueError(f"artifact parent escapes workspace: {relative}")
    return path


def execute(specification):
    become_subreaper()
    attempt = Path(specification["attempt_directory"])
    workspace = Path(specification["workspace"])
    request = specification["request"]
    atomic_json(attempt / "worker_identity.json", identity())
    cancelled = False

    def request_stop(signum, frame):
        nonlocal cancelled
        cancelled = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    handshake_deadline = time.monotonic() + 30
    while not (attempt / "launch_authorized").exists():
        if cancelled or time.monotonic() > handshake_deadline:
            atomic_json(attempt / "result.json", {"state": "failed", "cleanup_verified": True, "error": "controller did not authorize launch"})
            return
        time.sleep(0.05)
    os.sched_setaffinity(0, specification["cpu_ids"])
    started = time.time()
    started_monotonic = time.monotonic()
    execution_budget = min(request["timeout_seconds"], (request.get("deadline") or float("inf")) - started)
    deadline_monotonic = started_monotonic + max(0, execution_budget)
    state = "failed"
    result = {"artifacts": {}, "execution_id": specification["execution_id"], "started": started,
              "neighbors_at_admission": specification.get("neighbors_at_admission", [])}
    process = None
    try:
        for relative in request["artifacts"]:
            old = artifact_path(workspace, relative)
            if old.is_dir() and not old.is_symlink():
                raise ValueError(f"artifact path is a directory: {relative}")
            old.unlink(missing_ok=True)
        environment = {name: value for name, value in os.environ.items()
                       if name in {"PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "SLURM_JOB_ID", "SLURM_STEP_ID", "LANG", "LC_ALL"}}
        environment.update({"CUDA_VISIBLE_DEVICES": specification["gpu_uuid"], "PYTHONUNBUFFERED": "1"})
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            environment[name] = str(len(specification["cpu_ids"]))
        with (attempt / "stdout.log").open("w") as output, (attempt / "resources.jsonl").open("w") as resources:
            process = subprocess.Popen([sys.executable, "-m", "sharedsandbox.runner", str(attempt / "worker_spec.json")],
                                       env=environment, cwd=workspace, stdout=output, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            atomic_json(attempt / "runner_identity.json", identity(process.pid))
            while process.poll() is None:
                now = time.time()
                if cancelled or (attempt / "cancel_requested").exists():
                    state = "cancelled"
                    break
                if time.monotonic() >= deadline_monotonic:
                    state = "timed_out"
                    break
                resources.write(json.dumps({"timestamp": now, "processes": process_resources(descendants(os.getpid()))}) + "\n")
                resources.flush()
                time.sleep(0.2)
            else:
                runner_result = attempt / "runner_result.json"
                if runner_result.is_file():
                    result.update(json.loads(runner_result.read_text()))
                result["runner_exit_code"] = process.returncode
                if cancelled or (attempt / "cancel_requested").exists():
                    state = "cancelled"
                elif time.monotonic() >= deadline_monotonic:
                    state = "timed_out"
                else:
                    state = "succeeded" if process.returncode == 0 and result.get("exit_code") == 0 else "failed"
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        cleanup_start = time.time()
        (attempt / "cleaning_started").touch()
        cleanup = clean_descendants()
        if process is not None:
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                cleanup["verified"] = False
        result["cleanup"] = cleanup
        result["cleanup_verified"] = cleanup["verified"]
        result["cleanup_seconds"] = time.time() - cleanup_start
        archive_started = time.monotonic()
        if state == "succeeded" and cleanup["verified"]:
            try:
                for relative in request["artifacts"]:
                    source = artifact_path(workspace, relative)
                    if source.is_symlink() or not source.is_file():
                        raise FileNotFoundError(f"missing fresh artifact: {relative}")
                    destination = attempt / "artifacts" / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, destination)
                    result["artifacts"][relative] = str(destination)
            except Exception:
                state = "failed"
                result["error"] = traceback.format_exc()
        result["archive_seconds"] = time.monotonic() - archive_started
        result.update({"state": state, "finished": time.time(), "elapsed_seconds": time.time() - started,
                       "workspace_may_contain_partial_files": state != "succeeded"})
        atomic_json(attempt / "result.json", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("specification", type=Path)
    args = parser.parse_args()
    execute(json.loads(args.specification.read_text()))


if __name__ == "__main__":
    main()
