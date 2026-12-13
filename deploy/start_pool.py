"""Start the pool using only the devices and CPUs of its Slurm step."""

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from sharedsandbox.processes import atomic_json
from sharedsandbox.slurm_gpu import step_gpu_uuid, step_gpu_uuids


directory, mode = Path(sys.argv[1]), sys.argv[2]
repository = Path(os.environ["PROJECT_ROOT"])
gpu_count = int(os.environ.get("POOL_GPUS", "1"))
gpu_uuids = [step_gpu_uuid()] if gpu_count == 1 else step_gpu_uuids()
if gpu_count < 1 or len(gpu_uuids) != gpu_count:
    raise RuntimeError(f"expected {gpu_count} Slurm GPUs, got {len(gpu_uuids)}")
model_directory = Path(os.environ.get("MODEL_RUNTIME_DIR", str(repository / "runtime/model")))
model_step = model_directory / "step.json"
if model_step.exists():
    model = json.loads(model_step.read_text())
    if model.get("job_id") == os.environ["SLURM_JOB_ID"] and model.get("gpu_uuid") in gpu_uuids:
        raise RuntimeError("model and execution steps must use different GPUs")
tasks = ["spooky-author-identification", "leaf-classification", "aerial-cactus-identification",
         "jigsaw-toxic-comment-classification-challenge"]
configuration = {"root": str(directory / "pool"), "gpu_uuids": gpu_uuids,
                 "cpu_ids": sorted(os.sched_getaffinity(0)),
                 "cpus_per_execution": int(os.environ.get("POOL_CPUS_PER_EXECUTION", "1")),
                 "max_capacity": int(os.environ.get("POOL_MAX_CAPACITY", "10")),
                 "colocated_capacity": int(os.environ.get("POOL_COLOCATED_CAPACITY", "6")), "mode": mode,
                 "input_roots": {task: str(repository / "assets/mlebench" / task / "prepared/public") for task in tasks},
                 "image": str(repository / "assets/execution.sif")}
atomic_json(directory / "config.json", configuration)
atomic_json(directory / "step.json", {"job_id": os.environ["SLURM_JOB_ID"], "step_id": os.environ["SLURM_STEP_ID"],
                                     "pid": os.getpid(), "started": time.time(), "mode": mode,
                                     "owns_step": os.environ.get("IN_CURRENT_SLURM_STEP") != "1"})
arguments = [sys.executable, "-m", "sharedsandbox", "--config", str(directory / "config.json"),
             "--certificate", str(directory / "tls/server.crt"), "--private-key", str(directory / "tls/server.key"),
             "--token-file", str(directory / "tls/token"), "--host", "0.0.0.0", "--port", os.environ["POOL_PORT"]]
if mode == "agent":
    job = subprocess.check_output(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]], text=True)
    end_time = next(field.split("=", 1)[1] for field in job.split() if field.startswith("EndTime="))
    split = os.environ.get("MODEL_LANES") == "split"
    model_url = os.environ.get("MODEL_URL", f"http://127.0.0.1:{os.environ['MODEL_PORT']}/v1")
    token_file = os.environ.get("MODEL_TOKEN_FILE", str(model_directory / "token"))
    if split:
        model_url = os.environ.get("SCHEDULER_MODEL_URL", f"http://127.0.0.1:{os.environ.get('SCHEDULER_MODEL_PORT', '18081')}/v1")
        token_file = os.environ.get("SCHEDULER_MODEL_TOKEN_FILE", str(model_directory / "scheduler/token"))
    agent = {"model_url": model_url, "model": os.environ.get("SCHEDULER_MODEL_NAME", os.environ["MODEL_NAME"]) if split else os.environ["MODEL_NAME"], "token_file": token_file,
             "deadline": datetime.fromisoformat(end_time).timestamp() - 180,
             "interval_seconds": float(os.environ.get("POOL_AGENT_INTERVAL_SECONDS", "3")),
             "max_output_tokens": int(os.environ.get("POOL_AGENT_MAX_OUTPUT_TOKENS", "1536")),
             "request_timeout_seconds": float(os.environ.get("POOL_AGENT_REQUEST_TIMEOUT_SECONDS", "120")),
             "memory_headroom_mib": int(os.environ.get("POOL_GPU_HEADROOM_MIB", "8192")),
             "minimum_host_available_mib": int(os.environ.get("POOL_HOST_AVAILABLE_MIB", "4096")),
             "prompt_variant": os.environ.get("POOL_AGENT_PROMPT_VARIANT", "baseline"),
             "action_wire": os.environ.get("POOL_AGENT_ACTION_WIRE", "full"),
             "workload_profile_file": os.environ.get("POOL_WORKLOAD_PROFILE_FILE"),
             "slurm_job_id": os.environ.get("SCHEDULER_MODEL_JOB_ID") if split else None,
             "relay_directory": os.environ.get("SCHEDULER_MODEL_RELAY_DIRECTORY") if split else None,
             "host_memory_budget_mib": int(os.environ.get("POOL_HOST_MEMORY_MIB", "32768"))}
    atomic_json(directory / "agent-config.json", agent)
    arguments.extend(["--agent-config", str(directory / "agent-config.json")])
os.execv(sys.executable, arguments)
