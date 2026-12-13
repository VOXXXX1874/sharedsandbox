"""Exercise the actual no-thinking structured admission request from the pool node."""

import argparse
import json
import os
from pathlib import Path

from sharedsandbox.agent_config import AgentConfig
from sharedsandbox.model_policy import query_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation', type=Path)
    args = parser.parse_args()
    config = AgentConfig(
        model_url=os.environ["SCHEDULER_MODEL_URL"],
        token_file=Path(os.environ["SCHEDULER_MODEL_TOKEN_FILE"]),
        model=os.environ.get("SCHEDULER_MODEL_NAME", os.environ["MODEL_NAME"]),
        prompt_variant=os.environ["POOL_AGENT_PROMPT_VARIANT"],
        action_wire=os.environ.get('POOL_AGENT_ACTION_WIRE', 'full'),
        max_output_tokens=int(os.environ.get('POOL_AGENT_MAX_OUTPUT_TOKENS', '1536')),
        request_timeout_seconds=float(os.environ.get('POOL_AGENT_REQUEST_TIMEOUT_SECONDS', '120')),
        slurm_job_id=os.environ.get('SCHEDULER_MODEL_JOB_ID'),
        relay_directory=os.environ.get('SCHEDULER_MODEL_RELAY_DIRECTORY'),
    )
    observation = {"devices": [{"uuid": "GPU-probe", "capacity": 1}], "active": [],
                   "pending": [], "pending_total": 0, "free_cpu_slots": 1, "max_capacity": 1}
    if args.observation is not None:
        observation = json.loads(args.observation.read_text())
    response = query_model(config, observation)
    allowed = {item['execution_id'] for item in observation['pending']}
    devices = {device['uuid'] for device in observation['devices']}
    admissions = response['action']['admissions']
    if (any(item['execution_id'] not in allowed or item['gpu_uuid'] not in devices for item in admissions)
            or len({item['execution_id'] for item in admissions}) != len(admissions)):
        raise RuntimeError('scheduler probe proposed an unknown or repeated admission')
    print(json.dumps({"model": response["model"], "latency_seconds": response["latency_seconds"],
                      "usage": response["usage"], "prompt_variant": response["prompt_variant"],
                      'admissions': len(admissions), 'transport': response['transport'],
                      'action': response['action']}))


if __name__ == "__main__":
    main()
