"""Save scheduling provenance and the resource samples for one replay window."""

import json
from pathlib import Path


def save_policy(directory, output):
    configuration = json.loads((directory / "config.json").read_text())
    control = Path(configuration["root"]) / "control"
    policy = json.loads((control / "controller.json").read_text())
    agent_path = directory / "agent-config.json"
    if configuration["mode"] == "agent" and agent_path.exists():
        policy["agent_config"] = json.loads(agent_path.read_text())
    (output / "policy.json").write_text(json.dumps(policy, indent=2))


def collect(directory, output, started, finished):
    configuration = json.loads((directory / "config.json").read_text())
    control = Path(configuration["root"]) / "control"
    for source, target, timestamp in (("resources.jsonl", "resource_samples.jsonl", "timestamp"),
                                       ("agent.jsonl", "agent_decisions.jsonl", "applied_at")):
        path = control / source
        with (output / target).open("w") as destination:
            if path.exists():
                with path.open() as stream:
                    for line in stream:
                        if not line.endswith("\n"):
                            break
                        record = json.loads(line)
                        if started <= record[timestamp] <= finished:
                            destination.write(line)
