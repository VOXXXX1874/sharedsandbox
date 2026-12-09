"""Window deltas for each independently scraped vLLM endpoint."""

import math
import re


ENDPOINT_SEPARATOR = "# SCHEDULER ENDPOINT"
METRICS = ("request_queue_time_seconds", "e2e_request_latency_seconds", "time_to_first_token_seconds")
SAMPLE = re.compile(r"^vllm:(\w+_(?:count|sum))(\{.*\})?\s+(\S+)$")


def parse_snapshot(path):
    text = path.read_text()
    sections = text.split(ENDPOINT_SEPARATOR)
    if len(sections) > 2:
        raise ValueError(f"duplicate scheduler metrics section: {path}")
    parsed = {}
    lanes = ("generator", "scheduler") if len(sections) == 2 else ("shared",)
    for role, section in zip(lanes, sections, strict=True):
        samples = {}
        for line in section.splitlines():
            match = SAMPLE.fullmatch(line)
            if match:
                name, labels, value = match.groups()
                metric = name.rsplit("_", 1)[0]
                if metric in METRICS:
                    value = float(value)
                    if (name, labels) in samples or not math.isfinite(value) or value < 0:
                        raise ValueError(f"invalid histogram series: {path}: {line}")
                    samples[name, labels] = value
        parsed[role] = samples
    return parsed


def summarize_snapshots(before_path, after_path):
    before, after = map(parse_snapshot, (before_path, after_path))
    if before.keys() != after.keys():
        raise ValueError("model lanes changed during the window")
    result = {}
    for role, samples in after.items():
        baseline = before[role]
        if not baseline.keys() <= samples.keys():
            raise ValueError(f"histogram series disappeared from {role}")
        deltas = {key: value - baseline.get(key, 0) for key, value in samples.items()}
        if any(value < 0 for value in deltas.values()):
            raise ValueError(f"model counters reset during the {role} window")
        metrics = {}
        for metric in METRICS:
            counts = {labels: value for (name, labels), value in deltas.items() if name == metric + "_count"}
            sums = {labels: value for (name, labels), value in deltas.items() if name == metric + "_sum"}
            if not counts or counts.keys() != sums.keys():
                raise ValueError(f"missing histogram series for {role}: {metric}")
            count = int(sum(counts.values()))
            total = sum(sums.values())
            metrics[metric] = {"requests": count, "total_seconds": total, "mean_seconds": total / count if count else None}
        result[role] = metrics
    return result
