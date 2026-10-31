"""The fixed mixed workload used by the scheduling ablations."""

import argparse
from itertools import zip_longest
from pathlib import Path

from sharedsandbox.processes import atomic_json


def prepare_workload(output, order="grouped", jobs_per_task=6, epochs=144, cpu_jobs=None, gpu_jobs=None):
    if order not in {"grouped", "interleaved"} or jobs_per_task < 1 or epochs < 1:
        raise ValueError("invalid workload order, count or epochs")
    cpu_jobs = jobs_per_task if cpu_jobs is None else cpu_jobs
    gpu_jobs = jobs_per_task if gpu_jobs is None else gpu_jobs
    if min(cpu_jobs, gpu_jobs) < 0 or cpu_jobs + gpu_jobs < 1:
        raise ValueError("workload needs nonnegative task counts and at least one candidate")
    output.mkdir(parents=True, exist_ok=False)
    candidates = Path(__file__).parent / "candidates"
    source = (candidates / "cactus_resnet.py").read_text()
    assignment = "epochs_per_fit = 144"
    if source.count(assignment) != 1:
        raise ValueError("candidate epoch assignment has changed")
    (output / "cactus.py").write_text(source.replace(assignment, f"epochs_per_fit = {epochs}"))
    (output / "jigsaw.py").write_text((candidates / "jigsaw_cv.py").read_text())
    cpu = [{"run_id": f"jigsaw-{index}", "task": "jigsaw-toxic-comment-classification-challenge",
            "candidate_id": "word-char-2fold", "code_file": "jigsaw.py"} for index in range(cpu_jobs)]
    gpu = [{"run_id": f"cactus-{index}", "task": "aerial-cactus-identification",
            "candidate_id": f"resnet18-{epochs}epochs", "code_file": "cactus.py"} for index in range(gpu_jobs)]
    ordered = cpu + gpu if order == "grouped" else [item for pair in zip_longest(cpu, gpu) for item in pair if item is not None]
    requests = [{**item, "attempt_id": "one", "arrival_seconds": 0, "seed": 42,
                 "timeout_seconds": 7200, "artifacts": ["submission.csv", "work.json"]} for item in ordered]
    manifest = output / "manifest.json"
    atomic_json(manifest, {"version": 1, "queue_timeout_seconds": 21600, "candidates": requests})
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Generate candidate source files and a replay manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order", choices=("grouped", "interleaved"), default="grouped")
    parser.add_argument("--jobs-per-task", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=144)
    parser.add_argument("--cpu-jobs", type=int)
    parser.add_argument("--gpu-jobs", type=int)
    args = parser.parse_args()
    if min(args.jobs_per_task, args.epochs) < 1:
        parser.error("jobs-per-task and epochs must be positive")
    print(prepare_workload(args.output.resolve(), args.order, args.jobs_per_task, args.epochs, args.cpu_jobs, args.gpu_jobs))


if __name__ == "__main__":
    main()
