"""Launch an isolated service inside an already occupied interactive Slurm step."""

import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--cpus", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not os.environ.get("SLURM_STEP_ID") or os.environ.get("ALLOCATION") != os.environ.get("SLURM_JOB_ID"):
        parser.error("must run inside the requested allocation's interactive step")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if args.gpu not in visible or not args.gpu:
        parser.error("GPU must be one of the current step's CUDA_VISIBLE_DEVICES entries")
    selected = set()
    for part in args.cpus.split(","):
        bounds = part.split("-")
        selected.update(range(int(bounds[0]), int(bounds[-1]) + 1))
    if not selected or not selected <= os.sched_getaffinity(0):
        parser.error("CPU selection must be a nonempty subset of the current step's affinity")
    if not args.command:
        parser.error("missing command")
    os.sched_setaffinity(0, selected)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.execvp(args.command[0], args.command)


if __name__ == "__main__":
    main()
