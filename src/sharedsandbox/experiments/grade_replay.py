"""Trusted CPU-only grading of immutable attempt submissions."""

import argparse
import json
from pathlib import Path
import time
import traceback


def grade(directory, data_directory):
    from dojo.tasks.mlebench.evaluate import evaluate_submission

    submitted = json.loads((directory / "submitted.json").read_text())
    executions = json.loads((directory / "executions.json").read_text())
    results = []
    for candidate in submitted:
        execution = executions[candidate["execution_id"]]
        result = execution["result"]
        record = {"execution_id": candidate["execution_id"], "task": candidate["task"], "state": execution["state"]}
        if execution["state"] == "succeeded":
            artifact = Path(result["artifacts"]["submission.csv"])
            output = directory / "grading" / candidate["execution_id"]
            output.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            try:
                score, report = evaluate_submission(artifact, data_directory, candidate["task"], output)
                record.update({"score": score, "report": report, "artifact": str(artifact)})
            except Exception:
                record["grading_error"] = traceback.format_exc()
            record["grading_seconds"] = time.monotonic() - started
        results.append(record)
        (directory / "grades.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(record), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--data-directory", type=Path, required=True)
    args = parser.parse_args()
    grade(args.directory.resolve(), args.data_directory.resolve())


if __name__ == "__main__":
    main()
