"""Matched-work replay comparison, with explicit contamination checks."""

import argparse
import json
from pathlib import Path


def load_window(directory):
    summary = json.loads((directory / "summary.json").read_text())
    submitted = json.loads((directory / "submitted.json").read_text())
    executions = json.loads((directory / "executions.json").read_text())
    grades_path = directory / "grades.json"
    grades = {grade["execution_id"]: grade for grade in json.loads(grades_path.read_text())} if grades_path.exists() else {}
    candidates = {}
    for request in submitted:
        key = (request["manifest_run_id"], request["candidate_id"], request["attempt_id"])
        if key in candidates:
            raise ValueError("duplicate replay candidate identity")
        execution = executions[request["execution_id"]]
        result = execution["result"]
        work_reference = result.get("artifacts", {}).get("work.json")
        work = json.loads(Path(work_reference).read_text()) if work_reference else None
        candidates[key] = {"request": request, "execution": execution, "work": work,
                           "grade": grades.get(request["execution_id"])}
    return summary, candidates


def compare(baseline_directory, treatment_directory):
    baseline_summary, baseline = load_window(baseline_directory)
    treatment_summary, treatment = load_window(treatment_directory)
    if set(baseline) != set(treatment):
        raise ValueError("replay windows contain different candidate identities")
    findings = []
    rows = []
    baseline_environment = baseline_directory / "environment.json"
    treatment_environment = treatment_directory / "environment.json"
    if not baseline_environment.exists() or not treatment_environment.exists():
        findings.append("execution environment evidence is missing")
    elif json.loads(baseline_environment.read_text()) != json.loads(treatment_environment.read_text()):
        findings.append("execution environment or worker source differs between windows")
    for name, summary in (("baseline", baseline_summary), ("treatment", treatment_summary)):
        if summary.get("initial_active_executions") != 0 or summary.get("foreign_completions") != 0:
            findings.append(f"{name}: window was not verified free of unrelated executions")
        if summary.get("max_arrival_lateness_seconds", float("inf")) > 2:
            findings.append(f"{name}: arrival lateness exceeded two seconds")
    for key in baseline:
        before, after = baseline[key], treatment[key]
        if before["execution"]["state"] != "succeeded" or after["execution"]["state"] != "succeeded":
            findings.append(f"{key}: one or both executions did not succeed")
        for field in ("task", "code_sha256", "seed", "timeout_seconds", "arrival_seconds", "artifacts"):
            if before["request"].get(field) != after["request"].get(field):
                raise ValueError(f"candidate {key}: different {field}")
        work_matches = before["work"] is not None and after["work"] is not None
        if work_matches:
            for field in ("training_rows", "test_rows", "steps", "fits", "epochs_per_fit", "max_iterations"):
                if before["work"].get(field) != after["work"].get(field):
                    work_matches = False
        if not work_matches:
            findings.append(f"{key}: completed training work is missing or differs")
        before_grade, after_grade = before["grade"], after["grade"]
        quality_delta = None
        if before_grade and after_grade and before_grade.get("score") is not None and after_grade.get("score") is not None:
            sign = -1 if before_grade["report"]["is_lower_better"] else 1
            quality_delta = sign * (after_grade["score"] - before_grade["score"])
        else:
            findings.append(f"{key}: one or both scores are missing")
        rows.append({"identity": key, "task": before["request"]["task"], "work_matches": work_matches,
                     "baseline_state": before["execution"]["state"], "treatment_state": after["execution"]["state"],
                     "baseline_seconds": before["execution"]["finished"] - before["execution"]["admitted"] if before["execution"]["admitted"] else None,
                     "treatment_seconds": after["execution"]["finished"] - after["execution"]["admitted"] if after["execution"]["admitted"] else None,
                     "quality_delta_positive_is_better": quality_delta})
    return {"baseline": str(baseline_directory), "treatment": str(treatment_directory),
            "baseline_summary": baseline_summary, "treatment_summary": treatment_summary,
            "makespan_speedup": baseline_summary["makespan_seconds"] / treatment_summary["makespan_seconds"],
            "total_queue_reduction_seconds": baseline_summary["total_queue_seconds"] - treatment_summary["total_queue_seconds"],
            "matched_work_and_scores_verified": not findings, "findings": findings, "candidates": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("treatment", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.baseline.resolve(), args.treatment.resolve())
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
