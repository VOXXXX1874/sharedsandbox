import json
from pathlib import Path
import tempfile
import unittest

from sharedsandbox.experiments.compare_results import compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def window(self, name, makespan=10, steps=100, score=0.4, foreign=0, source="same"):
        directory = self.root / name
        directory.mkdir()
        summary = {"makespan_seconds": makespan, "total_queue_seconds": makespan / 2,
                   "initial_active_executions": 0, "foreign_completions": foreign, "max_arrival_lateness_seconds": 0.1}
        request = {"manifest_run_id": "run", "candidate_id": "candidate", "attempt_id": "one", "execution_id": "execution",
                   "task": "task", "code_sha256": source, "seed": 42, "timeout_seconds": 600, "arrival_seconds": 0,
                   "artifacts": ["submission.csv", "work.json"]}
        work = directory / "work.json"
        work.write_text(json.dumps({"steps": steps, "training_rows": 1000, "fits": 2}))
        executions = {"execution": {"state": "succeeded", "admitted": 1, "finished": makespan + 1,
                                     "result": {"artifacts": {"work.json": str(work)}}}}
        grades = [{"execution_id": "execution", "score": score, "report": {"is_lower_better": True}}]
        for filename, value in (("summary.json", summary), ("submitted.json", [request]), ("executions.json", executions),
                                ("grades.json", grades), ("environment.json", {"cpu_ids": [0], "image": "same.sif"})):
            (directory / filename).write_text(json.dumps(value))
        return directory

    def test_equal_work_reports_speed_and_quality_direction(self):
        result = compare(self.window("baseline"), self.window("treatment", makespan=5, score=0.3))
        self.assertTrue(result["matched_work_and_scores_verified"])
        self.assertEqual(result["makespan_speedup"], 2)
        self.assertAlmostEqual(result["candidates"][0]["quality_delta_positive_is_better"], 0.1)

    def test_faster_by_training_less_is_not_matched_work(self):
        result = compare(self.window("baseline"), self.window("treatment", makespan=5, steps=50))
        self.assertFalse(result["matched_work_and_scores_verified"])
        self.assertFalse(result["candidates"][0]["work_matches"])

    def test_unrelated_completed_executions_invalidate_controlled_window(self):
        result = compare(self.window("baseline"), self.window("treatment", foreign=1))
        self.assertFalse(result["matched_work_and_scores_verified"])

    def test_changed_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "code_sha256"):
            compare(self.window("baseline"), self.window("treatment", source="changed"))


if __name__ == "__main__":
    unittest.main()
