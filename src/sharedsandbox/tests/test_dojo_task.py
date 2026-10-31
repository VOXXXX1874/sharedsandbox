import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


@unittest.skipUnless(importlib.util.find_spec("dataclasses_json"), "requires the aira-dojo environment")
class ArchivedTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sharedsandbox.dojo_task import ArchivedMLEBenchTask
        from dojo.core.interpreters.base import ExecutionResult
        cls.task_class = ArchivedMLEBenchTask
        cls.output_class = ExecutionResult

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.artifact = self.root / "archive" / "submission.csv"
        self.artifact.parent.mkdir()
        self.artifact.write_text("id,prediction\n1,.5\n")
        self.task = self.task_class.__new__(self.task_class)
        self.task.cfg = SimpleNamespace(submission_fname="submission.csv", cache_dir=str(self.root / "data"),
                                        name="test-competition", results_output_dir=str(self.root / "grades"))
        self.task.competition = object()
        self.interpreter = MagicMock()
        self.interpreter.run.return_value = self.output_class.get_empty()
        self.interpreter.run.return_value.exit_code = 0
        self.interpreter.last_result = {"execution_id": "attempt-one", "artifacts": {"submission.csv": str(self.artifact)}}
        self.state = {"solver_interpreter": self.interpreter}
        self.validate = self.enterContext(patch("sharedsandbox.dojo_task.validate_submission", return_value=(True, "valid")))
        self.grade = self.enterContext(patch("sharedsandbox.dojo_task.evaluate_submission", return_value=(.8, {"score": .8})))

    def test_step_grades_immutable_attempt(self):
        state, feedback = self.task.step_task(self.state, "```python\nprint(42)\n```")
        self.assertIs(state, self.state)
        self.assertTrue(feedback["valid_solution"])
        self.validate.assert_called_once_with(self.artifact, self.task.competition)
        self.grade.assert_called_once_with(self.artifact, self.root / "data", "test-competition", self.root / "grades/attempt-one")
        self.interpreter.fetch_file.assert_not_called()
        self.assertTrue(self.artifact.exists())

    def test_final_fitness_uses_same_archive_path(self):
        self.task.evaluate_fitness("print(42)", interpreter=self.interpreter)
        self.assertEqual(self.grade.call_args.args[0], self.artifact)
        self.interpreter.fetch_file.assert_not_called()
        self.interpreter.last_result["execution_id"] = "attempt-two"
        self.task.evaluate_fitness("print(43)", state=self.state)
        self.assertEqual(self.grade.call_args.args[3], self.root / "grades/attempt-two")

    def test_failed_or_timed_out_execution_never_grades_stale_artifact(self):
        for exit_code, timed_out in ((1, False), (0, True)):
            with self.subTest(exit_code=exit_code, timed_out=timed_out):
                self.interpreter.run.return_value.exit_code = exit_code
                self.interpreter.run.return_value.timed_out = timed_out
                self.task.evaluate_fitness("pass", interpreter=self.interpreter)
                self.validate.assert_not_called()
                self.grade.assert_not_called()

    def test_missing_artifact_or_result_is_not_graded(self):
        self.interpreter.last_result["artifacts"] = {}
        self.task.evaluate_fitness("pass", interpreter=self.interpreter)
        self.interpreter.last_result = None
        self.task.evaluate_fitness("pass", interpreter=self.interpreter)
        self.grade.assert_not_called()

    def test_invalid_submission_is_not_graded(self):
        self.validate.return_value = (False, "invalid columns")
        feedback = self.task.evaluate_fitness("pass", interpreter=self.interpreter)
        self.assertFalse(feedback["valid_solution"])
        self.grade.assert_not_called()

    def test_invalid_python_never_submits(self):
        self.task.step_task(self.state, "```python\nif\n```")
        self.interpreter.run.assert_not_called()
        self.grade.assert_not_called()

    def test_grading_failure_is_visible_and_preserves_artifact(self):
        self.grade.side_effect = RuntimeError("grader failed")
        with self.assertRaisesRegex(RuntimeError, "grader failed"):
            self.task.evaluate_fitness("pass", interpreter=self.interpreter)
        self.assertTrue(self.artifact.exists())


if __name__ == "__main__":
    unittest.main()
