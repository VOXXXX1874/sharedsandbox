import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from ..data_preview import PREVIEW_CODE


@unittest.skipUnless(importlib.util.find_spec("dataclasses_json"), "requires the aira-dojo environment")
class DojoAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sharedsandbox.dojo_adapter import PoolInterpreter
        from sharedsandbox.dojo_solver import PoolGreedy
        cls.interpreter_class = PoolInterpreter
        cls.solver_class = PoolGreedy

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.client = MagicMock()
        self.client.register_run.return_value = {"workspace": str(self.workspace)}
        self.client.submit.return_value = {"id": "execution-one"}
        self.client.wait.return_value = {"state": "succeeded", "term_out": ["finished"], "artifacts": {}}
        self.interpreter = self.interpreter_class(self.client, "run-one", "public", deadline=123456)

    def test_candidate_and_preview_request_different_artifacts(self):
        output = self.interpreter.run("print('candidate')")
        self.assertEqual(output.exit_code, 0)
        request = self.client.submit.call_args.kwargs
        self.assertEqual(request["artifacts"], ["submission.csv"])
        self.assertEqual(request["metadata"]["purpose"], "candidate")
        self.assertEqual(request["deadline"], 123456)
        self.interpreter.run_preview(PREVIEW_CODE)
        request = self.client.submit.call_args.kwargs
        self.assertEqual(request["artifacts"], ["data_preview.txt"])
        self.assertEqual(request["metadata"]["purpose"], "data_preview")

    def test_queue_and_client_wait_use_search_budget_not_candidate_limit(self):
        self.interpreter.deadline = 2500
        self.interpreter.timeout = 240
        with patch("sharedsandbox.dojo_adapter.time.time", return_value=1000):
            self.interpreter.run("pass")
        self.assertEqual(self.client.submit.call_args.kwargs["queue_timeout_seconds"], 1500)
        self.assertEqual(self.client.wait.call_args.kwargs["timeout"], 1560)

    def test_wait_failure_cancels_the_existing_execution(self):
        self.client.wait.side_effect = TimeoutError("lost response")
        with self.assertRaisesRegex(TimeoutError, "lost response"):
            self.interpreter.run("pass")
        self.client.cancel.assert_called_once_with("execution-one")
        self.assertIsNone(self.interpreter.active_execution)
        self.assertIsNone(self.interpreter.last_result)

    def test_oom_fallback_retries_identical_candidate_once(self):
        self.client.wait.side_effect = [{"state": "failed", "oom_fallback": True},
                                        {"state": "failed", "oom_fallback": True, "artifacts": {}}]
        output = self.interpreter.run("print('same code')")
        self.assertEqual(output.exit_code, 1)
        self.assertEqual(self.client.submit.call_count, 2)
        first, second = [call.kwargs for call in self.client.submit.call_args_list]
        self.assertEqual(first["code"], second["code"])
        self.assertEqual(first["candidate_id"], second["candidate_id"])
        self.assertEqual(second["attempt_id"], "oom-retry")
        self.assertEqual(second["metadata"]["retry_of"], "execution-one")

    def test_agent_oom_requeues_one_marked_attempt(self):
        self.client.wait.side_effect = [{"state": "failed", "gpu_oom": True, "oom_retry": True},
                                        {"state": "failed", "gpu_oom": True, "oom_retry": False, "artifacts": {}}]
        self.assertEqual(self.interpreter.run("print('same code')").exit_code, 1)
        first, retry = [call.kwargs for call in self.client.submit.call_args_list]
        self.assertEqual(first["code"], retry["code"])
        self.assertEqual(first["candidate_id"], retry["candidate_id"])
        self.assertEqual(first["deadline"], retry["deadline"])
        self.assertNotIn("oom_retry", first["metadata"])
        self.assertEqual(retry["metadata"], {"purpose": "candidate", "retry_of": "execution-one", "oom_retry": True})

    def test_failed_candidate_returns_explicit_feedback(self):
        self.client.wait.return_value = {"state": "timed_out", "term_out": [], "artifacts": {}}
        output = self.interpreter.run("pass")
        self.assertEqual(output.exit_code, 1)
        self.assertTrue(output.timed_out)
        self.assertIn("state=timed_out", "\n".join(output.term_out))
        self.assertIsNone(self.interpreter.fetch_file(self.workspace / "submission.csv"))

    def test_submission_failure_cannot_fetch_a_previous_candidate(self):
        self.interpreter.run("pass")
        self.assertIsNotNone(self.interpreter.last_result)
        self.client.submit.side_effect = TimeoutError("submission unavailable")
        with self.assertRaises(TimeoutError):
            self.interpreter.run("pass")
        self.assertIsNone(self.interpreter.last_result)

    def test_fetch_uses_archive_without_mutating_it(self):
        archived = self.root / "archive.csv"
        archived.write_text("original")
        self.client.wait.return_value["artifacts"] = {"submission.csv": str(archived)}
        self.interpreter.run("pass")
        destination = self.workspace / "submission.csv"
        destination.write_text("new mutable output")
        self.assertEqual(self.interpreter.fetch_file(destination), str(destination))
        self.assertEqual(destination.read_text(), "original")
        destination.write_text("changed")
        self.assertEqual(archived.read_text(), "original")
        with self.assertRaises(ValueError):
            self.interpreter.fetch_file(self.root / "outside.csv")

    def test_same_interpreter_rejects_overlapping_calls(self):
        self.interpreter.lock.acquire()
        self.addCleanup(self.interpreter.lock.release)
        with self.assertRaisesRegex(RuntimeError, "two candidates"):
            self.interpreter.run("pass")
        self.client.submit.assert_not_called()

    def test_persist_file_is_a_separate_workspace_operation(self):
        self.interpreter.run("print(42)", persist_file=True, file_name="candidate.py")
        self.assertIn("Path('candidate.py').write_text", self.client.submit.call_args.kwargs["code"])
        for filename in ("../outside.py", "/tmp/outside.py"):
            with self.assertRaises(ValueError):
                self.interpreter.run("pass", persist_file=True, file_name=filename)

    def test_solver_preview_uses_the_pool(self):
        solver = self.solver_class.__new__(self.solver_class)
        solver.cfg = SimpleNamespace(data_preview=True)
        self.client.wait.return_value["term_out"] = ["column_a,column_b"]
        solver.update_data_preview({"solver_interpreter": self.interpreter})
        self.assertEqual(solver.data_preview, "column_a,column_b")
        self.assertEqual(self.client.submit.call_args.kwargs["artifacts"], ["data_preview.txt"])
        solver.cfg.data_preview = False
        self.client.submit.reset_mock()
        solver.update_data_preview({"solver_interpreter": self.interpreter})
        self.client.submit.assert_not_called()

    def test_solver_waits_for_async_analysis_before_parsing_metric(self):
        solver = self.solver_class.__new__(self.solver_class)
        solver.task_desc = "classification"
        solver.logger = MagicMock()
        node = SimpleNamespace(operators_used=[], operators_metrics=[])

        async def analyze(task, candidate):
            self.assertEqual(task, "classification")
            self.assertIs(candidate, node)
            return '{"metric": 0.8, "is_bug": false, "summary": "completed"}', {"usage": 12}

        solver.analyze_fn = analyze
        analysis = solver._analyze(node)
        self.assertIn('"metric": 0.8', analysis)
        self.assertEqual(node.operators_used, ["analysis"])
        self.assertEqual(node.operators_metrics, [{"usage": 12}])


class DataPreviewTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
    def test_public_csv_preview_is_bounded_and_archivable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            (root / "data/train.csv").write_text("id,text\n1," + "long" * 200 + "\n")
            subprocess.run([sys.executable, "-c", PREVIEW_CODE], cwd=root, check=True, capture_output=True, timeout=30)
            preview = (root / "data_preview.txt").read_text()
            self.assertIn('"columns": ["id", "text"]', preview)
            self.assertLessEqual(len(preview), 16000)
            self.assertNotIn("long" * 100, preview)
            self.assertFalse((root / "submission.csv").exists())

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
    def test_training_schema_precedes_other_csv_samples(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            (root / "data/train.csv").write_text("id,target\n1,yes\n")
            (root / "data/sample_submission.csv").write_text("id,prediction\n2,.5\n")
            subprocess.run([sys.executable, "-c", PREVIEW_CODE], cwd=root, check=True, capture_output=True, timeout=30)
            preview = (root / "data_preview.txt").read_text()
            self.assertLess(preview.index('"file": "train.csv"'), preview.index('"file": "sample_submission.csv"'))


if __name__ == "__main__":
    unittest.main()
