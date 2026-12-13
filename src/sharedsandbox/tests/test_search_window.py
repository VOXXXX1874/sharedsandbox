import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from sharedsandbox.experiments import search_window
from sharedsandbox.experiments.dojo_search import resource_instructions


class SearchWindowTests(unittest.TestCase):
    def test_health_query_recovers_transient_timeout(self):
        client = MagicMock()
        client.health.side_effect = [TimeoutError('transient'), {'ready': True}]
        with patch.object(search_window.time, 'sleep'):
            self.assertEqual(search_window.query_health(client), {'ready': True})

    def test_health_query_does_not_retry_certificate_failure(self):
        client = MagicMock()
        client.health.side_effect = search_window.URLError(search_window.ssl.SSLCertVerificationError())
        with self.assertRaises(search_window.URLError):
            search_window.query_health(client)
        self.assertEqual(client.health.call_count, 1)

    def test_complementary_instructions_assign_real_resource_types(self):
        self.assertEqual(resource_instructions("anything", "natural"), "")
        self.assertIn("CNN from scratch on CUDA", resource_instructions("aerial-cactus-identification", "complementary"))
        self.assertIn("CPU-only sparse text classifier", resource_instructions("jigsaw-toxic-comment-classification-challenge", "complementary"))
        with self.assertRaises(ValueError):
            resource_instructions("other", "complementary")

    def test_concurrent_searches_archive_only_their_executions(self):
        self.exercise_window()

    def test_health_failure_cancels_candidates_before_preserving_invalid_window(self):
        self.exercise_window(health_failure=True)

    def exercise_window(self, health_failure=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "runtime"
            control = directory / "pool/control"
            control.mkdir(parents=True)
            tls = directory / "tls"
            tls.mkdir()
            (tls / "token").write_text("test-token")
            (directory / "config.json").write_text(json.dumps({"root": str(directory / "pool"), "mode": "colocated"}))
            (control / "controller.json").write_text(json.dumps({"mode": "colocated"}))
            database_path = control / "ledger.sqlite3"
            with sqlite3.connect(database_path) as database:
                database.execute("CREATE TABLE executions (id TEXT,run_id TEXT)")
                database.execute("INSERT INTO executions VALUES ('foreign', 'foreign')")
            client = MagicMock()
            client.health.return_value = {"ready": True, "counts": {}}
            if health_failure:
                client.health.side_effect = [{"ready": True, "counts": {}}, TimeoutError("lost health response")]
            records = {}

            def launch(command, **kwargs):
                output = Path(command[command.index("--output") + 1])
                output.mkdir()
                (output / "summary.json").write_text(json.dumps({"has_solution": True}))
                timestamp = time.time()
                execution_id = output.name
                records[execution_id] = {"run_id": output.name, "state": "running" if health_failure else "succeeded", "submitted": timestamp,
                                         "admitted": timestamp, "finished": timestamp,
                                         "result": {"artifacts": {}, "state": "succeeded"}}
                with sqlite3.connect(database_path) as database:
                    database.execute("INSERT INTO executions VALUES (?, ?)", (execution_id, output.name))
                process = MagicMock()
                process.pid = 12345
                process.poll.return_value = 0
                if health_failure:
                    process.poll.side_effect = [None, 0, 0]
                process.returncode = 0
                return process

            client.get.side_effect = records.__getitem__
            client.cancel.side_effect = lambda execution_id: records[execution_id].update({"state": "succeeded"})
            output = root / "results"
            arguments = ["search_window", "--directory", str(directory), "--output", str(output),
                         "--tasks", "aerial-cactus-identification", "spooky-author-identification"]
            with patch.object(search_window.sys, "argv", arguments), patch.object(search_window, "PoolClient", return_value=client), \
                    patch.object(search_window.subprocess, "Popen", side_effect=launch) as popen, \
                    patch.object(search_window.time, "sleep"), patch.object(search_window.os, "killpg"):
                if health_failure:
                    with patch.object(search_window, 'query_health', side_effect=TimeoutError('lost health response')):
                        with self.assertRaisesRegex(TimeoutError, "lost health response"):
                            search_window.main()
                    self.assertEqual(client.cancel.call_count, 2)
                    self.assertTrue((output / "invalid.json").exists())
                else:
                    search_window.main()
            self.assertEqual(popen.call_count, 2)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["searches_completed"], 2)
            self.assertEqual(summary["searches_with_solution"], 2)
            self.assertEqual(summary["executions"], 2)
            self.assertNotIn("foreign", json.loads((output / "executions.json").read_text()))
            self.assertTrue((output / "measurements.json").exists())
            searches = json.loads((output / "searches.json").read_text())
            self.assertEqual([record["seed"] for record in searches], [42, 43])

    def test_more_than_three_hours_is_rejected(self):
        arguments = ["search_window", "--directory", "unused", "--output", "unused", "--tasks", "task",
                     "--wall-seconds", "10801"]
        with patch.object(search_window.sys, "argv", arguments), self.assertRaises(SystemExit) as error:
            search_window.main()
        self.assertEqual(error.exception.code, 2)
