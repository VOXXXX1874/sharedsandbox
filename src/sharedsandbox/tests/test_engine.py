from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from ..config import PoolConfig
from ..engine import Engine
from ..ledger import Ledger
from ..processes import identity, is_alive


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        public = self.root / "public"
        public.mkdir()
        self.config = PoolConfig(root=self.root / "pool", gpu_uuids=("GPU-fake",),
                                 cpu_ids=tuple(sorted(os.sched_getaffinity(0))[:2]),
                                 input_roots={"data": public}, cpus_per_execution=1,
                                 mode="colocated", worker_backend="fake", poll_seconds=0.025)
        self.ledger = Ledger(self.config)
        self.engine = Engine(self.ledger)
        self.addCleanup(self.close_engine)
        self.engine.start()
        self.ledger.register_run({"run_id": "run", "input_ref": "data"})

    def close_engine(self):
        for lease in self.ledger.snapshot()["leases"]:
            self.ledger.cancel(lease["execution_id"])
        deadline = time.monotonic() + 10
        while self.ledger.snapshot()["leases"] and time.monotonic() < deadline:
            time.sleep(0.05)
        self.engine.close()

    def submit(self, code, attempt="one", run_id="run", **fields):
        return self.ledger.submit({"run_id": run_id, "candidate_id": "candidate", "attempt_id": attempt,
                                   "code": code, "timeout_seconds": 10, **fields})["id"]

    def wait(self, execution_id, states=None, timeout=15):
        states = states or {"succeeded", "failed", "timed_out", "cancelled", "cleanup_failed"}
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            execution = self.ledger.get(execution_id)
            if execution["state"] in states:
                return execution
            time.sleep(0.025)
        self.fail(f"execution {execution_id} did not reach {states}: {self.ledger.get(execution_id)}")

    def test_real_worker_artifact_and_workspace_persistence(self):
        first = self.submit("from pathlib import Path\nPath('persist').write_text('saved')\nPath('submission.csv').write_text('first')")
        record = self.wait(first)
        self.assertEqual(record["state"], "succeeded", record)
        archive = Path(record["result"]["artifacts"]["submission.csv"])
        self.assertEqual(archive.read_text(), "first")
        second = self.submit("from pathlib import Path\nassert Path('persist').read_text() == 'saved'\nassert not Path('submission.csv').exists()\nPath('submission.csv').write_text('second')", attempt="two")
        self.assertEqual(self.wait(second)["state"], "succeeded")
        self.assertEqual(archive.read_text(), "first")
        self.assertFalse((archive.parent / "persist").exists())

    def test_failure_cannot_reuse_old_submission(self):
        first = self.submit("from pathlib import Path\nPath('submission.csv').write_text('old')")
        self.assertEqual(self.wait(first)["state"], "succeeded")
        second = self.submit("raise RuntimeError('expected failure')", attempt="two")
        record = self.wait(second)
        self.assertEqual(record["state"], "failed")
        self.assertEqual(record["result"]["artifacts"], {})
        self.assertFalse(Path(self.ledger.run("run")["workspace"], "submission.csv").exists())

    def test_missing_artifact_is_failure(self):
        record = self.wait(self.submit("print('no submission')"))
        self.assertEqual(record["state"], "failed")
        self.assertIn("missing fresh artifact", record["result"]["error"])

    def test_worker_launch_failure_releases_the_unused_lease(self):
        with patch("sharedsandbox.engine.subprocess.Popen", side_effect=OSError("worker launch denied")):
            failed = self.wait(self.submit("pass"))
        self.assertEqual(failed["state"], "failed")
        self.assertIn("worker launch denied", failed["result"]["error"])
        self.assertTrue(failed["result"]["cleanup_verified"])
        self.assertEqual(self.ledger.snapshot()["leases"], [])
        next_execution = self.submit("from pathlib import Path\nPath('submission.csv').write_text('next')", attempt="two")
        self.assertEqual(self.wait(next_execution)["state"], "succeeded")

    def test_timeout_cleans_setsid_descendant_and_preserves_neighbor(self):
        self.ledger.register_run({"run_id": "neighbor", "input_ref": "data"})
        neighbor = self.submit("import time\nfrom pathlib import Path\ntime.sleep(2)\nPath('submission.csv').write_text('neighbor')", run_id="neighbor")
        code = "import subprocess, sys, time\nfrom pathlib import Path\nchild=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'], start_new_session=True)\nPath('child_pid').write_text(str(child.pid))\ntime.sleep(30)"
        execution_id = self.submit(code, timeout_seconds=0.8)
        record = self.wait(execution_id)
        self.assertEqual(record["state"], "timed_out", record)
        self.assertTrue(record["result"]["cleanup_verified"])
        child_pid = int(Path(self.ledger.run("run")["workspace"], "child_pid").read_text())
        self.assertIsNone(identity(child_pid))
        self.assertEqual(self.wait(neighbor)["state"], "succeeded")

    def test_cancel_running(self):
        execution_id = self.submit("import time\ntime.sleep(30)")
        self.wait(execution_id, {"running"})
        self.ledger.cancel(execution_id)
        record = self.wait(execution_id)
        self.assertEqual(record["state"], "cancelled")
        self.assertTrue(record["result"]["cleanup_verified"])

    def test_cuda_oom_reduces_capacity_after_verified_cleanup(self):
        execution_id = self.submit("raise RuntimeError('CUDA out of memory')")
        record = self.wait(execution_id)
        self.assertEqual(record["state"], "failed")
        self.assertTrue(record["result"]["oom_fallback"])
        self.assertEqual(self.ledger.snapshot()["devices"][0]["capacity"], 1)

    def test_other_failure_does_not_reduce_capacity(self):
        execution_id = self.submit("raise MemoryError('host allocation failed')")
        record = self.wait(execution_id)
        self.assertEqual(record["state"], "failed")
        self.assertNotIn("oom_fallback", record["result"])
        self.assertEqual(self.ledger.snapshot()["devices"][0]["capacity"], 2)

    def test_restart_rejoins_worker_without_duplicate_dispatch(self):
        execution_id = self.submit("import time\nfrom pathlib import Path\ntime.sleep(1)\nPath('submission.csv').write_text('once')")
        self.wait(execution_id, {"running"})
        before = json.loads(self.ledger.get(execution_id)["lease"]["identity"])
        self.engine.close()
        self.assertTrue(is_alive(before))
        self.engine = Engine(Ledger(self.config))
        self.engine.start()
        record = self.wait(execution_id)
        self.assertEqual(record["state"], "succeeded", record)
        with self.ledger.transaction() as database:
            count = database.execute("SELECT count(*) FROM events WHERE kind='admitted' AND execution_id=?", (execution_id,)).fetchone()[0]
        self.assertEqual(count, 1)

    def test_only_one_controller(self):
        with self.assertRaises(RuntimeError):
            Engine(self.ledger)

    def test_symlinked_artifact_cannot_copy_external_file(self):
        external = self.root / "secret"
        external.write_text("host-private")
        code = f"from pathlib import Path\nPath('submission.csv').symlink_to({str(external)!r})"
        record = self.wait(self.submit(code))
        self.assertEqual(record["state"], "failed")
        self.assertEqual(record["result"]["artifacts"], {})
        self.assertTrue(record["result"]["cleanup_verified"])

    def test_symlinked_artifact_parent_cannot_escape_workspace(self):
        external = self.root / "external"
        external.mkdir()
        code = f"from pathlib import Path\nPath('escape').symlink_to({str(external)!r})\nPath('escape/out.csv').write_text('private')"
        record = self.wait(self.submit(code, artifacts=["escape/out.csv"]))
        self.assertEqual(record["state"], "failed")
        self.assertEqual(record["result"]["artifacts"], {})
        self.assertIn("escapes workspace", record["result"]["error"])


if __name__ == "__main__":
    unittest.main()
