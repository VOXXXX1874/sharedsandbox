from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import tempfile
import threading
from pathlib import Path
import time
import unittest

from ..config import PoolConfig
from ..contracts import Conflict, RequestError
from ..ledger import Ledger


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "public").mkdir()
        self.config = PoolConfig(root=self.root / "pool", gpu_uuids=("GPU-one", "GPU-two", "GPU-three", "GPU-four"),
                                 cpu_ids=tuple(range(16)), input_roots={"data": self.root / "public"}, worker_backend="fake")
        self.ledger = Ledger(self.config)

    def run_request(self, run_id="run", **fields):
        return {"run_id": run_id, "input_ref": "data", **fields}

    def execution(self, run_id="run", attempt="one", **fields):
        return {"run_id": run_id, "candidate_id": "candidate", "attempt_id": attempt, "code": "print('hello')", **fields}

    def register(self, run_id="run", **fields):
        return self.ledger.register_run(self.run_request(run_id, **fields))

    def test_idempotency_and_conflict(self):
        self.register()
        request = self.execution(idempotency_key="stable")
        execution = self.ledger.submit(request)
        self.assertEqual(execution["id"], self.ledger.submit(request)["id"])
        with self.assertRaises(Conflict):
            self.ledger.submit({**request, "code": "changed"})
        with self.assertRaises(Conflict):
            self.ledger.submit({**request, "attempt_id": "other"})

    def test_higher_fixed_capacity_preserves_unique_cpu_slots(self):
        configuration = replace(self.config, root=self.root / "high-capacity", gpu_uuids=("GPU-one",),
                                cpus_per_execution=1, max_capacity=10, colocated_capacity=10, mode="colocated")
        ledger = Ledger(configuration)
        for index in range(11):
            run_id = f"run-{index}"
            ledger.register_run(self.run_request(run_id))
            ledger.submit(self.execution(run_id))
        leases = [ledger.admit() for unused in range(10)]
        self.assertTrue(all(leases))
        self.assertIsNone(ledger.admit())
        self.assertEqual(len({tuple(lease["cpu_ids"]) for lease in leases}), 10)
        with self.assertRaises(ValueError):
            replace(configuration, colocated_capacity=11)

    def test_concurrent_submit_creates_once(self):
        self.register()
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(lambda _: self.ledger.submit(self.execution()), range(16)))
        self.assertEqual(len({result["id"] for result in results}), 1)

    def test_transactions_serialize_before_opening_database(self):
        entered = threading.Event()
        release = threading.Event()
        second_entered = threading.Event()

        def first():
            with self.ledger.transaction():
                entered.set()
                self.assertTrue(release.wait(timeout=5))

        def second():
            with self.ledger.transaction():
                second_entered.set()

        with ThreadPoolExecutor(max_workers=2) as executor:
            first_result = executor.submit(first)
            self.assertTrue(entered.wait(timeout=5))
            second_result = executor.submit(second)
            try:
                self.assertFalse(second_entered.wait(timeout=.1))
            finally:
                release.set()
            first_result.result(timeout=5)
            second_result.result(timeout=5)
        self.assertTrue(second_entered.is_set())
        with self.assertRaisesRegex(RuntimeError, "test rollback"):
            with self.ledger.transaction():
                raise RuntimeError("test rollback")
        self.ledger.snapshot()

    def test_run_serial_and_other_run_progress(self):
        self.register()
        self.register("other")
        first = self.ledger.submit(self.execution())
        second = self.ledger.submit(self.execution(attempt="two"))
        other = self.ledger.submit(self.execution("other"))
        self.assertEqual(self.ledger.admit()["execution_id"], first["id"])
        self.assertEqual(self.ledger.admit()["execution_id"], other["id"])
        self.assertIsNone(self.ledger.admit())
        self.ledger.finish(first["id"], {"state": "succeeded", "cleanup_verified": True})
        self.assertEqual(self.ledger.admit()["execution_id"], second["id"])

    def test_four_device_fifo(self):
        for index in range(5):
            self.register(f"run-{index}")
            self.ledger.submit(self.execution(f"run-{index}"))
        self.assertEqual([self.ledger.admit()["gpu_uuid"] for _ in range(4)], list(self.config.gpu_uuids))
        self.assertIsNone(self.ledger.admit())

    def test_concurrent_admission_never_duplicates(self):
        for index in range(8):
            self.register(f"run-{index}")
            self.ledger.submit(self.execution(f"run-{index}"))
        with ThreadPoolExecutor(max_workers=8) as executor:
            leases = [lease for lease in executor.map(lambda _: self.ledger.admit(), range(16)) if lease]
        self.assertEqual(len(leases), 4)
        self.assertEqual(len({lease["gpu_uuid"] for lease in leases}), 4)
        self.assertEqual(len({core for lease in leases for core in lease["cpu_ids"]}), 8)

    def test_colocated_balances_then_fills(self):
        self.config = replace(self.config, root=self.root / "colocated", mode="colocated")
        self.ledger = Ledger(self.config)
        for index in range(9):
            self.register(f"run-{index}")
            self.ledger.submit(self.execution(f"run-{index}"))
        self.assertEqual([self.ledger.admit()["gpu_uuid"] for _ in range(8)], list(self.config.gpu_uuids) * 2)
        self.assertIsNone(self.ledger.admit())

    def test_fixed_skips_busy_home(self):
        self.config = replace(self.config, root=self.root / "fixed", mode="fixed")
        self.ledger = Ledger(self.config)
        for index, gpu in enumerate(["GPU-one", "GPU-one", "GPU-two"]):
            self.register(f"run-{index}", home_gpu=gpu)
            self.ledger.submit(self.execution(f"run-{index}"))
        self.assertEqual(self.ledger.admit()["run_id"], "run-0")
        self.assertEqual(self.ledger.admit()["run_id"], "run-2")
        self.assertIsNone(self.ledger.admit())

    def test_cpu_capacity_bounds(self):
        self.config = replace(self.config, root=self.root / "cpu", cpu_ids=(4, 5))
        self.ledger = Ledger(self.config)
        for run_id in ("first", "second"):
            self.register(run_id)
            self.ledger.submit(self.execution(run_id))
        self.assertEqual(self.ledger.admit()["cpu_ids"], [4, 5])
        self.assertIsNone(self.ledger.admit())

    def test_restart_preserves_lease(self):
        self.register()
        execution = self.ledger.submit(self.execution())
        self.ledger.admit()
        restored = Ledger(self.config)
        self.assertEqual(restored.get(execution["id"])["state"], "starting")
        self.assertIsNone(restored.admit())
        self.assertEqual(len(restored.snapshot()["leases"]), 1)

    def test_unverified_cleanup_quarantines_without_release(self):
        self.register()
        execution = self.ledger.submit(self.execution())
        lease = self.ledger.admit()
        self.ledger.finish(execution["id"], {"state": "failed", "cleanup_verified": False})
        record = self.ledger.get(execution["id"])
        self.assertEqual(record["state"], "cleanup_failed")
        self.assertEqual(record["lease"]["gpu_uuid"], lease["gpu_uuid"])
        self.assertTrue(self.ledger.snapshot()["devices"][0]["quarantined"])

    def test_cancel_queued_and_running(self):
        self.register()
        execution = self.ledger.submit(self.execution())
        self.assertEqual(self.ledger.cancel(execution["id"])["state"], "cancelled")
        running = self.ledger.submit(self.execution(attempt="two"))
        self.ledger.admit()
        record = self.ledger.cancel(running["id"])
        self.assertEqual(record["state"], "starting")
        self.assertEqual(record["cancel_requested"], 1)
        self.assertIsNotNone(record["lease"])

    def test_queue_deadline_expires(self):
        self.register()
        execution = self.ledger.submit(self.execution(deadline=time.time() - 1))
        self.assertIsNone(self.ledger.admit())
        self.assertEqual(self.ledger.get(execution["id"])["state"], "expired")

    def test_workspace_restrictions(self):
        with self.assertRaises(RequestError):
            self.register(workspace="/tmp/arbitrary")
        with self.assertRaises(RequestError):
            self.register(input_ref="missing")
        with self.assertRaises(RequestError):
            self.register("../escape")

    def test_no_overlapping_registered_workspaces(self):
        allowed = self.root / "allowed"
        allowed.mkdir()
        self.ledger = Ledger(replace(self.config, workspace_roots=(allowed,)))
        self.register(workspace=str(allowed / "one"))
        with self.assertRaises(Conflict):
            self.register("other", workspace=str(allowed / "one" / "nested"))

    def test_invalid_execution_fields(self):
        self.register()
        for fields in ({"timeout_seconds": float("nan")}, {"seed": True}, {"artifacts": ["../private"]},
                       {"artifacts": ["/tmp/a"]}, {"gpu_uuid": "GPU-other"}, {"code": ""}):
            with self.subTest(fields=fields), self.assertRaises(RequestError):
                self.ledger.submit(self.execution(**fields))

    def test_agent_capacity_reduction_does_not_evict(self):
        self.config = replace(self.config, root=self.root / "agent", mode="agent")
        self.ledger = Ledger(self.config)
        self.ledger.set_capacity("GPU-one", 4)
        for index in range(5):
            self.register(f"run-{index}")
            self.ledger.submit(self.execution(f"run-{index}"))
        for _ in range(4):
            self.assertIsNotNone(self.ledger.admit(gpu_uuid="GPU-one"))
        self.ledger.set_capacity("GPU-one", 1)
        self.assertIsNone(self.ledger.admit(gpu_uuid="GPU-one"))
        self.assertEqual(len(self.ledger.snapshot()["leases"]), 4)

    def test_agent_cannot_reorder_same_run(self):
        self.config = replace(self.config, root=self.root / "agent", mode="agent")
        self.ledger = Ledger(self.config)
        self.ledger.set_capacity("GPU-one", 1)
        self.register()
        first = self.ledger.submit(self.execution())
        second = self.ledger.submit(self.execution(attempt="two"))
        self.assertIsNone(self.ledger.admit(execution_id=second["id"], gpu_uuid="GPU-one"))
        self.assertEqual(self.ledger.admit(execution_id=first["id"], gpu_uuid="GPU-one")["execution_id"], first["id"])


if __name__ == "__main__":
    unittest.main()
