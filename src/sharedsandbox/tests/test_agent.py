from concurrent.futures import Future
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from ..admission_guard import AdmissionGuard, validate_action
from ..agent_config import AgentConfig
from ..config import PoolConfig
from ..contracts import RequestError
from ..engine import Engine
from ..ledger import Ledger
from ..model_policy import ModelPolicy
from ..observations import observe


class AgentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "public").mkdir()
        token = self.root / "token"
        token.write_text("test")
        self.agent = AgentConfig(model_url="http://127.0.0.1:18080/v1", token_file=token,
                                 memory_headroom_mib=1000, minimum_reservation_mib=1024)
        self.config = PoolConfig(root=self.root / "pool", gpu_uuids=("GPU-one",), cpu_ids=tuple(range(4)),
                                 cpus_per_execution=1, max_capacity=6, mode="agent", worker_backend="fake",
                                 input_roots={"data": self.root / "public"})
        self.ledger = Ledger(self.config)
        self.guard = AdmissionGuard(self.ledger, self.agent)
        self.executions = []
        for index in range(6):
            run_id = f"run-{index}"
            self.ledger.register_run({"run_id": run_id, "input_ref": "data"})
            self.executions.append(self.ledger.submit({"run_id": run_id, "candidate_id": "candidate",
                "attempt_id": "one", "code": "print('hello')"})["id"])
        self.telemetry = {"timestamp": time.time(), "devices": {"GPU-one": {
            "memory_total_mib": 10000, "memory_used_mib": 0}}, "compute_processes": []}
        self.memory = {"pool_process_rss_mib": 0, "host_available_mib": 50000, "by_execution": {}}
        self.mock_memory = patch("sharedsandbox.admission_guard.host_memory", return_value=self.memory)
        self.mock_memory.start()
        self.addCleanup(self.mock_memory.stop)

    def action(self, count=4, gpu_mib=1024, host_mib=2048):
        return {"capacities": [{"gpu_uuid": "GPU-one", "capacity": 6}],
                "admissions": [{"execution_id": execution, "gpu_uuid": "GPU-one",
                    "estimated_memory_mib": gpu_mib, "estimated_host_memory_mib": host_mib}
                    for execution in self.executions[:count]], "wait_seconds": 0, "reason": "small workloads"}

    def apply(self, action):
        return self.guard.apply(action, self.telemetry, lambda lease: None)

    def test_four_admissions_and_cpu_limit(self):
        outcomes = self.apply(self.action(6))
        self.assertEqual(sum(item["accepted"] for item in outcomes[1:]), 4)
        self.assertIn("CPU", outcomes[-1]["rejection"])
        with self.ledger.transaction() as database:
            self.assertEqual(database.execute("SELECT count(*) FROM reservations").fetchone()[0], 4)

    def test_startup_reservations_prevent_overcommit(self):
        outcomes = self.apply(self.action(4, gpu_mib=4000))
        self.assertEqual(sum(item["accepted"] for item in outcomes[1:]), 2)
        self.assertIn("GPU memory", outcomes[-1]["rejection"])

    def test_oom_retry_requires_idle_gpu_and_isolated_batch(self):
        request = self.ledger.get(self.executions[0])["request"]
        request["metadata"] = {"purpose": "candidate", "oom_retry": True}
        with self.ledger.transaction() as database:
            database.execute("UPDATE executions SET request=? WHERE id=?",
                             (json.dumps(request), self.executions[0]))
        action = self.action(2)
        outcomes = self.apply(action)
        self.assertTrue(outcomes[1]["accepted"])
        self.assertIn("isolated OOM retry", outcomes[2]["rejection"])

    def test_oom_retry_waits_for_existing_gpu_lease(self):
        self.apply(self.action(1))
        request = self.ledger.get(self.executions[1])["request"]
        request["metadata"] = {"purpose": "candidate", "oom_retry": True}
        with self.ledger.transaction() as database:
            database.execute("UPDATE executions SET request=? WHERE id=?",
                             (json.dumps(request), self.executions[1]))
        action = self.action(1)
        action["admissions"][0]["execution_id"] = self.executions[1]
        outcome = self.apply(action)[1]
        self.assertFalse(outcome["accepted"])
        self.assertIn("otherwise idle GPU", outcome["rejection"])

    def test_host_reservations(self):
        outcomes = self.apply(self.action(3, host_mib=15000))
        self.assertEqual(sum(item["accepted"] for item in outcomes[1:]), 2)
        self.assertIn("host RAM", outcomes[-1]["rejection"])

    def test_stale_telemetry(self):
        self.telemetry["timestamp"] -= 60
        self.assertFalse(self.apply(self.action(1))[1]["accepted"])
        self.assertEqual(self.ledger.snapshot()["leases"], [])

    def test_invalid_memory_observation(self):
        for value in (None, float("nan"), float("inf"), -1, True):
            self.telemetry["devices"]["GPU-one"]["memory_used_mib"] = value
            self.assertFalse(self.apply(self.action(1))[1]["accepted"])

    def test_deadline_blocks_new_admission(self):
        self.guard = AdmissionGuard(self.ledger, replace(self.agent, deadline=time.time() - 1))
        self.assertFalse(self.apply(self.action(1))[1]["accepted"])

    def test_completed_lease_releases_memory_reservation(self):
        self.apply(self.action(1, gpu_mib=8000))
        self.ledger.finish(self.executions[0], {"state": "succeeded", "cleanup_verified": True})
        action = self.action(1, gpu_mib=8000)
        action["admissions"][0]["execution_id"] = self.executions[1]
        self.assertTrue(self.apply(action)[1]["accepted"])
        with self.ledger.transaction() as database:
            self.assertEqual(database.execute("SELECT count(*) FROM reservations").fetchone()[0], 1)

    def test_capacity_reduction_keeps_active_work(self):
        self.apply(self.action())
        action = self.action(0)
        action["capacities"][0]["capacity"] = 0
        self.apply(action)
        self.assertEqual(len(self.ledger.snapshot()["leases"]), 4)
        self.assertIsNone(self.ledger.admit())

    def test_lowered_config_capacity_survives_restart(self):
        self.apply(self.action())
        restarted = Ledger(replace(self.config, max_capacity=2))
        snapshot = restarted.snapshot()
        self.assertEqual(snapshot["devices"][0]["capacity"], 2)
        self.assertEqual(len(snapshot["leases"]), 4)
        self.assertIsNone(restarted.admit())

    def test_run_order_remains_serial(self):
        second = self.ledger.submit({"run_id": "run-0", "candidate_id": "other", "attempt_id": "two", "code": "pass"})
        action = self.action(1)
        action["admissions"][0]["execution_id"] = second["id"]
        self.assertFalse(self.apply(action)[1]["accepted"])
        self.assertTrue(self.apply(self.action(1))[1]["accepted"])
        self.assertFalse(self.apply(action)[1]["accepted"])

    def test_invalid_action_has_no_partial_capacity_changes(self):
        action = self.action(1)
        action["admissions"][0]["estimated_memory_mib"] = True
        with self.assertRaises(RequestError):
            self.apply(action)
        self.assertEqual(self.ledger.snapshot()["devices"][0]["capacity"], 0)
        for wait in (float("nan"), float("inf"), -1, True):
            action = self.action(0)
            action["wait_seconds"] = wait
            with self.assertRaises(RequestError):
                validate_action(action, self.config)

    def test_failed_model_call_does_not_admit(self):
        engine = Engine(self.ledger, self.agent)
        self.addCleanup(engine.close)
        engine.policy.future = Future()
        engine.policy.observation = {"pending": []}
        engine.policy.future.set_exception(TimeoutError("model unavailable"))
        engine.tick()
        self.assertEqual(self.ledger.snapshot()["leases"], [])
        self.assertIn("model unavailable", (self.config.root / "control/agent.jsonl").read_text())

    def test_observation_and_background_request(self):
        engine = Engine(self.ledger, self.agent)
        self.addCleanup(engine.close)
        observation = observe(engine, self.agent)
        self.assertEqual(observation["pending_total"], 6)
        self.assertIn("code", observation["pending"][0])
        with patch("sharedsandbox.model_policy.query_model", return_value={"action": self.action(1)}):
            self.assertTrue(engine.policy.request(observation))
            self.assertFalse(engine.policy.request(observation))
            engine.policy.future.result(timeout=2)
            decision = engine.policy.collect()
        self.assertIsNone(decision["error"])
        self.assertEqual(decision["observation"], observation)

    def test_observation_exposes_reservations_and_rejections(self):
        self.apply(self.action(1, host_mib=12000))
        engine = Engine(self.ledger, self.agent)
        self.addCleanup(engine.close)
        engine.last_decision = {"error": None, "outcomes": [{"accepted": False, "rejection": "host budget"}]}
        observation = observe(engine, self.agent)
        self.assertEqual(observation["active"][0]["memory_reservation"]["host_mib"], 12000)
        self.assertEqual(observation["last_decision"], engine.last_decision)


if __name__ == "__main__":
    unittest.main()
