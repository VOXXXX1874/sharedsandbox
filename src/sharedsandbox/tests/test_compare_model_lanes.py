import unittest

from sharedsandbox.experiments.compare_model_lanes import WORKLOADS, candidate_wait_breakdown, compare


def window(workload, mode):
    return {
        "directory": f"artifacts/matrix-{workload}-{mode}", "policy": "agent",
        "tasks": [workload], "controls": {"seed": 142}, "resource_profile": "natural",
        "searches": [{"task": workload, "seed": 142, "valid_nodes": 2}],
        "environment": {"model_id": "model-id", "model_name": "model", "model_revision": "revision",
                        "source_hashes": {}, "pool_config": {"mode": "agent", "max_capacity": 8,
                        "cpus_per_execution": 1, "image": "execution.sif", "cpu_ids": [2], "gpu_uuids": ["gpu"]}},
        "archived_policy": {"source_hashes": {}, "agent_config": {"model_url": mode, "interval_seconds": 3}},
        "model_lanes": {"scheduler": {}, "generator": {}} if mode == "split" else {"shared": {}},
        "scheduler": {"model_decisions": 3, "model_failures": 1, "model_latency_seconds_total": 20},
        "candidate_states": {"succeeded": 2, "expired": 1}, "candidate_attempts": 3,
        "candidate_wait_breakdown": {},
        "candidate_queue_seconds": 90, "makespan_seconds": 1800, "candidate_scheduling": {"lease_concurrency_seconds": {"1": 50}},
        "searches_completed": 1, "solution_discovery_seconds": [60], "time_to_ten_seconds": None, "time_to_all_seconds": 60,
    }


class CompareModelLanesTests(unittest.TestCase):
    def setUp(self):
        self.windows = [window(workload, mode) for workload in WORKLOADS for mode in ("split", "shared")]

    def test_summarizes_without_attributing_shared_endpoint_to_scheduler(self):
        result = compare(self.windows, "matrix")
        split = result["pairs"]["mixed"]["split"]
        self.assertEqual(split["scheduler_success_mean_seconds"], 10)
        self.assertEqual(split["candidate_successes_per_hour"], 4)
        self.assertEqual(split["candidate_queue_seconds_per_submission"], 30)
        self.assertEqual(split["max_active_leases"], 1)
        self.assertEqual(split["valid_nodes"], 2)
        self.assertEqual(set(result["pairs"]["mixed"]["shared"]["endpoint_metrics"]), {"shared"})
        self.assertFalse(result["matched_candidate_work"])

    def test_requires_complete_matrix_and_identical_agent_controls(self):
        with self.assertRaisesRegex(ValueError, "one archived split and shared"):
            compare(self.windows[:-1], "matrix")
        self.windows[0]["archived_policy"]["agent_config"]["interval_seconds"] = 10
        with self.assertRaisesRegex(ValueError, "non-matching search controls: mixed"):
            compare(self.windows, "matrix")

    def test_wait_breakdown_distinguishes_admission_from_expiry(self):
        def execution(purpose, admitted, finished):
            return {"request": {"metadata": {"purpose": purpose}}, "submitted": 10,
                    "admitted": admitted, "finished": finished}

        result = candidate_wait_breakdown({"admitted": execution("candidate", 14, 50),
                                           "expired": execution("candidate", None, 45),
                                           "preview": execution("data_preview", 15, 16)})
        self.assertEqual(result["admitted"], {"count": 1, "total_seconds": 4, "mean_seconds": 4})
        self.assertEqual(result["never_admitted"], {"count": 1, "total_seconds": 35, "mean_seconds": 35})
        self.assertIsNone(candidate_wait_breakdown({})["admitted"]["mean_seconds"])
