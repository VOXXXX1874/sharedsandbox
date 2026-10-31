import json
from pathlib import Path
import tempfile
import unittest

from ..experiments.summarize_window import summarize


class MeasurementsTests(unittest.TestCase):
    def test_observed_concurrency_and_model_overhead(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "summary.json").write_text(json.dumps({"started": 1, "finished": 11, "makespan_seconds": 10, "executions": 3,
                "succeeded": 3, "total_queue_seconds": 6}))
            executions = {f"job-{index}": {"admitted": start, "finished": end, "submitted": 1, "run_id": f"run-{index}",
                "state": "succeeded", "result": {"artifacts": {}, "exec_time": end-start}}
                for index, (start, end) in enumerate(((2, 5), (3, 5), (5, 7)))}
            (directory / "executions.json").write_text(json.dumps(executions))
            decision = {"error": None, "response": {"latency_seconds": 2,
                "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
                "outcomes": [{"accepted": False, "rejection": "CPU full"}]}
            (directory / "agent_decisions.jsonl").write_text(json.dumps(decision) + "\n")
            samples = [{"devices": {"GPU-one": {"memory_used_mib": memory, "gpu_utilization_percent": usage}},
                        "host": {"cpu_ids": [0, 1], "physical_cores": 1, "assigned_cpu_busy_percent": usage,
                                 "pool_process_rss_mib": memory, "host_available_mib": 1000 - memory}}
                       for memory, usage in ((100, 10), (200, 30))]
            (directory / "resource_samples.jsonl").write_text("".join(json.dumps(sample) + "\n" for sample in samples))
            result = summarize(directory)
            self.assertEqual(result["maximum_concurrent_leases"], 2)
            self.assertEqual(result["model_latency_seconds_total"], 2)
            self.assertEqual(result["prompt_tokens"], 100)
            self.assertEqual(result["completion_tokens"], 20)
            self.assertEqual(result["decisions_without_accepted_admissions"], 1)
            self.assertEqual(result["scheduling_timeline"]["lease_concurrency_seconds"], {"0": 5, "1": 3, "2": 2})
            self.assertEqual(result["rejected_actions"][0]["rejection"], "CPU full")
            self.assertEqual(result["devices"]["GPU-one"]["peak_memory_mib"], 200)
            self.assertEqual(result["devices"]["GPU-one"]["mean_gpu_utilization_percent"], 20)
            self.assertEqual(result["hardware"]["assigned_cpu_busy_percent"]["mean"], 20)
            self.assertEqual(result["hardware"]["pool_process_rss_mib"]["maximum"], 200)
            self.assertEqual(result["hardware"]["host_available_mib"]["minimum"], 800)


if __name__ == "__main__":
    unittest.main()
