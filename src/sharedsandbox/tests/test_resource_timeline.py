import unittest

from ..experiments.resource_timeline import summarize_timeline


class ResourceTimelineTests(unittest.TestCase):
    def sample(self, timestamp, utilization, cpu, power=200):
        return {"timestamp": timestamp, "devices": {"GPU-one": {
            "gpu_utilization_percent": utilization, "memory_used_mib": 100, "power_watts": power}},
            "host": {"assigned_cpu_busy_percent": cpu, "pool_process_cpu_cores": cpu / 10,
                     "pool_process_rss_mib": 200}}

    def test_irregular_intervals_use_elapsed_time(self):
        result = summarize_timeline([self.sample(0, 0, 0), self.sample(1, 100, 10), self.sample(10, 100, 80)])
        device = result["devices"]["GPU-one"]
        self.assertEqual(result["observed_seconds"], 10)
        self.assertEqual(result["maximum_sample_gap_seconds"], 9)
        self.assertEqual(device["gpu_utilization_percent"]["mean"], 95)
        self.assertEqual(device["power_watts"]["integral"], 2000)
        self.assertEqual(result["host"]["assigned_cpu_busy_percent"]["mean"], 73)
        self.assertEqual(result["host"]["pool_process_rss_mib"]["mean"], 200)

    def test_missing_metric_does_not_bridge_unknown_intervals(self):
        samples = [self.sample(0, 20, 10), self.sample(2, None, 20), self.sample(4, 40, 30), self.sample(8, 60, 40)]
        result = summarize_timeline(samples)
        utilization = result["devices"]["GPU-one"]["gpu_utilization_percent"]
        self.assertEqual(utilization["mean"], 50)
        self.assertEqual(utilization["observed_seconds"], 4)
        self.assertEqual(result["observed_seconds"], 8)

    def test_missing_timestamps_and_single_sample_have_no_duration(self):
        self.assertEqual(summarize_timeline([{"devices": {}}])["timestamped_samples"], 0)
        result = summarize_timeline([self.sample(3, 20, 10)])
        self.assertIsNone(result["devices"]["GPU-one"]["power_watts"]["mean"])
        self.assertEqual(result["observed_seconds"], 0)

    def test_duplicate_timestamp_does_not_add_weight(self):
        result = summarize_timeline([self.sample(0, 0, 10), self.sample(0, 100, 20), self.sample(2, 100, 30)])
        self.assertEqual(result["observed_seconds"], 2)
        self.assertEqual(result["devices"]["GPU-one"]["gpu_utilization_percent"]["mean"], 100)


if __name__ == "__main__":
    unittest.main()
