from unittest.mock import patch
import unittest

from ..telemetry import gpu_observation


class TelemetryTests(unittest.TestCase):
    @patch("sharedsandbox.telemetry.subprocess.check_output")
    def test_filters_nonpool_devices_and_compute_processes(self, output):
        output.side_effect = ["GPU-one, 98304, 1024, 20, 10, 80\nGPU-other, 98304, 5000, 80, 70, 300\n",
                              "GPU-one, 123, 1000\nGPU-other, 456, 5000\n"]
        record = gpu_observation(("GPU-one",))
        self.assertEqual(set(record["devices"]), {"GPU-one"})
        self.assertEqual(record["devices"]["GPU-one"]["memory_used_mib"], 1024)
        self.assertEqual(record["compute_processes"], [{"gpu_uuid": "GPU-one", "pid": 123, "memory_used_mib": 1000}])

    @patch("sharedsandbox.telemetry.subprocess.check_output")
    def test_unavailable_fields_remain_explicit(self, output):
        output.side_effect = ["GPU-one, 98304, 0, [N/A], [N/A], [N/A]\n", "GPU-one, 123, [N/A]\n"]
        record = gpu_observation(("GPU-one",))
        self.assertIsNone(record["devices"]["GPU-one"]["gpu_utilization_percent"])
        self.assertIsNone(record["compute_processes"][0]["memory_used_mib"])


if __name__ == "__main__":
    unittest.main()
