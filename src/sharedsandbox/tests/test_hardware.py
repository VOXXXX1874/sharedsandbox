import unittest
from unittest.mock import patch

from sharedsandbox.hardware import HardwareSampler


class HardwareTests(unittest.TestCase):
    def test_scoped_cpu_ram_and_process_deltas(self):
        sampler = HardwareSampler.__new__(HardwareSampler)
        sampler.cpu_ids = (0,)
        sampler.previous = None
        sampler.clock_ticks = 100
        sampler.topology = {"0": {"physical_package_id": "0", "core_id": "4", "thread_siblings_list": "0,8"}}
        self.cpu = "cpu0 100 0 0 100 0 0 0 0\ncpu1 999 0 0 0 0 0 0 0\n"
        self.ticks = 10

        def read(path):
            if str(path) == "/proc/stat":
                return self.cpu
            if str(path) == "/proc/meminfo":
                return "MemTotal: 102400 kB\nMemAvailable: 51200 kB\nSwapTotal: 1024 kB\nSwapFree: 512 kB\n"
            fields = ["0"] * 20
            fields[11] = str(self.ticks)
            fields[19] = "12345"
            return "123 (name with ) spaces) " + " ".join(fields)

        with patch("sharedsandbox.hardware.Path.read_text", read), patch("sharedsandbox.hardware.time.monotonic", side_effect=[1, 2]), \
                patch("sharedsandbox.hardware.process_resources", return_value=[{"rss_kib": 2048, "threads": 3}]), \
                patch("sharedsandbox.hardware.os.getloadavg", return_value=(1, 2, 3)):
            first = sampler.sample([{"pid": 123}])
            self.assertIsNone(first["pool_process_cpu_cores"])
            self.cpu = "cpu0 150 0 0 140 10 0 0 0\n"
            self.ticks = 40
            second = sampler.sample([{"pid": 123}])
        self.assertEqual(second["assigned_cpu_busy_percent"], 50)
        self.assertEqual(second["assigned_cpu_iowait_percent"], 10)
        self.assertAlmostEqual(second["pool_process_cpu_cores"], .3)
        self.assertEqual(second["pool_process_rss_mib"], 2)
        self.assertEqual(second["host_available_mib"], 50)
        self.assertEqual(second["host_swap_used_mib"], .5)
        self.assertEqual(second["physical_cores"], 1)
        self.assertEqual(second["pool_process_threads"], 3)


if __name__ == "__main__":
    unittest.main()
