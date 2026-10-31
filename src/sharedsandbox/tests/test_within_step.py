import os
import unittest
from unittest.mock import patch

from sharedsandbox import within_step


class WithinStepTests(unittest.TestCase):
    def launch(self, gpu="1", cpus="2-3"):
        with patch("sys.argv", ["within_step", "--gpu", gpu, "--cpus", cpus, "echo", "ready"]):
            within_step.main()

    def test_launch_restricts_to_allocated_gpu_and_cpus(self):
        environment = {"ALLOCATION": "23131", "SLURM_JOB_ID": "23131", "SLURM_STEP_ID": "0",
                       "CUDA_VISIBLE_DEVICES": "0,1"}
        with patch.dict(os.environ, environment, clear=True), \
                patch("os.sched_getaffinity", return_value={0, 1, 2, 3}), \
                patch("os.sched_setaffinity") as affinity, patch("os.execvp") as execute:
            self.launch()
            affinity.assert_called_once_with(0, {2, 3})
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "1")
            execute.assert_called_once_with("echo", ["echo", "ready"])

    def test_rejects_resources_outside_current_step(self):
        environment = {"ALLOCATION": "23131", "SLURM_JOB_ID": "23131", "SLURM_STEP_ID": "0",
                       "CUDA_VISIBLE_DEVICES": "0,1"}
        with patch.dict(os.environ, environment, clear=True), \
                patch("os.sched_getaffinity", return_value={0, 1, 2, 3}), patch("os.execvp") as execute:
            for gpu, cpus in (("2", "2-3"), ("1", "4-5"), ("1", "3-2")):
                with self.subTest(gpu=gpu, cpus=cpus), self.assertRaises(SystemExit):
                    self.launch(gpu, cpus)
            os.environ["ALLOCATION"] = "other"
            with self.assertRaises(SystemExit):
                self.launch()
            execute.assert_not_called()
