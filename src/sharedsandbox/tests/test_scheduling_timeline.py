import unittest

from ..experiments.scheduling_timeline import summarize_schedule


class SchedulingTimelineTests(unittest.TestCase):
    def execution(self, submitted, admitted, finished):
        return {"submitted": submitted, "admitted": admitted, "finished": finished}

    def test_waiting_and_overlapping_leases(self):
        records = {"one": self.execution(1, 2, 5), "two": self.execution(1, 3, 7)}
        result = summarize_schedule(records, 0, 8)
        self.assertEqual(result["lease_concurrency_seconds"], {"0": 3, "1": 3, "2": 2})
        self.assertEqual(result["mean_active_leases"], 7 / 8)
        self.assertEqual(result["total_queue_seconds"], 3)
        self.assertEqual(result["pending_seconds"], 2)
        self.assertEqual(result["idle_with_pending_seconds"], 1)

    def test_simultaneous_finish_and_admission_have_no_idle_gap(self):
        records = {"one": self.execution(0, 0, 2), "two": self.execution(0, 2, 4)}
        result = summarize_schedule(records, 0, 4)
        self.assertEqual(result["lease_concurrency_seconds"], {"1": 4})
        self.assertEqual(result["idle_with_pending_seconds"], 0)

    def test_cancelled_queued_candidate_does_not_acquire_a_lease(self):
        result = summarize_schedule({"cancelled": self.execution(1, None, 3)}, 0, 4)
        self.assertEqual(result["lease_concurrency_seconds"], {"0": 4})
        self.assertEqual(result["total_queue_seconds"], 2)
        self.assertEqual(result["idle_with_pending_seconds"], 2)

    def test_empty_replay_interval_is_idle(self):
        result = summarize_schedule({}, 0, 4)
        self.assertEqual(result["lease_concurrency_seconds"], {"0": 4})
        self.assertEqual(result["mean_pending_executions"], 0)

    def test_invalid_time_order_is_rejected(self):
        for record in (self.execution(-1, 1, 3), self.execution(1, 0, 3),
                       self.execution(1, 4, 3), self.execution(1, 2, 5)):
            with self.subTest(record=record), self.assertRaises(ValueError):
                summarize_schedule({"one": record}, 0, 4)
        with self.assertRaises(ValueError):
            summarize_schedule({}, 0, 0)
