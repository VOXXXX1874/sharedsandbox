from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sharedsandbox.experiments.model_lane_metrics import ENDPOINT_SEPARATOR, METRICS, summarize_snapshots


def snapshot(count, total):
    return "\n".join(f'vllm:{name}_{suffix}{{engine="0"}} {value}'
                     for name in METRICS for suffix, value in (("count", count), ("sum", total)))


class ModelLaneMetricsTests(unittest.TestCase):
    def test_split_is_differenced_per_lane(self):
        separator = f"\n{ENDPOINT_SEPARATOR}\n"
        with TemporaryDirectory() as directory:
            before, after = (Path(directory) / name for name in ("before", "after"))
            before.write_text(separator.join((snapshot(3, 6), snapshot(3, 3))))
            after.write_text(separator.join((snapshot(8, 26), snapshot(5, 4))))
            report = summarize_snapshots(before, after)
            metric = METRICS[0]
            self.assertEqual(report["generator"][metric], {"requests": 5, "total_seconds": 20, "mean_seconds": 4})
            self.assertEqual(report["scheduler"][metric], {"requests": 2, "total_seconds": 1, "mean_seconds": .5})

    def test_shared_counter_reset_is_rejected(self):
        with TemporaryDirectory() as directory:
            before, after = (Path(directory) / name for name in ("before", "after"))
            before.write_text(snapshot(3, 6))
            after.write_text(snapshot(1, 3))
            with self.assertRaisesRegex(ValueError, "reset"):
                summarize_snapshots(before, after)
