import json
from pathlib import Path
import tempfile
import unittest

from sharedsandbox.experiments.analyze_search import first_solution_seconds, summarize_search_window


class AnalyzeSearchTests(unittest.TestCase):
    def test_first_solution_uses_scoring_timestamp_and_root_clock_anchor(self):
        with tempfile.TemporaryDirectory() as temporary:
            journal = Path(temporary) / "JOURNAL.jsonl"
            records = [{"timestamp": f"2026-12-05T08:00:{seconds:02}",
                        "data": {"creation_time": 1796428800 - 28800, "is_buggy": buggy, "metric": metric}}
                       for seconds, buggy, metric in ((0, True, None), (10, True, .7), (20, False, .8))]
            records[0]["data"]["creation_time"] = 1796428800 - 28800
            journal.write_text("\n".join(json.dumps(record) for record in records))
            self.assertEqual(first_solution_seconds(journal, records[0]["data"]["creation_time"]), 20)

    def test_selection_uses_validation_score_not_private_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            journal = root / "searches/run/checkpoint"
            journal.mkdir(parents=True)
            values = {"summary.json": {"makespan_seconds": 50, "searches_completed": 1, "searches_with_solution": 1},
                      "plan.json": {"tasks": ["task", "other"], "seed": 42, "steps": 3, "timeout": 300, "budget": 1800, "wall_seconds": 2700},
                      "environment.json": {"pool_config": {"mode": "colocated", "colocated_capacity": 1}},
                      "searches.json": [{"run_id": "run", "task": "task", "summary": {"started": 1, "finished": 50}},
                                        {"run_id": "other-run", "task": "other"}],
                      "executions.json": {},
                      "measurements.json": {"time_weighted_resources": {}, "maximum_concurrent_leases": 1,
                                            "model_decisions": 0, "model_failures": 0, "model_latency_seconds_total": 0,
                                            "prompt_tokens": 0, "completion_tokens": 0}}
            for name, value in values.items():
                (root / name).write_text(json.dumps(value))
            nodes = [{"id": "validation-best", "is_buggy": False, "metric": .9, "metric_maximize": True,
                      "metric_info": {"score": .7}, "code": "pass"},
                     {"id": "private-best", "is_buggy": False, "metric": .8, "metric_maximize": True,
                      "metric_info": {"score": .99}, "code": "pass"}]
            (journal / "journal.jsonl").write_text("\n".join(json.dumps(node) for node in nodes))
            result = summarize_search_window(root)
            self.assertEqual(result["policy"], "naive")
            self.assertEqual(result["candidate_successes_per_hour"], 0)
            self.assertEqual(result["valid_nodes"], 2)
            self.assertAlmostEqual(result["valid_nodes_per_hour"], 144)
            self.assertAlmostEqual(result["task_outcomes"]["task"]["valid_nodes_per_hour"], 144)
            self.assertEqual(result["task_outcomes"]["other"]["searches_with_solution"], 0)
            self.assertEqual(result["task_outcomes"]["other"]["valid_nodes_per_hour"], 0)
            self.assertEqual(result["agent_oom_retries"], 0)
            self.assertEqual(result["searches"][0]["selected_node_id"], "validation-best")
            self.assertEqual(result["searches"][0]["selected_private_score"], .7)
            values["summary.json"]["searches_with_solution"] = 0
            (root / "summary.json").write_text(json.dumps(values["summary.json"]))
            result = summarize_search_window(root)
            self.assertEqual(result["searches_with_solution"], 1)
            for node in nodes:
                node["metric_maximize"] = False
            (journal / "journal.jsonl").write_text("\n".join(json.dumps(node) for node in nodes))
            result = summarize_search_window(root)
            self.assertEqual(result["searches"][0]["selected_node_id"], "private-best")
            (root / "executions.json").write_text(json.dumps({"unsafe": {"state": "cleanup_failed", "result": {"cleanup_verified": False}}}))
            with self.assertRaisesRegex(ValueError, "unverified execution cleanup"):
                summarize_search_window(root)

    def test_invalid_window_cannot_enter_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "invalid.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "invalid search window"):
                summarize_search_window(root)
