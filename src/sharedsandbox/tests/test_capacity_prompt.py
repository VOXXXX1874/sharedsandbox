from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ..agent_config import AgentConfig
from ..model_policy import CAPACITY_GUIDANCE, SYSTEM_PROMPT, policy_input
from ..observations import execution_view
from ..workload_summary import historical_peaks, summarize, with_historical_peaks


class CapacityPromptTests(unittest.TestCase):
    def observation(self):
        return {"devices": [{"uuid": "GPU-one", "capacity": 2}, {"uuid": "GPU-two", "capacity": 1}],
                "active": [{"gpu_uuid": "GPU-one"}, {"gpu_uuid": "GPU-one"}, {"gpu_uuid": "GPU-two"}],
                "pending": [{"execution_id": "candidate"}], "free_cpu_slots": 7}

    def test_baseline_prompt_and_observation_are_unchanged(self):
        original = self.observation()
        prompt, observation = policy_input("baseline", original)
        self.assertEqual(prompt, SYSTEM_PROMPT)
        self.assertIs(observation, original)

    def test_capacity_guidance_has_explicit_slots_and_preserves_input(self):
        original = self.observation()
        before = deepcopy(original)
        prompt, observation = policy_input("capacity_consistent", original)
        self.assertEqual(prompt, SYSTEM_PROMPT + "\n\n" + CAPACITY_GUIDANCE)
        self.assertEqual(observation["devices"][0]["active_count"], 2)
        self.assertEqual(observation["devices"][0]["free_admission_slots"], 0)
        self.assertEqual(observation["devices"][1]["active_count"], 1)
        self.assertEqual(observation["free_cpu_slots"], 7)
        self.assertEqual(original, before)
        self.assertEqual(observation["pending"], original["pending"])

    def test_lowered_capacity_does_not_produce_negative_free_slots(self):
        original = self.observation()
        original["devices"][0]["capacity"] = 0
        _, observation = policy_input("capacity_consistent", original)
        self.assertEqual(observation["devices"][0]["active_count"], 2)
        self.assertEqual(observation["devices"][0]["free_admission_slots"], 0)

    def test_unknown_variant_is_rejected(self):
        with self.assertRaises(ValueError):
            policy_input("unknown", self.observation())
        with tempfile.TemporaryDirectory() as temporary:
            token = Path(temporary) / "token"
            token.write_text("test")
            with self.assertRaises(ValueError):
                AgentConfig(model_url="http://localhost:18080/v1", token_file=token, prompt_variant="unknown")

    def test_compact_view_summarizes_code_and_keeps_oom_marker(self):
        request = {"code": "import torch\nmodel = resnet18()\nloader = DataLoader(data, batch_size=32)",
                   "metadata": {"purpose": "candidate", "oom_retry": True}, "timeout_seconds": 300}
        execution = {"id": "next", "run_id": "run", "candidate_id": "candidate", "state": "queued",
                     "submitted": 0, "admitted": None, "request": request}
        view = execution_view(None, execution, SimpleNamespace(prompt_variant="compact_aggressive"))
        self.assertNotIn("code", view)
        self.assertNotIn("metadata", view)
        self.assertTrue(view["oom_retry"])
        self.assertEqual(view["workload"]["frameworks"], ["torch"])
        self.assertEqual(view["workload"]["model_symbols"], ["resnet18"])
        self.assertEqual(view["workload"]["literal_parameters"], {"batch_size": 32})
        self.assertEqual(view["workload"]["phase_hints"], ["load"])
        self.assertIsNone(view["workload"]["peak_gpu_mib"])
        prompt, _ = policy_input("compact_aggressive", self.observation())
        self.assertIn("held_seconds", prompt)

    def test_peak_priors_use_only_historical_colocated_successes(self):
        def row(code, gpu, state="succeeded"):
            return {"input": {"purpose": "candidate", "task": "cactus", "code": code},
                    "observed": {"state": state, "sampled_gpu_peak_mib": gpu,
                                 "sampled_rss_peak_kib": 2048}}

        windows = [{"name": "multi-mixed-fixed8", "records": [
            *[row("import torch", gpu) for gpu in (100, 200, None, 300, 400)],
            row("import pandas", 1000), row("import torch", 8000, "failed")]},
            {"name": "long-mixed-fixed8", "records": [row("import torch", 9000)]}]
        peaks = historical_peaks(windows)
        matched = with_historical_peaks(summarize("import torch"), "cactus", peaks)
        self.assertEqual(matched["peak_group"], "task_and_frameworks")
        self.assertEqual(matched["peak_gpu_mib"], 250)
        self.assertEqual(matched["peak_host_mib"], 2)
        self.assertEqual(matched["gpu_peak_samples"], 4)
        fallback = with_historical_peaks(summarize("import pandas"), "cactus", peaks)
        self.assertEqual(fallback["peak_group"], "task")
        self.assertEqual(fallback["peak_gpu_mib"], 300)
        unknown = with_historical_peaks(summarize("import torch"), "unseen", peaks)
        self.assertIsNone(unknown["peak_gpu_mib"])

    def test_resource_curve_is_a_historical_group_prior_not_current_future_data(self):
        curve = {'lease_seconds': 80, 'bins': [
            {'start_fraction': index / 4, 'end_fraction': (index + 1) / 4,
             'gpu_mib': 100 * index if index else None, 'host_mib': 50}
            for index in range(4)]}
        row = {'input': {'purpose': 'candidate', 'task': 'cactus', 'code': 'import torch'},
               'observed': {'state': 'succeeded', 'sampled_gpu_peak_mib': 300,
                            'sampled_rss_peak_kib': 51200, 'sampled_resource_curve': curve}}
        groups = historical_peaks([{'name': 'multi-mixed-fixed8', 'records': [row]}])
        result = with_historical_peaks(summarize('import torch'), 'cactus', groups)
        self.assertEqual(result['resource_curve']['histories'], 1)
        self.assertEqual(result['resource_curve']['lease_seconds_p50'], 80)
        self.assertIsNone(result['resource_curve']['bins'][0]['gpu_mib'])
        self.assertEqual(result['resource_curve']['bins'][1]['gpu_mib'], 100)
        self.assertEqual(result['resource_curve']['group'], 'task')
        self.assertNotIn('code', result)
