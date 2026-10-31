from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from ..agent_config import AgentConfig
from ..model_policy import CAPACITY_GUIDANCE, SYSTEM_PROMPT, policy_input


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
