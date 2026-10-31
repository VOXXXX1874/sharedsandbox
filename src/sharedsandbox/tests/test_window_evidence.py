import json
from pathlib import Path
import tempfile
import unittest

from ..experiments.window_evidence import collect, save_policy


class WindowEvidenceTests(unittest.TestCase):
    def test_window_snapshot_and_concurrent_partial_log_line(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            control = directory / "pool/control"
            control.mkdir(parents=True)
            output = directory / "output"
            output.mkdir()
            (directory / "config.json").write_text(json.dumps({"root": str(directory / "pool"), "mode": "agent"}))
            policy = {"source_hashes": {"engine.py": "original"}, "mode": "agent"}
            (control / "controller.json").write_text(json.dumps(policy))
            (directory / "agent-config.json").write_text(json.dumps({"model": "test", "token_file": "token-path"}))
            save_policy(directory, output)
            (control / "controller.json").write_text(json.dumps({"source_hashes": {"engine.py": "changed"}}))
            (control / "resources.jsonl").write_text('{"timestamp":1}\n{"timestamp":3}\n{"timestamp":')
            (control / "agent.jsonl").write_text('{"applied_at":2}\n{"applied_at":5}\n')
            collect(directory, output, 2, 4)
            captured = json.loads((output / "policy.json").read_text())
            self.assertEqual(captured["source_hashes"], policy["source_hashes"])
            self.assertEqual(captured["agent_config"]["model"], "test")
            self.assertEqual((output / "resource_samples.jsonl").read_text(), '{"timestamp":3}\n')
            self.assertEqual((output / "agent_decisions.jsonl").read_text(), '{"applied_at":2}\n')


if __name__ == "__main__":
    unittest.main()
