import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ModelStepTests(unittest.TestCase):
    def test_offline_mode_is_explicitly_forwarded_through_clean_container_environment(self):
        project = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            python = root / 'python'
            python.write_text(f'#!{sys.executable}\n' + '''import os,sys
if sys.argv[1:] == ['-m','sharedsandbox.slurm_gpu']:
    print('GPU-test')
else:
    os.execv(sys.executable,[sys.executable,*sys.argv[1:]])
''')
            python.chmod(0o700)
            singularity = root / 'singularity'
            singularity.write_text(f'#!{sys.executable}\n' + '''import json,os,sys
from pathlib import Path
Path(os.environ['MODEL_STEP_CAPTURE']).write_text(json.dumps(sys.argv[1:]))
''')
            singularity.chmod(0o700)
            for offline in ('0', '1'):
                capture = root / ('arguments-' + offline + '.json')
                environment = {**os.environ, 'PATH': str(root) + os.pathsep + os.environ['PATH'],
                    'SHAREDSANDBOX_ENV_FILE': '/dev/null', 'PYTHON_BIN': str(python),
                    'MODEL_RUNTIME_DIR': str(root / ('model-' + offline)), 'MODEL_STEP_CAPTURE': str(capture),
                    'MODEL_ID': 'test-model', 'MODEL_REVISION': 'test-revision', 'MODEL_NAME': 'test-model',
                    'MODEL_PORT': '18083', 'HF_HOME': str(root / 'hf'), 'ASSET_BIND_ROOT': str(root),
                    'SLURM_JOB_ID': '123', 'SLURM_STEP_ID': '0', 'VLLM_OFFLINE': offline}
                environment.pop('ALLOCATION', None)
                subprocess.run(['bash', 'deploy/model_step.sh'], cwd=project, env=environment,
                               check=True, timeout=10, capture_output=True, text=True)
                arguments = json.loads(capture.read_text())
                self.assertIn('--cleanenv', arguments)
                self.assertEqual('HF_HUB_OFFLINE=1' in arguments, offline == '1')
                self.assertEqual('TRANSFORMERS_OFFLINE=1' in arguments, offline == '1')
                for index, argument in enumerate(arguments):
                    if argument in ('HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1'):
                        self.assertEqual(arguments[index - 1], '--env')
                self.assertIn('test-revision', arguments)
