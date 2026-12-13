import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import uuid


class ResourceWaitTests(unittest.TestCase):
    def test_transient_queue_errors_and_accounting_lag_do_not_allocate(self):
        project = Path(__file__).resolve().parents[3]
        label = 'test-resource-wait-' + uuid.uuid4().hex
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            command = root / 'mock-command'
            command.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
root = Path(os.environ['WAIT_TEST_ROOT'])
path = root / 'state.json'
state = json.loads(path.read_text()) if path.exists() else {'queue': 0, 'accounting': 0, 'sleeps': []}
name = Path(sys.argv[0]).name
exitcode = 0
if name == 'squeue':
    state['queue'] += 1
    if os.environ.get('WAIT_TEST_TERMINAL') or state['queue'] == 1:
        exitcode = 1
    elif state['queue'] == 2:
        print('900001|RUNNING|2030-01-01T00:00:00')
elif name == 'sacct':
    state['accounting'] += 1
    print('900001|' + ('TIMEOUT' if os.environ.get('WAIT_TEST_TERMINAL') or state['queue'] >= 4 else 'RUNNING'))
elif name == 'sleep':
    state['sleeps'].append(int(sys.argv[1]))
elif name == 'salloc':
    state['allocated_after_queue'] = state['queue']
    state['allocated_after_accounting'] = state['accounting']
    state['allocation_args'] = sys.argv[1:]
    state['slurm_environment'] = [key for key in os.environ if key.startswith('SLURM_')]
    state['allocation_environment'] = os.environ.get('ALLOCATION')
    state['scheduler_node'] = os.environ.get('FINAL_SCHEDULER_NODE')
path.write_text(json.dumps(state))
raise SystemExit(exitcode)
''')
            command.chmod(0o700)
            for name in ('squeue', 'sacct', 'sleep', 'salloc'):
                (root / name).symlink_to(command)
            environment = {**os.environ, 'PATH': str(root) + os.pathsep + os.environ['PATH'],
                           'WAIT_TEST_ROOT': str(root), 'SHAREDSANDBOX_ENV_FILE': '/dev/null',
                           'ALLOCATION': 'stale-allocation', 'SLURM_JOB_ID': 'stale-allocation'}
            environment.pop('FINAL_SCHEDULER_NODE', None)
            try:
                subprocess.run(['bash', 'scripts/run_final_agent_when_resources.sh',
                                'accepted-baseline', label, '900001'], cwd=project,
                               env=environment, check=True, timeout=10)
                state = json.loads((root / 'state.json').read_text())
                self.assertEqual(state['allocated_after_queue'], 4)
                self.assertEqual(state['allocated_after_accounting'], 3)
                self.assertEqual(state['sleeps'], [300, 1800, 300])
                self.assertTrue(set(state['slurm_environment']) <= {'SLURM_CONF', 'SLURM_CONF_SERVER'})
                self.assertIsNone(state['allocation_environment'])
                self.assertEqual(state['scheduler_node'], 'gpu28')
                self.assertIn('--gpus-per-node=2', state['allocation_args'])
                self.assertIn('projgpu35', state['allocation_args'])
                self.assertEqual(state['allocation_args'][-3:], [label, 'agent', 'accepted-baseline'])
                (root / 'state.json').unlink()
                environment['WAIT_TEST_TERMINAL'] = '1'
                subprocess.run(['bash', 'scripts/run_final_agent_when_resources.sh',
                                'accepted-baseline', label, '900001'], cwd=project,
                               env=environment, check=True, timeout=10)
                state = json.loads((root / 'state.json').read_text())
                self.assertEqual(state['allocated_after_queue'], 1)
                self.assertEqual(state['allocated_after_accounting'], 1)
                self.assertEqual(state['sleeps'], [])
            finally:
                for suffix in ('-resource-wait.log', '-deferred.lock'):
                    (project / 'runtime' / (label + suffix)).unlink(missing_ok=True)
