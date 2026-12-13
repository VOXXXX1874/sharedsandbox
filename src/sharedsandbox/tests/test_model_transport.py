from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from sharedsandbox.agent_config import AgentConfig
from sharedsandbox.model_policy import query_model
from sharedsandbox.model_transport import request_via_relay, request_via_slurm, write_relay_response


class ModelTransportTests(unittest.TestCase):
    def test_real_http_roundtrip_through_fake_slurm_preserves_auth_and_clears_old_allocation(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                self.server.received = {'authorization': self.headers['Authorization'],
                                        'payload': json.loads(self.rfile.read(int(self.headers['Content-Length'])))}
                response = {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps({
                    'capacities': [], 'admissions': [], 'wait_seconds': 0, 'reason': 'test'})}}],
                            'model': 'test-model', 'usage': {'prompt_tokens': 1, 'completion_tokens': 1}}
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())

            def log_message(self, *arguments):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                token = root / 'token'
                token.write_text('transport-test-token')
                capture = root / 'capture.json'
                runner = root / 'srun'
                runner.write_text(f'#!{sys.executable}\n' + '''import json,os,subprocess,sys
from pathlib import Path
Path(os.environ['MODEL_RPC_CAPTURE']).write_text(json.dumps({
    'arguments':sys.argv[1:],
    'allocation':os.environ.get('ALLOCATION'),
    'slurm':{name:value for name,value in os.environ.items() if name.startswith(('SLURM_','SLURMD_','SRUN_'))}}))
index=sys.argv.index(sys.executable)
subprocess.run(sys.argv[index:],input=sys.stdin.read(),text=True,check=True)
''')
                runner.chmod(0o700)
                endpoint = f'http://127.0.0.1:{server.server_port}/v1'
                config = AgentConfig(model_url=endpoint, token_file=token, slurm_job_id='12345')
                with patch.dict(os.environ, {'PATH': str(root) + os.pathsep + os.environ['PATH'],
                                            'MODEL_RPC_CAPTURE': str(capture), 'ALLOCATION': 'old',
                                            'SLURM_JOB_ID': 'old', 'SLURM_STEP_ID': 'old.1',
                                            'SLURM_CPUS_PER_TASK': '99', 'SRUN_TEST': 'old'}):
                    response = query_model(config, {'pending': []})
                    self.assertEqual(response['transport'], 'slurm_job_step')
                    self.assertEqual(response['slurm_job_id'], '12345')
                    observed = json.loads(capture.read_text())
                    self.assertIsNone(observed['allocation'])
                    self.assertTrue(set(observed['slurm']) <= {'SLURM_CONF', 'SLURM_CONF_SERVER'})
                    self.assertIn('--jobid=12345', observed['arguments'])
                    self.assertIn('--gres=gpu:0', observed['arguments'])
                    self.assertNotIn('transport-test-token', observed['arguments'])
                    self.assertEqual(server.received['authorization'], 'Bearer transport-test-token')
                    self.assertFalse(server.received['payload']['chat_template_kwargs']['enable_thinking'])
                    self.assertEqual(request_via_slurm('12345', endpoint, token, timeout=5, health=True), {'healthy': True})
                    relay = root / 'relay'
                    broker = subprocess.Popen([sys.executable, '-m', 'sharedsandbox.model_transport',
                        '--url', endpoint, '--token-file', str(token), '--job-id', '12345',
                        '--timeout', '10', '--serve-relay', str(relay)],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    try:
                        deadline = time.monotonic() + 5
                        while not (relay / 'service.json').exists() and time.monotonic() < deadline:
                            time.sleep(.02)
                        self.assertTrue((relay / 'service.json').exists())
                        relayed = query_model(replace(config, relay_directory=str(relay), request_timeout_seconds=5),
                                              {'pending': []})
                        self.assertEqual(relayed['transport'], 'filesystem_slurm_relay')
                        records = [json.loads(path.read_text()) for path in (relay / 'responses').glob('*.json')]
                        self.assertEqual(len(records), 1)
                        self.assertEqual(records[0]['job_id'], '12345')
                        self.assertEqual(records[0]['result']['model'], 'test-model')
                        self.assertEqual(relay.stat().st_mode & 0o777, 0o700)
                    finally:
                        broker.terminate()
                        broker.communicate(timeout=10)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_invalid_job_identity_is_rejected_before_process_launch(self):
        with patch('sharedsandbox.model_transport.subprocess.Popen') as launch:
            for job_id in (None, 123, '1;false', '-1', '１２', '9' * 21):
                with self.assertRaises(ValueError):
                    request_via_slurm(job_id, 'http://localhost/v1', Path('unused'))
            launch.assert_not_called()

    def test_timeout_terminates_only_the_rpc_process_group(self):
        process = Mock(pid=12345)
        process.communicate.side_effect = [subprocess.TimeoutExpired('srun', 1), ('', '')]
        with patch('sharedsandbox.model_transport.subprocess.Popen', return_value=process), \
                patch('sharedsandbox.model_transport.os.killpg') as terminate:
            with self.assertRaises(TimeoutError):
                request_via_slurm('123', 'http://localhost/v1', Path('unused'), {}, timeout=1)
            terminate.assert_called_once_with(12345, signal.SIGTERM)

    def test_rpc_failure_does_not_fall_back_to_direct_http(self):
        with tempfile.TemporaryDirectory() as temporary:
            token = Path(temporary) / 'token'
            token.write_text('test')
            config = AgentConfig(model_url='http://localhost/v1', token_file=token, slurm_job_id='123')
            with patch('sharedsandbox.model_policy.request_via_slurm', side_effect=RuntimeError('unavailable')), \
                    patch('sharedsandbox.model_policy.build_opener') as direct:
                with self.assertRaisesRegex(RuntimeError, 'unavailable'):
                    query_model(config, {'pending': []})
                direct.assert_not_called()

    def test_agent_configuration_validates_optional_rpc_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            token = Path(temporary) / 'token'
            token.write_text('test')
            config = AgentConfig(model_url='http://localhost/v1', token_file=token)
            self.assertIsNone(config.slurm_job_id)
            self.assertEqual(replace(config, slurm_job_id='123').slurm_job_id, '123')
            for job_id in (True, 123, '', '1.2', '１２'):
                with self.assertRaises(ValueError):
                    replace(config, slurm_job_id=job_id)
            with self.assertRaisesRegex(ValueError, 'relay requires'):
                replace(config, relay_directory=temporary)

    def test_relay_rejects_a_different_allocation_without_dispatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'service.json').write_text(json.dumps({'job_id': '999'}))
            with self.assertRaisesRegex(ValueError, 'identity'):
                request_via_relay(root, '123', {}, timeout=.01)
            self.assertFalse((root / 'requests').exists())

    def test_relay_timeout_keeps_request_evidence_without_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'service.json').write_text(json.dumps({'job_id': '123', 'protocol': 2}))
            (root / 'requests').mkdir()
            (root / 'responses').mkdir()
            with self.assertRaises(TimeoutError):
                request_via_relay(root, '123', {'test': True}, timeout=.01)
            self.assertEqual(len(list((root / 'requests').glob('*.json'))), 1)

    def test_response_writer_preserves_precreated_inode_for_nfs_lock_coherence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'response.json'
            path.touch()
            inode = path.stat().st_ino
            write_relay_response(path, {'result': 'long result'})
            write_relay_response(path, {'result': 1})
            self.assertEqual(path.stat().st_ino, inode)
            self.assertEqual(json.loads(path.read_text()), {'result': 1})
