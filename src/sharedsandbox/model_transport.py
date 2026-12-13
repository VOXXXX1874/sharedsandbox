"""Authenticated model HTTP requests through an existing Slurm allocation."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid
from urllib.request import ProxyHandler, Request, build_opener

from .processes import atomic_json


def request_via_slurm(job_id, model_url, token_file, payload=None, *, timeout=60, health=False):
    if not isinstance(job_id, str) or re.fullmatch(r'[0-9]{1,20}', job_id) is None:
        raise ValueError('invalid model Slurm job ID')
    command = ['srun', '--jobid=' + job_id, '--overcommit', '--ntasks=1', '--cpus-per-task=1',
               '--gres=gpu:0', '--job-name=sharedsandbox-model-rpc', sys.executable,
               '-m', 'sharedsandbox.model_transport', '--url', model_url,
               '--token-file', str(token_file), '--timeout', str(timeout)]
    if health:
        command.append('--health')
    environment = {name: value for name, value in os.environ.items()
                   if not name.startswith(('SLURM_', 'SLURMD_', 'SRUN_'))
                   or name in {'SLURM_CONF', 'SLURM_CONF_SERVER'}}
    environment.pop('ALLOCATION', None)
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, env=environment, start_new_session=True)
    try:
        stdout, stderr = process.communicate('' if health else json.dumps(payload, allow_nan=False) + '\n', timeout=timeout + 15)
    except BaseException as error:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            _, stderr = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, stderr = process.communicate()
        if isinstance(error, subprocess.TimeoutExpired):
            raise TimeoutError('model Slurm RPC exceeded its request and cleanup budget: ' + stderr[-2000:]) from None
        raise
    if process.returncode:
        raise RuntimeError(f'model Slurm RPC failed ({process.returncode}): {stderr[-2000:]}')
    return json.loads(stdout)


def request_via_relay(directory, job_id, payload, *, timeout=60):
    root = Path(directory)
    service = json.loads((root / 'service.json').read_text())
    if service['job_id'] != job_id:
        raise ValueError('model relay allocation identity does not match configuration')
    if service.get('protocol') != 2:
        raise ValueError('unsupported model relay protocol')
    identifier = uuid.uuid4().hex
    response_path = root / 'responses' / (identifier + '.json')
    response_path.touch(exist_ok=False)
    atomic_json(root / 'requests' / (identifier + '.json'), {
        'id': identifier, 'created': time.time(), 'deadline': time.time() + timeout, 'payload': payload})
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with response_path.open() as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
            content = stream.read()
        if content:
            response = json.loads(content)
            if response.get('id') != identifier or response.get('job_id') != job_id:
                raise ValueError('model relay response identity does not match request')
            if 'error' in response:
                raise RuntimeError('model relay failed: ' + response['error'])
            return response['result']
        time.sleep(.2)
    raise TimeoutError('model relay request exceeded its deadline')


def write_relay_response(path, response):
    with path.open('a+') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        stream.seek(0)
        stream.truncate()
        json.dump(response, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def serve_relay(directory, job_id, model_url, token_file, *, timeout=120):
    root = Path(directory)
    for name in ('requests', 'responses', 'inflight', 'completed'):
        (root / name).mkdir(mode=0o700, parents=True, exist_ok=True)
    root.chmod(0o700)
    with (root / 'relay.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(root / 'service.json', {'job_id': job_id, 'model_url': model_url,
                    'pid': os.getpid(), 'hostname': os.uname().nodename, 'started': time.time(), 'protocol': 2})
        for abandoned in (root / 'inflight').glob('*.json'):
            write_relay_response(root / 'responses' / abandoned.name, {'id': abandoned.stem, 'job_id': job_id,
                        'error': 'relay restarted during the previous request; it was not resubmitted'})
            abandoned.replace(root / 'completed' / abandoned.name)
        while True:
            for source in sorted((root / 'requests').glob('*.json')):
                claimed = root / 'inflight' / source.name
                try:
                    source.replace(claimed)
                except FileNotFoundError:
                    continue
                response = {'id': claimed.stem, 'job_id': job_id, 'started': time.time()}
                try:
                    request = json.loads(claimed.read_text())
                    if request['id'] != claimed.stem or re.fullmatch(r'[0-9a-f]{32}', claimed.stem) is None:
                        raise ValueError('invalid relay request identity')
                    remaining = request['deadline'] - time.time() - 2
                    if not math.isfinite(remaining) or remaining <= 0:
                        raise TimeoutError('relay request expired before dispatch')
                    response['result'] = request_via_slurm(job_id, model_url, token_file, request['payload'],
                                                           timeout=min(timeout, remaining))
                except Exception as error:
                    response['error'] = f'{type(error).__name__}: {error}'
                response['finished'] = time.time()
                write_relay_response(root / 'responses' / claimed.name, response)
                claimed.replace(root / 'completed' / claimed.name)
            time.sleep(.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--token-file', required=True, type=Path)
    parser.add_argument('--timeout', type=float, default=60)
    parser.add_argument('--health', action='store_true')
    parser.add_argument('--job-id')
    parser.add_argument('--serve-relay', type=Path)
    args = parser.parse_args()
    if args.serve_relay is not None:
        if args.job_id is None:
            parser.error('--serve-relay requires --job-id')

        def interrupt(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        try:
            serve_relay(args.serve_relay, args.job_id, args.url, args.token_file, timeout=args.timeout)
        except KeyboardInterrupt:
            pass
        return
    payload = None if args.health else json.loads(sys.stdin.readline())
    if args.job_id is not None:
        result = request_via_slurm(args.job_id, args.url, args.token_file, payload,
                                   timeout=args.timeout, health=args.health)
    else:
        if args.health:
            request = Request(args.url.rstrip('/').removesuffix('/v1') + '/health')
        else:
            token = args.token_file.read_text().strip()
            if not token:
                raise ValueError('empty model token')
            request = Request(args.url.rstrip('/') + '/chat/completions',
                              data=json.dumps(payload, allow_nan=False).encode(),
                              headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
        with build_opener(ProxyHandler({})).open(request, timeout=args.timeout) as response:
            result = {'healthy': True} if args.health else json.load(response)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
