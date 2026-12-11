"""Separate arrival-time inputs from retrospective labels in fixed8 archives."""

import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path

from sharedsandbox.processes import atomic_json


def read_json(path):
    return json.loads(path.read_text())


def code_features(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"lines": len(code.splitlines()), "syntax_ok": False, "imports": []}
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split('.')[0])
    return {"lines": len(code.splitlines()), "syntax_ok": True, "imports": sorted(imports)}


def samples(path):
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def convert(directory):
    environment = read_json(directory / 'environment.json')
    pool = environment['pool_config']
    if (pool['mode'], pool['colocated_capacity']) != ('colocated', 8):
        raise ValueError(f'{directory}: expected a fixed8 window')
    summary = read_json(directory / 'summary.json')
    tasks = {row['run_id']: row['task'] for row in read_json(directory / 'searches.json')}
    nodes = defaultdict(list)
    for path in directory.glob('searches/*/*_search_data.json'):
        for node in read_json(path)['nodes']:
            nodes[(path.parent.name, node['code'].strip())].append(node)
    gpu_samples = defaultdict(list)
    for sample in samples(directory / 'resource_samples.jsonl'):
        for process in sample['compute_processes']:
            if process['memory_used_mib'] is not None:
                gpu_samples[process['gpu_uuid']].append((sample['timestamp'], process['pid'], process['memory_used_mib']))
    records = []
    seconds = lambda value: None if value is None else value - summary['started']
    executions = read_json(directory / 'executions.json')
    for execution in sorted(executions.values(), key=lambda row: row['submitted']):
        request, result = execution['request'], execution['result']
        code, run = request['code'], execution['run_id']
        metadata = request['metadata']
        if metadata['purpose'] not in {'candidate', 'data_preview'}:
            continue
        matches = nodes[(run, code.strip())] if metadata['purpose'] == 'candidate' else []
        gpu = result.get('gpu_uuid')
        attempt = result.get('attempt_directory')
        rss_peak, gpu_peak = None, None
        lifetimes = {}
        if attempt:
            for sample in samples(Path(attempt) / 'resources.jsonl'):
                timestamp = sample['timestamp']
                total = 0
                for process in sample['processes']:
                    identity = (process['pid'], process['start_ticks'])
                    lifetimes.setdefault(identity, [timestamp, timestamp])[1] = timestamp
                    total += process['rss_kib']
                rss_peak = max(rss_peak or 0, total)
        by_pid = defaultdict(list)
        for (pid, _), interval in lifetimes.items():
            by_pid[pid].append(interval)
        observed = defaultdict(float)
        for timestamp, pid, memory in gpu_samples[gpu]:
            if any(first <= timestamp <= last for first, last in by_pid.get(pid, ())):
                observed[timestamp] += memory
        if observed:
            gpu_peak = max(observed.values())
        records.append({
            'input': {'id': execution['id'], 'run': run, 'task': tasks[run],
                      'purpose': metadata['purpose'], 'arrival': seconds(execution['submitted']),
                      'queue_deadline': seconds(min(execution['submitted'] + request['queue_timeout_seconds'],
                                                    request.get('deadline') or float('inf'))),
                      'timeout_seconds': request['timeout_seconds'], 'retry_of': metadata.get('retry_of'),
                      'code': code, 'static': code_features(code)},
            'observed': {'state': execution['state'], 'admitted': seconds(execution['admitted']),
                         'started': seconds(result.get('started')), 'finished': seconds(execution['finished']),
                         'gpu': gpu, 'cpu_ids': result.get('cpu_ids'),
                         'neighbors_at_admission': result.get('neighbors_at_admission'),
                         'sampled_rss_peak_kib': rss_peak, 'sampled_gpu_peak_mib': gpu_peak,
                         'node_matches': [node['id'] for node in matches],
                         'parents': matches[0]['parents'] if len(matches) == 1 else None},
        })
    return {'name': directory.name, 'horizon': summary['makespan_seconds'],
            'capacity': pool['colocated_capacity'], 'gpu_count': len(pool['gpu_uuids']),
            'cpu_slots': len(pool['cpu_ids']) // pool['cpus_per_execution'], 'records': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('windows', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    atomic_json(args.output, {'windows': [convert(path) for path in args.windows]})


if __name__ == '__main__':
    main()
