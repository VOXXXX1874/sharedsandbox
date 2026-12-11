"""Evaluate an online ranking policy under fixed arrivals and observed service times."""

import argparse
from collections import Counter
import heapq
import json
import math
from pathlib import Path
import statistics

from sharedsandbox.processes import atomic_json


def fifo(pending, running, now):
    return pending[0]['id']


def trace_observations(window):
    observations = {}
    for row in window['records']:
        observed = row['observed']
        if observed['admitted'] is None or observed['finished'] is None:
            continue
        success = float(row['input']['purpose'] == 'candidate' and observed['state'] == 'succeeded')
        observations[row['input']['id']] = (success, max(1e-6, observed['finished'] - observed['admitted']))
    return observations


def replay(window, choose=fifo, *, predictor=None, trace=None, contention=0.0):
    horizon = window['horizon']
    rows = sorted(window['records'], key=lambda row: row['input']['arrival'])
    unknown = sum(row['observed']['admitted'] is None for row in rows)
    source_successes = sum(row['input']['purpose'] == 'candidate' and row['observed']['state'] == 'succeeded'
                           for row in rows)
    source_expired = sum(row['input']['purpose'] == 'candidate' and row['observed']['state'] == 'expired'
                         for row in rows)
    pending, running, waits = {}, [], []
    gpu_load = [0] * window.get('gpu_count', 1)
    cpu_slots = window.get('cpu_slots', len(gpu_load) * window['capacity'])
    completed, expired, index = Counter(), 0, 0
    expected_successes = actual_successes = service_samples = 0.0
    unknown_candidate_completions = 0
    while index < len(rows) or running or pending:
        now = min(rows[index]['input']['arrival'] if index < len(rows) else math.inf,
                  running[0][0] if running else math.inf,
                  min((row['input']['queue_deadline'] for row in pending.values()), default=math.inf))
        if now > horizon:
            break
        while running and running[0][0] <= now:
            _, _, gpu, row, probability = heapq.heappop(running)
            gpu_load[gpu] -= 1
            if row['input']['purpose'] == 'candidate':
                if trace is not None and row['input']['id'] not in trace:
                    unknown_candidate_completions += 1
                completed[row['input']['task']] += probability
                expected_successes += probability
                if row['observed']['admitted'] is not None:
                    actual_successes += row['observed']['state'] == 'succeeded'
        while index < len(rows) and rows[index]['input']['arrival'] <= now:
            row = rows[index]
            pending[row['input']['id']] = row
            index += 1
        for execution_id, row in tuple(pending.items()):
            if row['input']['queue_deadline'] <= now:
                expired += row['input']['purpose'] == 'candidate'
                del pending[execution_id]
        while pending and len(running) < cpu_slots:
            gpu = min(range(len(gpu_load)), key=gpu_load.__getitem__)
            if gpu_load[gpu] >= window['capacity']:
                break
            occupied = {row['input'].get('run', row['input']['id']) for _, _, _, row, _ in running}
            eligible = {}
            for execution_id, row in pending.items():
                run = row['input'].get('run', execution_id)
                if run not in occupied:
                    eligible[execution_id] = row
                    occupied.add(run)
            if not eligible:
                break

            def online(row):
                return {key: value for key, value in row['input'].items() if key != 'code'}

            selected = choose([online(row) for row in eligible.values()],
                              [online(row) for _, _, _, row, _ in running], now)
            if selected not in eligible:
                raise ValueError('policy must select a pending execution ID')
            row = pending.pop(selected)
            if trace is not None and selected in trace:
                probability, duration = trace[selected]
            else:
                probability, duration = predictor(online(row)) if predictor else (0., 300.)
                if trace is not None:
                    probability = 0.
            service = max(1e-6, duration)
            service *= 1 + contention * gpu_load[gpu] / max(1, window['capacity'] - 1)
            heapq.heappush(running, (now + service, selected, gpu, row, probability))
            gpu_load[gpu] += 1
            if row['input']['purpose'] == 'candidate':
                waits.append(now - row['input']['arrival'])
                service_samples += 1
    return {'expected_successes': expected_successes,
            'expected_successes_per_hour': expected_successes * 3600 / horizon,
            'observed_successes': actual_successes,
            'source_successes': source_successes, 'source_expired': source_expired,
            'unknown_candidate_completions': unknown_candidate_completions, 'horizon_seconds': horizon,
            'by_task': dict(completed), 'excluded_unobserved': unknown, 'expired_candidates': expired,
            'admitted_candidates': service_samples, 'not_admitted_in_source': unknown,
            'mean_wait_seconds': statistics.mean(waits) if waits else None,
            'p95_wait_seconds': sorted(waits)[math.ceil(.95 * len(waits)) - 1] if waits else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profiles', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    windows = json.loads(args.profiles.read_text())['windows']
    atomic_json(args.output, {window['name']: {'fifo': replay(window),
                                             'fifo_contention': replay(window, contention=.2)}
                              for window in windows})


if __name__ == '__main__':
    main()
