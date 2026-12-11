"""Compare a hand-built empirical policy against FIFO and trace-only diagnostics."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from sharedsandbox.experiments.scheduler_mle import compare
from sharedsandbox.experiments.scheduler_replay import fifo, replay, trace_observations
from sharedsandbox.processes import atomic_json


TRAIN = ('long-same-fixed8-31708-r1', 'multi-mixed-fixed8-32864-r1', 'multi-same-fixed8-32864-r1')
VALIDATION = ('long-random-fixed8-31708-r1',)
TEST = ('long-mixed-fixed8-31708-r1', 'multi-random-fixed8-32864-r1')
LIBRARIES = frozenset(('catboost', 'lightgbm', 'xgboost', 'torch', 'tensorflow', 'sklearn'))


def groups(item):
    purpose = item['purpose']
    if purpose == 'data_preview':
        return ((purpose,),)
    static = item['static']
    family = tuple(sorted(LIBRARIES.intersection(static['imports'])))
    size = sum(static['lines'] >= boundary for boundary in (50, 100, 200))
    return ((purpose,), (purpose, family), (purpose, family, size),
            (purpose, family, size, item['task']))


def empirical_model(windows):
    aggregates = defaultdict(lambda: [0, 0., 0.])
    for window in windows:
        traces = trace_observations(window)
        for row in window['records']:
            item = row['input']
            if item['id'] not in traces:
                continue
            probability, duration = traces[item['id']]
            for key in groups(item):
                total = aggregates[key]
                total[0] += 1
                total[1] += probability
                total[2] += duration

    def predict(item):
        probability, duration = (.4, 300.) if item['purpose'] == 'candidate' else (0., 15.)
        for key in groups(item):
            count, successes, seconds = aggregates.get(key, (0, 0., 0.))
            prior = 24
            probability = (successes + prior * probability) / (count + prior)
            duration = (seconds + prior * duration) / (count + prior)
        return probability, duration

    return predict


def policy(predict, deadline_weight):
    def choose(pending, running, now):
        def score(item):
            probability, duration = predict(item)
            wait = now - item['arrival']
            slack = item['queue_deadline'] - now
            if item['purpose'] == 'data_preview':
                probability = 1.
            return (probability * 60 / max(1., duration) * (1 + min(2., wait / 600))
                    + deadline_weight * max(0., 1 - slack / 600))

        return max(pending, key=score)['id']

    return choose


def evaluate(windows, names, predict, choose=None, *, oracle=False):
    results = {}
    for name in names:
        window = windows[name]
        trace = trace_observations(window)
        rank = policy(lambda item: trace.get(item['id'], predict(item)), 0.) if oracle else choose
        levels = {}
        for contention in (0., .2):
            decisions = [0, 0]

            def select(pending, running, now):
                decisions[0] += 1
                decisions[1] += len(pending) > 1
                return rank(pending, running, now)

            outcome = replay(window, select, predictor=predict, trace=trace, contention=contention)
            levels[str(contention)] = dict(outcome, decisions=decisions[0], contested=decisions[1],
                                           known_success_ceiling=outcome['source_successes'],
                                           known_headroom=outcome['source_successes'] - outcome['observed_successes'])
        results[name] = levels
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profiles', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    windows = {window['name']: window for window in json.loads(args.profiles.read_text())['windows']}
    predict = empirical_model([windows[name] for name in TRAIN])
    validation_fifo = evaluate(windows, VALIDATION, predict, fifo)
    trials = []
    for weight in (0., .25, 1.):
        results = evaluate(windows, VALIDATION, predict, policy(predict, weight))
        trials.append(dict(weight=weight, results=results, comparison=compare(results, validation_fifo)))
    selected = max(trials, key=lambda trial: (trial['comparison']['acceptable'],
                                             trial['comparison']['mean_gain_per_hour']))
    test_fifo = evaluate(windows, TEST, predict, fifo)
    test = evaluate(windows, TEST, predict, policy(predict, selected['weight']))
    assessment = compare(test, test_fifo)
    passed = all(result['acceptable'] and result['mean_gain_per_hour'] > 0 and result['worst_gain_per_hour'] >= 0
                 for result in (selected['comparison'], assessment))
    atomic_json(args.output, dict(training=TRAIN, validation_fifo=validation_fifo, trials=trials,
                                  selected_weight=selected['weight'], test_fifo=test_fifo, test=test,
                                  test_comparison=assessment, passed=passed,
                                  oracle_validation=evaluate(windows, VALIDATION, predict, oracle=True),
                                  oracle_test=evaluate(windows, TEST, predict, oracle=True)))


if __name__ == '__main__':
    main()
