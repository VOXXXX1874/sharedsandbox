import unittest

from sharedsandbox.experiments.scheduler_mle import compare, expression
from sharedsandbox.experiments.scheduler_replay import replay


def record(name, arrival, deadline, duration, state='succeeded'):
    return {'input': {'id': name, 'arrival': arrival, 'queue_deadline': deadline,
                      'task': 'task', 'purpose': 'candidate', 'code': 'pass'},
            'observed': {'admitted': arrival if duration is not None else None,
                         'finished': None if duration is None else arrival + duration,
                         'state': state}}


class SchedulerReplayTests(unittest.TestCase):
    def test_replay_hides_outcomes_and_future_arrivals(self):
        observations = []

        def choose(pending, running, now):
            observations.append((now, [item['id'] for item in pending]))
            for item in pending + running:
                self.assertLessEqual(item['arrival'], now)
                self.assertNotIn('code', item)
                self.assertNotIn('state', item)
                self.assertNotIn('finished', item)
            return pending[0]['id']

        estimator = lambda item: (1., {'first': 4., 'later': 5., 'unobserved': 1.}[item['id']])
        result = replay({'capacity': 1, 'horizon': 8, 'records': [
            record('first', 0, 10, 4), record('expires', 1, 3, 1),
            record('later', 2, 10, 5), record('unobserved', 3, 10, None),
        ]}, choose, predictor=estimator)
        self.assertEqual(observations, [(0, ['first']), (4, ['later', 'unobserved'])])
        self.assertEqual(result['observed_successes'], 1)
        self.assertEqual(result['not_admitted_in_source'], 1)
        self.assertEqual(result['expired_candidates'], 1)
        self.assertAlmostEqual(result['mean_wait_seconds'], 1.)

    def test_rejects_invalid_policy_choice(self):
        with self.assertRaisesRegex(ValueError, 'pending execution ID'):
            replay({'capacity': 1, 'horizon': 5, 'records': [record('first', 0, 5, 1)]},
                   lambda pending, running, now: 'not_pending')

    def test_capacity_is_per_gpu_but_cpu_limit_is_global(self):
        window = {'capacity': 1, 'gpu_count': 2, 'cpu_slots': 2, 'horizon': 6,
                  'records': [record('first', 0, 10, 5), record('second', 0, 10, 5),
                              record('third', 0, 10, 5)]}
        estimator = lambda item: (1., 5.)
        self.assertEqual(replay(window, predictor=estimator)['observed_successes'], 2)
        self.assertEqual(replay({**window, 'cpu_slots': 1}, predictor=estimator)['observed_successes'], 1)

    def test_single_active_execution_per_run(self):
        records = [record('first', 0, 10, 5), record('overlap', 1, 10, 2),
                   record('another-run', 1, 10, 2)]
        for row in records[:2]:
            row['input']['run'] = 'same-run'
        result = replay({'capacity': 2, 'horizon': 6, 'records': records},
                        predictor=lambda item: (1., 5. if item['id'] == 'first' else 2.))
        self.assertEqual(result['observed_successes'], 2)
        self.assertAlmostEqual(result['mean_wait_seconds'], 4 / 3)

    def test_score_language_is_limited_to_arithmetic(self):
        score = expression('probability / max(1, seconds) + age * 0.01')
        self.assertAlmostEqual(score({'probability': .8, 'seconds': 10, 'age': 2}), .1)
        for invalid in ('seconds.real', 'open(1)', 'target', 'min(seconds, age, key=active)'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                expression(invalid)

    def test_replay_fidelity_is_a_required_gate(self):
        outcome = replay({'capacity': 1, 'horizon': 5,
                          'records': [record('first', 0, 5, 1)]},
                         predictor=lambda item: (1., 1.))
        pair = {'window': {'0.0': outcome}}
        self.assertTrue(compare(pair, pair)['acceptable'])
        poor_replay = {**outcome, 'observed_successes': 0, 'source_successes': 10}
        self.assertFalse(compare(pair, {'window': {'0.0': poor_replay}})['acceptable'])
