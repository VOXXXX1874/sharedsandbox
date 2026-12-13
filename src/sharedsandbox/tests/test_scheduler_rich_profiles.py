import copy
import unittest

from sharedsandbox.experiments.scheduler_rich_profiles import candidate_requests, validate_profile


class RichProfileTests(unittest.TestCase):
    def record(self, execution_id, arrival, finished):
        return {'input': {'id': execution_id, 'task': 'task', 'purpose': 'candidate', 'code': 'import torch',
                          'arrival': arrival, 'timeout_seconds': 300, 'static': {'imports': ['torch']}},
                'observed': {'state': 'succeeded', 'admitted': arrival + 1, 'finished': finished,
                             'sampled_gpu_peak_mib': 100, 'sampled_rss_peak_kib': 2048}}

    def window(self, name, records):
        return {'name': name, 'started': 1000, 'gpu_count': 2, 'cpu_slots': 11, 'capacity': 8, 'records': records}

    def test_target_future_labels_never_enter_input(self):
        target = self.record('target', 30, 100)
        windows = [self.window('training', [self.record('old', 0, 20), target, self.record('future', 40, 50)])]
        requests = candidate_requests(windows, history_names=('training',))
        data = requests[1]['data']
        self.assertEqual([item['execution_id'] for item in data['completed_history']], ['old'])
        self.assertNotIn('observed', data['candidate'])
        original_key = requests[1]['key']
        target['observed']['state'] = 'failed'
        target['observed']['sampled_gpu_peak_mib'] = 900000
        self.assertEqual(candidate_requests(windows, history_names=('training',))[1]['key'], original_key)

    def test_full_code_is_not_truncated_and_holdout_is_not_history(self):
        target = self.record('target', 30, 100)
        target['input']['code'] = 'pass\n' * 4000
        windows = [self.window('holdout', [self.record('other', 0, 10), target])]
        data = candidate_requests(windows, history_names=('training',))[1]['data']
        self.assertEqual(data['candidate']['code'], target['input']['code'])
        self.assertEqual(data['completed_history'], [])

    def test_profile_validation_preserves_unknowns_and_rejects_false_precision(self):
        profile = {'frameworks': ['torch'], 'models': [], 'gpu_peak_mib': None, 'host_peak_mib': [100, 300],
                   'lease_seconds': [10, 100], 'cpu_threads': None,
                   'phases': [{'name': 'load', 'start': 0, 'end': 1, 'gpu_mib': None, 'host_mib': [100, 300]}],
                   'risks': ['Data shape is not available.'], 'confidence': 'low'}
        self.assertIsNone(validate_profile(profile)['gpu_peak_mib'])
        for invalid in ([float('nan'), 10], [100, 1], [True, 5]):
            changed = copy.deepcopy(profile)
            changed['gpu_peak_mib'] = invalid
            with self.assertRaises(ValueError):
                validate_profile(changed)
        changed = copy.deepcopy(profile)
        changed['phases'][0]['end'] = 1.1
        with self.assertRaises(ValueError):
            validate_profile(changed)
