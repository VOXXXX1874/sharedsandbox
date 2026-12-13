import unittest

from sharedsandbox.action_wire import ActionWire
from sharedsandbox.model_policy import response_schema


class WireTest(unittest.TestCase):
    def test_round_trip(self):
        observation = {'devices': [{'uuid': 'GPU-A'}], 'pending': [{'execution_id': 'original'}],
                       'telemetry': {'devices': {'GPU-A': {'uuid': 'GPU-A'}}}}
        for mode in ('alias', 'brief'):
            wire = ActionWire(observation, mode)
            view = wire.observation(observation)
            self.assertEqual(view['telemetry']['devices']['g0']['uuid'], 'g0')
            self.assertEqual(view['pending'][0]['execution_id'], 'p0')
            self.assertEqual(observation['pending'][0]['execution_id'], 'original')
            _, schema = wire.prepare('', response_schema())
            action = {'wait_seconds': 0, 'reason': 'fit'}
            for group, values in [('capacities', ['g0', 3]), ('admissions', ['p0', 'g0', 1024, 2048])]:
                keys = schema['properties'][group]['items']['required']
                action[group] = [dict(zip(keys, values))]
            decoded = wire.decode(action)
            self.assertEqual(decoded['capacities'], [{'gpu_uuid': 'GPU-A', 'capacity': 3}])
            self.assertEqual(decoded['admissions'], [{'execution_id': 'original', 'gpu_uuid': 'GPU-A',
                             'estimated_memory_mib': 1024, 'estimated_host_memory_mib': 2048}])
            with self.assertRaises(KeyError):
                ActionWire({**observation, 'pending': []}, mode).decode(action)
