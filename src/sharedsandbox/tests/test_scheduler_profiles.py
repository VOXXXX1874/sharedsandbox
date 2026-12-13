import unittest

from sharedsandbox.experiments.scheduler_profiles import resource_curve


class ResourceCurveTests(unittest.TestCase):
    def test_bins_use_lease_clock_and_do_not_fabricate_missing_gpu_samples(self):
        curve = resource_curve(100, 140, [(99, 900), (100, 10), (109, 30), (110, 40), (139, 50), (140, 999)],
                               [(105, 500), (115, 1000)])
        self.assertEqual(curve['lease_seconds'], 40)
        self.assertEqual(curve['bins'][0]['host_mib'], 20)
        self.assertEqual(curve['bins'][1]['host_mib'], 40)
        self.assertEqual(curve['bins'][0]['gpu_mib'], 500)
        self.assertIsNone(curve['bins'][2]['gpu_mib'])
        self.assertEqual(curve['bins'][2]['gpu_samples'], 0)
        self.assertEqual(curve['bins'][3]['host_mib'], 50)

    def test_unleased_or_nonpositive_duration_has_no_curve(self):
        for admitted, finished in ((None, 10), (10, None), (10, 10), (20, 10)):
            self.assertIsNone(resource_curve(admitted, finished, [], []))
