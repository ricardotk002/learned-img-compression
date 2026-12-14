import unittest
from .summarize_benchmarks import bd_rate


class BDRateTests(unittest.TestCase):
    def test_known_twenty_percent_saving(self):
        reference = [(0.1, 25), (0.2, 28), (0.4, 31), (0.8, 34)]
        candidate = [(rate*.8, quality) for rate, quality in reference]
        self.assertAlmostEqual(bd_rate(reference, candidate)['bd_rate_percent'], -20, places=10)

    def test_rejects_single_points_nonmonotonic_and_disjoint_curves(self):
        valid = [(0.1, 25), (0.2, 28), (0.4, 31), (0.8, 34)]
        for bad in ([valid[0]], [(rate, quality+20) for rate, quality in valid],
                    [(0.1, 25), (0.3, 28), (0.2, 31), (0.4, 34)]):
            with self.assertRaises(ValueError):
                bd_rate(valid, bad)
