import unittest
from pathlib import Path
import replay


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path(__file__).parent/'data'
        cls.a = replay.read_rows(data/'tp4-requests.jsonl')
        cls.b = replay.read_rows(data/'tp4-telemetry.jsonl')

    def reject(self, a, b):
        with self.assertRaises(ValueError):
            replay.compute(a, b)

    def test_measurements(self):
        z = replay.compute(self.a, self.b)
        self.assertEqual(z['wrong_in_both'], ['ja'])
        self.assertAlmostEqual(z['paired_ratio_of_request_sums'], 1.28151049, places=6)
        self.assertAlmostEqual(z['paired/TensorFold']['estimated_device_j'], 824.59334, places=4)
        self.assertAlmostEqual(z['paired/ds41-fast']['estimated_device_j'], 748.477, places=3)
        self.assertEqual(z['interval/ds41-fast']['correct'], 121)
        self.assertIsNone(z['paired/TensorFold']['p95_ms'])

    def test_missing_answer(self):
        self.reject(self.a[:-1], self.b)

    def test_changed_question(self):
        self.reject([dict(self.a[0], question='changed')] + self.a[1:], self.b)

    def test_repeat(self):
        self.reject(self.a[:-1] + [self.a[-2]], self.b)

    def test_unjustified_pass(self):
        self.reject([dict(self.a[0], answer='22')] + self.a[1:], self.b)

    def test_invalid_score(self):
        self.reject([dict(self.a[0], passed=1)] + self.a[1:], self.b)

    def test_telemetry_gap(self):
        self.reject(self.a, [r for r in self.b if not (r['rank']==2 and 10 < r['ms'] < 4500)])

    def test_missing_device(self):
        self.reject(self.a, [r for r in self.b if r['rank'] != 2])

    def test_overlap(self):
        self.reject(self.a[:1] + [dict(self.a[1],start_ms=1,end_ms=1+self.a[1]['latency_ms'])] + self.a[2:], self.b)
