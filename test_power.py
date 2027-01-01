"""Analytic fixtures only. These numbers do not describe any device."""
import unittest
from power import integrate, summarize
from test_metrics import sample


def example():
    data = sample()
    for run in data['runs']:
        run.update(power_scope='device_telemetry',sensor='fixture')
        for r in run['ranks']:
            r.update(clock_error_ms=0,power_trace=[[t,10+r['rank']]for t in range(0,4001,1000)])
    return data


class Power(unittest.TestCase):
    def test_trapezoid_clipped(self):
        self.assertEqual(integrate([[-500,5],[1000,20],[2500,35]],2000),(40,1500))
    def test_four(self):
        row=summarize(example())['TensorFold']
        self.assertEqual((row['device_j_estimate'],row['device_j_per_correct'],row['mean_sum_device_w']),
                         (184,184,46))
    def test_no_success(self):
        d=example()
        d['runs'][1]['events'][0]['correct']=False
        self.assertIsNone(summarize(d)['ds41-fast']['device_j_per_correct'])
    def test_reject(self):
        for series in [[[1,10],[1000,10],[4000,10]],[[0,10],[1000,10],[4000,10]],
                       [[0,1],[0,1],[2000,2],[4000,3]],[[0,1],[2000,1],[3999,2]],
                       [[0,1],[1000,float('nan')],[3000,1],[4000,1]]]:
            with self.assertRaises(ValueError):
                integrate(series,4000)
        for k,v in [('sensor','mismatch'),('power_scope','mains')]:
            x=example()
            x['runs'][1][k]=v
            self.assertRaises(ValueError,summarize,x)
        x=example()
        x['runs'][0]['ranks'][3]['clock_error_ms']=101
        self.assertRaises(ValueError,summarize,x)
