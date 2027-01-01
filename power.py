"""Integrate four timestamped device power series on one common time axis."""
import json
from math import isfinite
from pathlib import Path
import sys
from metrics import require, number, aggregate

MAX_GAP_MS = 2000
MAX_ALIGNMENT_ERROR_MS = 100


def integrate(series, end):
    require(len(series) >= 3 and number(end, 1), 'short trace')
    require(all(type(t) in (float, int) and isfinite(t) and number(w, 0.001)
                for t,w in series), 'invalid sample')
    require(series[0][0] <= 0 and series[-1][0] >= end, 'partial coverage')
    joules, gaps = 0.0, []
    for (t,a),(u,b) in zip(series,series[1:]):
        require(t < u, 'clock moved backwards or duplicate sample')
        left, right = max(t,0), min(end,u)
        if left >= right:
            continue
        require(u-t <= MAX_GAP_MS, 'power trace gap')
        gaps.append(u-t)
        mean = a + (b-a)*((left-t)+(right-t))/(2*(u-t))
        joules += mean*(right-left)/1000
    require(len(gaps) >= 2 and number(joules, 0.001), 'too few in-window segments')
    return joules, max(gaps)


def summarize(doc):
    totals = aggregate(doc)
    model = None
    for run in doc['runs']:
        row = totals[run['engine']]
        require(run.get('power_scope')=='device_telemetry','power scope')
        require(isinstance(run['sensor'],str) and run['sensor'].strip(), 'unknown sensor')
        if model is not None:
            require(model == run['sensor'],'different power sensors')
        model = run['sensor']
        values = []
        for rank in run['ranks']:
            require(number(rank['clock_error_ms']) and
                    rank['clock_error_ms'] <= MAX_ALIGNMENT_ERROR_MS, 'clock alignment')
            values.append(integrate(rank['power_trace'],run['elapsed_ms']))
        total = sum(v for v,_ in values)
        row.update(device_j_estimate=total, mean_sum_device_w=1000*total/run['elapsed_ms'],
                   device_j_per_correct=total/row['correct'] if row['correct'] else None,
                   max_sample_gap_ms=max(g for _,g in values))
    totals['sensor'] = model
    totals['power_scope'] = 'device_telemetry'
    return totals


if __name__ == '__main__':
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_bytes())),indent=2,allow_nan=False))
