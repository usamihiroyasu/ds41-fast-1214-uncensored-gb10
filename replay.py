"""Recalculate the four-device study from local records. No model or network required."""
import argparse
import json
import math
import statistics
from pathlib import Path
from power import integrate

RUNS = {('paired','TensorFold'): 9, ('paired','ds41-fast'): 9,
        ('interval','ds41-fast'): 121}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique(pairs):
    require(len(pairs) == len(dict(pairs)), 'duplicate JSON field')
    return dict(pairs)


def read_json(text):
    return json.loads(text, object_pairs_hook=unique, parse_constant=lambda v: require(False, v))


def read_rows(path):
    return [read_json(line) for line in path.read_text(encoding='utf-8').splitlines()]


def grade(row):
    # The one code answer was AST-checked at collection. Replay compares that
    # exact string. Never execute arbitrary text read from a dataset.
    if row['category'] == 'code':
        return row['answer'] == '[x * x for x in xs if x < 0]'
    expect = read_json(row['reference'])
    try:
        value = read_json(row['answer'])
    except ValueError:
        return False
    return json.dumps(value, sort_keys=True) == json.dumps(expect, sort_keys=True)


def group(rows):
    groups = {k: [] for k in RUNS}
    for row in rows:
        pair = row['experiment'], row['engine']
        require(pair in groups, 'unexpected arm')
        groups[pair].append(row)
    return groups


def compute(queries, observations):
    requests, telemetry = group(queries), group(observations)
    baseline = requests['paired', 'TensorFold']
    out = {}
    for key, size in RUNS.items():
        data = requests[key]
        require([z['ordinal'] for z in data] == list(range(1, size + 1)), 'incomplete order')
        require(len({z['question'] for z in data}) == size, 'duplicated request')
        require(data[0]['start_ms'] == 0, 'missing origin')
        for i, row in enumerate(data):
            require(grade(row) is row['passed'], 'grade mismatch')
            require(row['latency_ms'] > 0 and abs(row['end_ms'] - row['start_ms'] -
                                                  row['latency_ms']) < 3, 'bad clock')
            if i:
                prev = data[i-1]
                require(row['start_ms'] > prev['end_ms'], 'overlap')
                if key[0] == 'interval':
                    require(abs(row['start_ms']-prev['start_ms']-15000) < 1500, 'wrong cadence')
            if key[0] == 'paired':
                require(all(row[k] == baseline[i][k] for k in ('question','reference','category')),
                        'unmatched paired input')
        end = data[-1]['end_ms']
        if key[0] == 'interval':
            require(end >= 1800000, 'short interval run')
        latencies = sorted(x['latency_ms'] for x in data)
        peers = telemetry[key]
        require({r['rank'] for r in peers} == set(range(4)), 'missing or extra rank')
        energy = 0
        for rank in range(4):
            series = [(p['ms'], p['gpu_w']) for p in peers if p['rank'] == rank]
            energy += integrate(series, end)[0]
        out['/'.join(key)] = dict(requests=size, correct=sum(x['passed'] for x in data),
                                  request_s=sum(latencies)/1000, window_s=end/1000,
                                  p50_ms=statistics.median(latencies),
                                  p95_ms=latencies[math.ceil(.95*size)-1] if size >= 20 else None,
                                  estimated_device_j=energy, mean_device_w=1000*energy/end)
    a, b = out['paired/TensorFold'], out['paired/ds41-fast']
    out['paired_ratio_of_request_sums'] = a['request_s']/b['request_s']
    out['paired_reduction_percent'] = 100*(1-b['request_s']/a['request_s'])
    out['wrong_in_both'] = [x['category'] for x,y in zip(baseline, requests['paired','ds41-fast'])
                            if not x['passed'] and not y['passed']]
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('data', nargs='?', type=Path, default=Path(__file__).parent/'data')
    root = cli.parse_args().data
    print(json.dumps(compute(read_rows(root/'tp4-requests.jsonl'),
                             read_rows(root/'tp4-telemetry.jsonl')), indent=2))
