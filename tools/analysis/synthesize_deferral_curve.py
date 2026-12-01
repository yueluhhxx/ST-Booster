#!/usr/bin/env python3
"""Exact offline synthesis of the single-deferral STOP rule for thresholds
below the recorded one, from a baseline run and a recorded deferral run.

With at most one deferral per episode the trajectory is identical to the
baseline until the first STOP decision, so for a threshold m <= m_recorded an
episode equals the recorded deferral run if its first STOP margin is < m and
the baseline run otherwise.  Usage: python tools/analysis/synthesize_deferral_curve.py BASE_TRACE DEFERRAL_TRACE
"""
import glob, json, sys
def load(d):
    eps = {}
    for p in glob.glob(d + '/diag_r*_w*.jsonl'):
        for l in open(p):
            r = json.loads(l); eps[r['ep_id']] = r
    return eps
base, veto = load(sys.argv[1]), load(sys.argv[2])
assert sorted(base) == sorted(veto)
n = len(base)
mu = {}
for k, e in veto.items():
    v = [s for s in e['steps'] if s.get('vetoed')]
    if v:
        mu[k] = v[0]['stop_margin']
        b = base[k]['steps']
        assert abs(b[-1]['stop_margin'] - mu[k]) < 2e-2 and len(b) == e['steps'].index(v[0]) + 1, k
print('episodes', n, 'with recorded deferral', len(mu))
print('%8s %6s %8s %8s %8s %8s %6s %6s' % ('m', 'defer', 'SR', 'SPL', 'OSR', 'steps', 'gain', 'loss'))
for m in (-9, 0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0):
    sr = spl = osr = steps = 0.0; g = l = d = 0
    for k in base:
        use = k in mu and mu[k] < m
        e = (veto if use else base)[k]['metric']
        sr += e['success']; spl += e['spl']; osr += e['oracle_success']; steps += e['steps_taken']
        if use:
            d += 1
            g += e['success'] > base[k]['metric']['success']; l += e['success'] < base[k]['metric']['success']
    print('%8.3f %6d %8.2f %8.2f %8.2f %8.1f %6d %6d' % (m, d, 100*sr/n, 100*spl/n, 100*osr/n, steps/n, g, l))
