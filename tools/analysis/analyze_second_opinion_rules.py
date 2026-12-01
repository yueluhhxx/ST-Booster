#!/usr/bin/env python3
"""Development-set study of STOP-deferral rules that use shadow checkpoints.

Inputs: a baseline trace (no deferral) and a trace where the primary policy
drives, every first STOP with margin < 3 is deferred once, and shadow
checkpoints only record their own STOP opinion.  With a single deferral the
trajectory equals the baseline until the first STOP decision, so any rule
"defer iff c(label-free features at that decision)" is synthesised exactly.
Ground truth appears only in the recorded outcomes used to score the rules.
Usage: python tools/analysis/analyze_second_opinion_rules.py NAME=BASE_TRACE,SHADOW_TRACE [NAME=...]
"""
import glob
import json
import sys

import numpy as np


def load(directory):
    episodes = {}
    for path in glob.glob(directory + '/diag_r*_w*.jsonl'):
        for line in open(path):
            row = json.loads(line)
            episodes[row['ep_id']] = row
    return episodes


def main():
    datasets = {}
    for spec in sys.argv[1:]:
        name, paths = spec.split('=')
        base_dir, shadow_dir = paths.split(',')
        base, shadow = load(base_dir), load(shadow_dir)
        assert sorted(base) == sorted(shadow), name
        rows = {}
        for key, episode in shadow.items():
            steps = episode['steps']
            index = [i for i, s in enumerate(steps) if s.get('vetoed')]
            if not index:
                continue
            s = steps[index[0]]
            rows[key] = {
                'mA': s['m_margin'][0], 'mS': s['m_margin'][1:],
                'pA': s['m_stop_prob'][0], 'pS': s['m_stop_prob'][1:],
                'votes': sum(int(a == 0) for a in s['m_argmax']),
                'a': episode['metric'], 'b': base[key]['metric'],
            }
        datasets[name] = (len(base), rows, base, shadow)
        print('{}: episodes {} deferred-in-recording {} | base SR {:.2f} SPL {:.2f} | recorded(m<3) SR {:.2f} SPL {:.2f}'.format(
            name, len(base), len(rows),
            100 * np.mean([e['metric']['success'] for e in base.values()]),
            100 * np.mean([e['metric']['spl'] for e in base.values()]),
            100 * np.mean([e['metric']['success'] for e in shadow.values()]),
            100 * np.mean([e['metric']['spl'] for e in shadow.values()])))

    def evaluate(label, cond):
        cells = []
        tot_net = tot_spl = tot_n = 0
        for name, (n, rows, _, _) in datasets.items():
            sel = [r for r in rows.values() if cond(r)]
            gain = sum(r['a']['success'] > r['b']['success'] for r in sel)
            loss = sum(r['a']['success'] < r['b']['success'] for r in sel)
            dspl = sum(r['a']['spl'] - r['b']['spl'] for r in sel)
            cells.append('n={:4d} +{:3d} -{:3d} dSR{:+5.2f} dSPL{:+5.2f}'.format(
                len(sel), gain, loss, 100 * (gain - loss) / n, 100 * dspl / n))
            tot_net += gain - loss
            tot_spl += dspl
            tot_n += n
        print('{:<34s} {} | pooled dSR{:+5.2f} dSPL{:+5.2f}'.format(
            label, '   '.join(cells), 100 * tot_net / tot_n, 100 * tot_spl / tot_n))

    print('--- primary margin only')
    for m in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        evaluate('A margin < {:.2f}'.format(m), lambda r, m=m: r['mA'] < m)
    print('--- mean margin of primary and shadows')
    for m in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        evaluate('mean(A,B,C,D) margin < {:.2f}'.format(m),
                 lambda r, m=m: (r['mA'] + sum(r['mS'])) / (1 + len(r['mS'])) < m)
    for m in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        evaluate('mean(A,B) margin < {:.2f}'.format(m), lambda r, m=m: (r['mA'] + r['mS'][0]) / 2 < m)
    print('--- votes: defer when at most k of 4 models pick STOP')
    for k in (1, 2, 3):
        evaluate('STOP votes <= {}'.format(k), lambda r, k=k: r['votes'] <= k)
    print('--- combinations')
    for m in (0.25, 0.5):
        evaluate('A<{:.2f} or votes<=2'.format(m), lambda r, m=m: r['mA'] < m or r['votes'] <= 2)
        evaluate('A<{:.2f} and votes<=3'.format(m), lambda r, m=m: r['mA'] < m and r['votes'] <= 3)
        evaluate('A<{:.2f} and min shadow<{:.2f}'.format(m, 1.0), lambda r, m=m: r['mA'] < m and min(r['mS']) < 1.0)
    for m in (0.5, 1.0, 1.5):
        evaluate('B margin < {:.2f}'.format(m), lambda r, m=m: r['mS'][0] < m)
        evaluate('min shadow margin < {:.2f}'.format(m), lambda r, m=m: min(r['mS']) < m)

    print('--- stop-node choice in the recorded runs (node-level SR)')
    for name, (n, _, _, shadow) in datasets.items():
        results = {}
        for label, score in (
            ('p_A (actual rule)', lambda s: s['m_stop_prob'][0]),
            ('mean p over 4 models', lambda s: float(np.mean(s['m_stop_prob']))),
            ('mean p of A and B', lambda s: (s['m_stop_prob'][0] + s['m_stop_prob'][1]) / 2),
            ('geo-mean over 4', lambda s: float(np.exp(np.mean(np.log(np.maximum(s['m_stop_prob'], 1e-12)))))),
            ('max over 4', lambda s: float(np.max(s['m_stop_prob']))),
            ('mean margin over 4', lambda s: float(np.mean(s['m_margin'])) if np.all(np.isfinite(s['m_margin'])) else -1e9),
        ):
            ok = 0
            for episode in shadow.values():
                chosen = max(episode['steps'], key=score)
                ok += chosen['gt_dist'] <= 3.0
            results[label] = 100 * ok / n
        actual = 100 * np.mean([e['metric']['success'] for e in shadow.values()])
        print('  {} (real SR {:.2f}): '.format(name, actual) + '; '.join('{} {:.2f}'.format(k, v) for k, v in results.items()))


if __name__ == '__main__':
    main()
