#!/usr/bin/env python3
"""Paired comparison of evaluation runs on the same episodes (read-only).

Usage: python tools/compare_runs.py BASELINE_DIR CANDIDATE_DIR [CANDIDATE_DIR ...]
Each argument is a result directory such as data/logs/eval_results/EXPERIMENT.
Prints SR / SPL / OSR / NE, the number of episodes gained and lost relative to
the baseline, and a two-sided exact sign test on the discordant episodes.
"""
import glob
import json
import math
import os
import sys


def load(directory):
    episodes = {}
    for path in sorted(glob.glob(os.path.join(directory, "stats_ep_ckpt_*_r*_w*.json"))):
        with open(path) as handle:
            episodes.update(json.load(handle))
    if not episodes:
        raise SystemExit("no per-episode results in {}".format(directory))
    return episodes


def sign_test(gained, lost):
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def describe(name, episodes, keys):
    n = len(keys)

    def mean(field, scale=100.0):
        return scale * sum(episodes[k][field] for k in keys) / n

    return "{:<46s} n={} SR={:.2f} SPL={:.2f} OSR={:.2f} NE={:.3f}".format(
        os.path.basename(os.path.normpath(name))[:46], n, mean("success"), mean("spl"),
        mean("oracle_success"), mean("distance_to_goal", 1.0))


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    base_dir, candidates = sys.argv[1], sys.argv[2:]
    base = load(base_dir)
    keys = sorted(base)
    print(describe(base_dir, base, keys))
    for directory in candidates:
        cand = load(directory)
        if sorted(cand) != keys:
            print("{}: episode ids differ from the baseline".format(directory))
            continue
        gained = sum(cand[k]["success"] > base[k]["success"] for k in keys)
        lost = sum(cand[k]["success"] < base[k]["success"] for k in keys)
        print("{} | +{} -{} net {:+d} p={:.3f}".format(
            describe(directory, cand, keys), gained, lost, gained - lost, sign_test(gained, lost)))


if __name__ == "__main__":
    main()
