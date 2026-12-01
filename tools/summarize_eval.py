#!/usr/bin/env python3
"""Summarise one evaluation result directory (read-only).

Usage: python tools/summarize_eval.py data/logs/eval_results/EXPERIMENT
Merges the per-rank episode files, checks for duplicates and prints the
standard VLN-CE metrics.  Episodes that used more than 500 low-level actions
are counted as failures in the "strict" numbers.
"""
import glob
import json
import os
import sys


def load_episodes(directory):
    episodes = {}
    for path in sorted(glob.glob(os.path.join(directory, "stats_ep_ckpt_*_r*_w*.json"))):
        with open(path) as handle:
            data = json.load(handle)
        overlap = episodes.keys() & data.keys()
        if overlap:
            raise SystemExit("duplicate episode ids in {}: {}".format(path, sorted(overlap)[:5]))
        episodes.update(data)
    if not episodes:
        raise SystemExit("no per-episode result files in {}".format(directory))
    return episodes


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    episodes = load_episodes(sys.argv[1])
    n = len(episodes)

    def mean(key, scale=1.0):
        return scale * sum(float(v[key]) for v in episodes.values()) / n

    over = [k for k, v in episodes.items() if v["steps_taken"] > 500]
    strict_sr = 100.0 * sum(v["success"] for v in episodes.values() if v["steps_taken"] <= 500) / n
    strict_spl = 100.0 * sum(v["spl"] for v in episodes.values() if v["steps_taken"] <= 500) / n
    print("episodes {}".format(n))
    print("TL {:.2f}  NE {:.2f}  OSR {:.2f}  SR {:.2f}  SPL {:.2f}  nDTW {:.2f}  sDTW {:.2f}".format(
        mean("path_length"), mean("distance_to_goal"), mean("oracle_success", 100.0),
        mean("success", 100.0), mean("spl", 100.0), mean("ndtw", 100.0), mean("sdtw", 100.0)))
    print("episodes over 500 low-level actions: {}  (strict SR {:.2f}, strict SPL {:.2f})".format(
        len(over), strict_sr, strict_spl))


if __name__ == "__main__":
    main()
