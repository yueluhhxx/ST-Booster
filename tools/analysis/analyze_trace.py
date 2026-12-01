#!/usr/bin/env python3
"""Offline, analysis-only study of recorded evaluation traces.

The traces contain simulator ground truth (distance to goal per visited
node).  This script is for understanding failure modes on a development
split; none of it runs inside the policy.
Usage: python tools/analysis/analyze_trace.py TRACE_DIR  (TRACE_DIR = the ST_DIAG_DIR of a development-split run)
"""
import glob
import json
import sys
from collections import Counter, defaultdict


def load(directory):
    episodes = {}
    for path in sorted(glob.glob(directory + "/diag_r*_w*.jsonl")):
        for line in open(path):
            row = json.loads(line)
            episodes[row["ep_id"]] = row
    return episodes


def main():
    episodes = load(sys.argv[1])
    n = len(episodes)
    print("episodes", n)
    reasons = Counter()
    succ_by_reason = defaultdict(list)
    moved_back = []
    node_ok = agree = 0
    for ep in episodes.values():
        steps = ep["steps"]
        last = steps[-1]
        reason = last.get("stop_reason", "unknown")
        reasons[reason] += 1
        succ_by_reason[reason].append(ep["metric"]["success"])
        dist = {s["vp"]: s["gt_dist"] for s in steps}
        stop_vp = last.get("stop_vp")
        if stop_vp is not None:
            pred = dist[stop_vp] <= 3.0
            node_ok += pred
            agree += (pred == bool(ep["metric"]["success"]))
            if stop_vp != last["vp"]:
                moved_back.append((dist[stop_vp] <= 3.0, dist[last["vp"]] <= 3.0, ep["metric"]["success"]))
    print("termination reasons:", dict(reasons))
    for reason, values in succ_by_reason.items():
        print("  {:8s} n={:4d} SR={:.3f}".format(reason, len(values), sum(values) / len(values)))
    print("node-level success approx: {:.4f}; agreement with real success {:.4f}".format(node_ok / n, agree / n))
    print("stop node != current node: {} episodes; node-ok at chosen {} ; node-ok if stayed {} ; real success {}".format(
        len(moved_back), sum(x[0] for x in moved_back), sum(x[1] for x in moved_back), sum(x[2] for x in moved_back)))

    # oracle bounds (analysis only)
    best_visited = sum(min(s["gt_dist"] for s in ep["steps"]) <= 3.0 for ep in episodes.values()) / n
    print("upper bound: stop at best visited node -> {:.4f}".format(best_visited))

    # steps distribution
    lengths = Counter(len(ep["steps"]) for ep in episodes.values())
    print("planning steps histogram:", dict(sorted(lengths.items())))

    # where do failures end up
    fail = [ep for ep in episodes.values() if not ep["metric"]["success"]]
    passed_goal = sum(min(s["gt_dist"] for s in ep["steps"]) <= 3.0 for ep in fail)
    never_close = sum(min(s["gt_dist"] for s in ep["steps"]) > 3.0 for ep in fail)
    print("failures: {} ; visited a node within 3m: {} ; never within 3m: {}".format(len(fail), passed_goal, never_close))
    # among failures that visited success zone: stopped too early (before reaching) or too late (after)?
    early = late = 0
    for ep in fail:
        steps = ep["steps"]
        dists = [s["gt_dist"] for s in steps]
        if min(dists) > 3.0:
            continue
        stop_vp = steps[-1].get("stop_vp")
        index = [s["vp"] for s in steps].index(stop_vp)
        first_ok = next(i for i, d in enumerate(dists) if d <= 3.0)
        if index < first_ok:
            early += 1
        else:
            late += 1
    print("  of those: stop node before first in-zone node {} ; after {}".format(early, late))

    # final distance of failures at stop node
    bins = Counter()
    for ep in fail:
        d = ep["metric"]["distance_to_goal"]
        bins["3-4" if d <= 4 else "4-6" if d <= 6 else "6-10" if d <= 10 else ">10"] += 1
    print("failure final-distance bins:", dict(bins))

    # ---- counterfactual stop rules on the recorded trajectories ----------
    def simulate(tau, min_steps, select):
        ok = 0
        for ep in episodes.values():
            steps = ep["steps"]
            end = len(steps) - 1
            for t, s in enumerate(steps):
                if s["argmax"] == 0 or (t + 1 >= min_steps and s["stop_margin"] >= tau):
                    end = t
                    break
            hist = steps[: end + 1]
            if select == "maxprob":
                chosen = max(hist, key=lambda s: s["stop_prob"])
            elif select == "current":
                chosen = hist[-1]
            elif select == "maxmargin":
                chosen = max(hist, key=lambda s: s["stop_margin"])
            ok += chosen["gt_dist"] <= 3.0
        return ok / n

    print("counterfactual (node-level) SR; only tau <= recorded tau is exact:")
    for select in ("maxprob", "current", "maxmargin"):
        line = []
        for tau in (-0.3, -0.5, -0.8, -1.2, -2.0):
            line.append("tau{:+.1f}:{:.4f}".format(tau, simulate(tau, 3, select)))
        print("  select={:9s} {}".format(select, "  ".join(line)))


if __name__ == "__main__":
    main()
