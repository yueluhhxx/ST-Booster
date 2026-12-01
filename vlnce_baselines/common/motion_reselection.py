"""Planner-only helpers for optional, motion-aware ghost re-selection.

These helpers deliberately have no simulator dependency.  In particular,
candidate ranking never uses the goal, geodesic distances, or reference path.
"""

import math


def ranked_ghost_attempts(selected_index, viewpoint_ids, logits):
    """Return the selected ghost and at most one legal planner-ranked retry."""
    selected_index = int(selected_index)
    if selected_index <= 0 or selected_index >= len(viewpoint_ids):
        raise ValueError("selected action is not a ghost candidate")
    selected = viewpoint_ids[selected_index]
    if selected is None or not str(selected).startswith("g"):
        raise ValueError("selected action is not a ghost candidate")
    if len(viewpoint_ids) != len(logits):
        raise ValueError("viewpoint and logit lengths differ")

    alternatives = []
    for index, (viewpoint, logit) in enumerate(zip(viewpoint_ids, logits)):
        if index == selected_index or viewpoint is None:
            continue
        if not str(viewpoint).startswith("g"):
            continue
        score = float(logit)
        if math.isfinite(score):
            alternatives.append((-score, index))
    alternatives.sort()
    return [selected_index] + [entry[1] for entry in alternatives[:1]]


def commit_attempts(graphs, result, consume_ghost=True):
    """Apply only executed attempts to every map and return the actual anchor.

    ``graphs`` includes the navigation graph and, when enabled, the GAH graph.
    The environment reports a front only after physically reaching it or
    teleporting there.  Reject inconsistent results before changing either map.
    """
    anchor = result.get("last_front_vp")
    if anchor is None:
        raise ValueError("environment did not report an execution anchor")
    anchor = str(anchor)
    attempted = list(dict.fromkeys(result.get("attempted_ghosts", ())))
    if not attempted:
        raise ValueError("environment reported no attempted ghosts")
    for graph in graphs:
        if anchor not in graph.node_pos:
            raise ValueError("environment reported an unknown execution anchor")
        if any(ghost not in graph.ghost_pos for ghost in attempted):
            raise ValueError("environment and graph disagree on attempted ghosts")
    if consume_ghost:
        for graph in graphs:
            for ghost in attempted:
                graph.delete_ghost(ghost)
    return anchor
