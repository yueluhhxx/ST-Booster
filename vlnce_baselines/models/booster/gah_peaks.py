"""Select reachable, distinct peaks from an egocentric GAH prediction.

The caller supplies only the model's local heatmap logits.  Coordinates use
the same row/column convention as ``GlocalTextPathNavCMT``: the current pose
is the center pixel and a pixel is ``map_resolution`` metres wide.  An empty
valid mask means that GAH should contribute no waypoint prior for that item.
"""

from typing import Tuple

import numpy as np


def select_reachable_gah_peaks(
    logit_maps: np.ndarray,
    *,
    top_k: int = 3,
    map_resolution: float = 0.2,
    min_radius_m: float = 0.25,
    max_radius_m: float = 3.0,
    min_separation_m: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(coordinates, scores, valid)`` for ``[B, H, W]`` logits.

    ``coordinates`` has shape ``[B, top_k, 2]`` in row/column order and
    contains the center pixel in unused slots.  ``scores`` contains the raw
    finite logits for valid slots and ``-inf`` otherwise.  ``valid`` marks
    slots that should be converted into GAH waypoint guidance.

    Nearby lower-ranked peaks are suppressed first.  If this leaves fewer
    than ``top_k`` and more finite reachable pixels exist, the separation
    restriction is relaxed to fill the remaining slots.  Ties are broken in
    row-major order, making the result deterministic across runs.
    """
    maps = np.asarray(logit_maps)
    if maps.ndim != 3 or maps.shape[1] != maps.shape[2] or maps.shape[1] % 2 != 1:
        raise ValueError("logit_maps must be [batch, odd_square_height, width]")
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    parameters = (map_resolution, min_radius_m, max_radius_m, min_separation_m)
    if not all(np.isfinite(float(value)) for value in parameters):
        raise ValueError("map geometry must be finite")
    if map_resolution <= 0 or min_radius_m < 0 or max_radius_m <= min_radius_m:
        raise ValueError("invalid GAH reachability radius")
    if min_separation_m < 0:
        raise ValueError("min_separation_m must be nonnegative")

    batch, size, _ = maps.shape
    center = (size - 1) // 2
    rows, cols = np.indices((size, size))
    radius_sq = ((rows - center) ** 2 + (cols - center) ** 2) * map_resolution ** 2
    reachable = (radius_sq >= min_radius_m ** 2) & (radius_sq <= max_radius_m ** 2)
    coordinates = np.full((batch, top_k, 2), center, dtype=np.int64)
    scores = np.full((batch, top_k), -np.inf, dtype=np.float64)
    valid = np.zeros((batch, top_k), dtype=np.bool_)
    separation_sq = (min_separation_m / map_resolution) ** 2

    for batch_index, heatmap in enumerate(maps):
        candidate_indices = np.flatnonzero(reachable & np.isfinite(heatmap))
        if candidate_indices.size == 0:
            continue
        candidate_scores = heatmap.flat[candidate_indices]
        # The second key is the flattened pixel index, so equal scores have
        # a stable row-major order independent of NumPy's default sort kind.
        ordering = np.lexsort((candidate_indices, -candidate_scores))
        ordered_indices = candidate_indices[ordering]
        selected = []
        selected_set = set()
        for index in ordered_indices:
            row, col = divmod(int(index), size)
            if all(
                (row - previous_row) ** 2 + (col - previous_col) ** 2
                >= separation_sq
                for previous_row, previous_col in selected
            ):
                selected.append((row, col))
                selected_set.add(int(index))
                if len(selected) == top_k:
                    break
        if len(selected) < top_k:
            for index in ordered_indices:
                if int(index) in selected_set:
                    continue
                selected.append(divmod(int(index), size))
                if len(selected) == top_k:
                    break
        for slot, (row, col) in enumerate(selected):
            coordinates[batch_index, slot] = (row, col)
            scores[batch_index, slot] = float(heatmap[row, col])
            valid[batch_index, slot] = True
    return coordinates, scores, valid
