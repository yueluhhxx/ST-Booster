"""Geometry for turning a GAH image peak into a clockwise waypoint bearing.

The GAH image uses row-major layout: a flattened location is
``row * map_size + col``.  Navigation writes physical ``(x, y)`` to
``(col, row)`` before flattening, so the inverse must read column as x and
row as y.  This module accepts model predictions only; it has no goal or
reference-path input.
"""

import math

import numpy as np


def rowcol_to_polar(rowcol, map_size, resolution):
    """Convert ``[B, K, (row, col)]`` indices to ``(clockwise angle, range)``.

    Forward is angle zero, right is pi/2.  The center pixel has range zero
    and a harmless zero bearing.  The result uses float64 to match the
    existing NumPy conversion in the navigation model.
    """
    positions = np.asarray(rowcol)
    if positions.ndim != 3 or positions.shape[-1] != 2:
        raise ValueError("rowcol must have shape [batch, peaks, 2]")
    if not isinstance(map_size, int) or map_size < 1:
        raise ValueError("map_size must be a positive integer")
    if not math.isfinite(float(resolution)) or resolution <= 0:
        raise ValueError("resolution must be finite and positive")
    if not np.all(np.isfinite(positions)):
        raise ValueError("rowcol must contain finite coordinates")

    center = (map_size - 1) // 2
    rel_y = (positions[..., 0].astype(np.float64) - center) * resolution
    rel_x = (positions[..., 1].astype(np.float64) - center) * resolution
    angle = np.mod(np.arctan2(rel_x, -rel_y), 2.0 * math.pi)
    distance = np.hypot(rel_x, rel_y)
    angle = np.where(distance > 0, angle, 0.0)
    return np.stack((angle, distance), axis=-1)
