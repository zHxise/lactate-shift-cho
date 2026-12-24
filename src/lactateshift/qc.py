"""Quality control of a lactate series.

A single very low point near the end of the series (for example 3.2, 0.7,
4.3) can create a false shift, because the moving average does not compensate
for it at the edge. This function only flags those points for review; the
detector is not modified.

Developed by Arturo Rodriguez.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = ["isolated_low_points"]


def isolated_low_points(
    days: Sequence[float],
    values: Sequence[float],
    *,
    factor: float = 0.5,
    min_rel: float = 0.2,
) -> list[float]:
    """Days with a suspiciously low measurement.

    A point is flagged if it meets all three conditions:

    1. it is below both of its measured neighbours;
    2. it is worth less than ``factor`` times the mean of those neighbours;
    3. the mean of the neighbours exceeds ``min_rel`` times the maximum of the
       series (to ignore noise near zero).

    NaNs are ignored: the neighbours are the previous and next measurements.
    """
    d = np.asarray(days, dtype=float)
    v = np.asarray(values, dtype=float)
    orden = np.argsort(d)
    d, v = d[orden], v[orden]
    medido = np.isfinite(v)
    d, v = d[medido], v[medido]
    if len(v) < 3:
        return []
    vmax = float(np.max(v))
    fuera = []
    for i in range(1, len(v) - 1):
        a, b, x = v[i - 1], v[i + 1], v[i]
        promedio = (a + b) / 2
        if x < min(a, b) and x < factor * promedio and promedio > min_rel * vmax:
            fuera.append(float(d[i]))
    return fuera
