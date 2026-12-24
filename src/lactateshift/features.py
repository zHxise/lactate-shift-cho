"""Predictor variables from an early window.

No variable depends on data after the last day of the window or on other
series. Missing values are left as NaN; imputation is done in the modelling
pipeline, inside each fold.

Developed by Arturo Rodriguez.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

__all__ = ["slope", "early_window_features"]


def slope(days: Sequence[float], values: Sequence[float]) -> float:
    """Least-squares slope. NaN if there are fewer than two points."""
    d = np.asarray(days, dtype=float)
    v = np.asarray(values, dtype=float)
    m = np.isfinite(d) & np.isfinite(v)
    if m.sum() < 2:
        return float("nan")
    return float(np.polyfit(d[m], v[m], 1)[0])


def _causal_window(
    g: pd.DataFrame, day_col: str, window: int, value_cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Days 1..window on a complete grid, filled only from the previous day
    (ffill). Returns the filled table and the mask of what was measured before
    filling.
    """
    w = g[g[day_col] <= window]
    if w[day_col].duplicated().any():
        raise ValueError("there are repeated days within one series")
    w = w.set_index(day_col).reindex(np.arange(1, window + 1))
    medido = w[value_cols].notna()
    w[value_cols] = w[value_cols].ffill()
    return w, medido


def early_window_features(
    data: pd.DataFrame,
    *,
    id_col: str,
    day_col: str,
    value_cols: Sequence[str],
    window: int = 4,
    ratios: Sequence[tuple[str, str]] = (),
    static_cols: Sequence[str] = (),
) -> pd.DataFrame:
    """Build one row of variables per series from its first days.

    For each column in ``value_cols`` it generates four variables:

    ``<col>_last``
        Last value within the window (if the last day is missing, that of the most
        recent measured day).
    ``<col>_slope``
        Least-squares slope, using measured days only.
    ``<col>_mean``
        Mean of the measured days.
    ``<col>_n``
        Number of measured days (not counting filled ones).

    ``ratios``: pairs ``(numerator, denominator)``; adds the ratio at the close
    of the window.

    ``static_cols``: columns that are constant within each series and known from
    the start (for example the scale). Their first value is taken.
    """
    value_cols = list(value_cols)
    filas = []
    for key, g in data.groupby(id_col, sort=True):
        g = g.sort_values(day_col)
        w, medido = _causal_window(g, day_col, window, value_cols)
        days = w.index.to_numpy(dtype=float)
        f: dict[str, float] = {}

        for col in value_cols:
            x = w[col].to_numpy(dtype=float)
            m = medido[col].to_numpy()
            x_med = np.where(m, x, np.nan)
            f[f"{col}_last"] = x[-1]
            f[f"{col}_slope"] = slope(days, x_med)
            f[f"{col}_mean"] = float(np.nanmean(x_med)) if m.any() else np.nan
            f[f"{col}_n"] = int(m.sum())

        for num, den in ratios:
            a, b = w[num].to_numpy(dtype=float)[-1], w[den].to_numpy(dtype=float)[-1]
            f[f"{num}_over_{den}"] = a / b if np.isfinite(b) and abs(b) > 1e-12 else np.nan

        for col in static_cols:
            f[col] = g[col].iloc[0]

        f[id_col] = key
        filas.append(f)

    return pd.DataFrame(filas).set_index(id_col).sort_index()
