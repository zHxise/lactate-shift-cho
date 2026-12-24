"""Synthetic cultures with a known shift day.

They serve to try the package and run the tests without the case-study
dataset, which cannot be redistributed. They do not reproduce the shape of a
real culture (here the drop is sharper than the rise); they only serve to
check the detector.

Developed by Arturo Rodriguez.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["make_culture", "make_synthetic_cultures"]


def make_culture(
    shift_day: float | None,
    duration: int = 15,
    *,
    peak: float = 1.0,
    rise_rate: float = 0.25,
    fall_rate: float = 0.30,
    rebound_day: float | None = None,
    noise: float = 0.02,
    missing_frac: float = 0.0,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Generate a synthetic culture.

    Parameters
    ----------
    shift_day:
        Day on which the series changes from rising to falling. ``None`` produces a
        monotonically increasing series (a culture that never shifts).
    rebound_day:
        If given, the series rises again from that day (late rebound).
    missing_frac:
        Fraction of days removed, to simulate incomplete sampling.
    """
    rng = rng or np.random.default_rng(0)
    days = np.arange(1, duration + 1, dtype=float)
    v = np.empty_like(days)

    for k, t in enumerate(days):
        if shift_day is None:
            v[k] = peak * (1 - np.exp(-rise_rate * t))
        elif t <= shift_day:
            v[k] = peak * (1 - np.exp(-rise_rate * t))
        else:
            base = peak * (1 - np.exp(-rise_rate * shift_day))
            v[k] = base * np.exp(-fall_rate * (t - shift_day))
        if rebound_day is not None and t > rebound_day:
            v[k] += peak * 1.3 * (1 - np.exp(-0.4 * (t - rebound_day)))

    v = v + rng.normal(0, noise * peak, size=v.shape)
    v = np.clip(v, 0, None)

    df = pd.DataFrame({"day": days, "lactate": v})
    if missing_frac > 0:
        keep = rng.random(len(df)) >= missing_frac
        keep[0] = keep[-1] = True  # keep the end points
        df = df[keep]
    return df.reset_index(drop=True)


def make_synthetic_cultures(
    n: int = 40,
    *,
    seed: int = 0,
    rebound_frac: float = 0.25,
    never_shift_frac: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate ``n`` synthetic cultures.

    Returns
    -------
    (series, truth)
        ``series`` in long format with columns ``culture``, ``day``, ``lactate``.
        ``truth`` with the true shift day per culture (``NaN`` if there is none),
        to compare against what the model detects.
    """
    rng = np.random.default_rng(seed)
    partes, verdad = [], []
    for i in range(n):
        cid = f"S{i+1:03d}"
        duration = int(rng.integers(12, 19))
        if rng.random() < never_shift_frac:
            sd = None
        else:
            sd = float(rng.integers(5, min(11, duration - 3)))
        reb = None
        if sd is not None and rng.random() < rebound_frac:
            reb = float(min(sd + rng.integers(4, 7), duration - 2))
        df = make_culture(
            sd, duration, rebound_day=reb,
            peak=float(rng.uniform(0.5, 1.5)),
            rise_rate=float(rng.uniform(0.18, 0.35)),
            fall_rate=float(rng.uniform(0.20, 0.45)),
            noise=float(rng.uniform(0.01, 0.04)),
            missing_frac=float(rng.uniform(0, 0.15)),
            rng=rng,
        )
        df.insert(0, "culture", cid)
        partes.append(df)
        verdad.append({"culture": cid, "shift_day_real": np.nan if sd is None else sd,
                       "rebound_day": reb, "duration": duration})
    return pd.concat(partes, ignore_index=True), pd.DataFrame(verdad).set_index("culture")
