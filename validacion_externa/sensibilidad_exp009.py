"""EXPLORATORY (written after seeing the primary result; see RESULTADO_externa_v2.md).

The protocol forbids extrapolating the daily grid. EXP009 has its first lactate
measurement at 24.5 h (the value at t=0 is NaN), so day 1 (24 h) fell outside the
sampled range and both reactors were excluded for "fewer than 6 days", although
they have plenty of data. Here EXACTLY the main analysis is repeated, tolerating
1 h of constant extrapolation at the start (np.interp holds the first value).
Nothing else changes. The outputs go to sensibilidad_exp009/, without touching the
files of the main analysis.
"""
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import etiqueta_externa as ee  # noqa: E402
import evaluacion_externa as ev  # noqa: E402

TOL_H = 1.0


def dias_disponibles_tol(t_h, y):
    t = np.asarray(t_h, float)
    ok = np.isfinite(t) & np.isfinite(np.asarray(y, float))
    if not ok.any() or t[ok].min() > 24 + TOL_H:
        return 0
    return int(np.floor(t[ok].max() / 24.0))


ee.dias_disponibles = dias_disponibles_tol
salida = AQUI / "sensibilidad_exp009"
salida.mkdir(exist_ok=True)
ev.AQUI = salida
ev.ramm()
