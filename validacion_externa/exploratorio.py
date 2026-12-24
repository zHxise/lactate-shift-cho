"""Exploratory analyses of the external validation (NOT confirmatory).

Only what comparar.py computes with the PROTOCOLO.md rules is confirmatory. This
was written after seeing the result and serves to understand it, not to change
it:

1. How much lactate falls in each curve (raw and smoothed), to see why the ones
   that failed did so. Descriptive; it is not used to tune the threshold.
2. The result without the yin2025/vvm_alto curve. This analysis was announced in
   DIGITALIZACION.md before running the detector (commit cf33b53), because its
   answer is an 8-day interval and not a day.

    python validacion_externa/exploratorio.py

Developed by Arturo Rodriguez.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "src"))
sys.path.insert(0, str(AQUI))

from comparar import clopper_pearson, preparar_dias  # noqa: E402
from lactateshift.detect import regularize, smooth  # noqa: E402


def caida_maxima(dias, valores):
    """Largest relative drop from a point to the later minimum."""
    mejor = (0.0, np.nan, np.nan)
    for i, v in enumerate(valores):
        if v <= 0:
            continue
        j = i + int(np.argmin(valores[i:]))
        c = 1 - valores[j] / v
        if c > mejor[0]:
            mejor = (float(c), float(dias[i]), float(dias[j]))
    return mejor


def main() -> None:
    curvas = pd.read_csv(AQUI / "curvas.csv")
    res = pd.read_csv(AQUI / "resultado.csv")
    filas = []
    for (art, cur), g in curvas.groupby(["articulo", "curva"], sort=False):
        d, v, desp = preparar_dias(g)
        d, v = regularize(d, v)
        s = np.asarray(smooth(v, 3))
        cr, s_ini, s_fin = caida_maxima(d - desp, v)
        cs, _, _ = caida_maxima(d - desp, s)
        filas.append({"articulo": art, "curva": cur, "caida_cruda": round(cr, 3),
                      "caida_suavizada": round(cs, 3), "desde_dia": s_ini,
                      "hasta_dia": s_fin, "ultimo_dia": float(d[-1] - desp)})
    t = pd.DataFrame(filas).merge(res[["articulo", "curva", "definicion", "acierto"]],
                                  on=["articulo", "curva"])
    t.to_csv(AQUI / "exploratorio.csv", index=False)
    print("1. Maximum lactate drop (the detector threshold is 30% on the smoothed series)\n")
    print(t.to_string(index=False))

    sin = res[~((res["articulo"] == "yin2025") & (res["curva"] == "vvm_alto"))]
    k, n = int(sin["acierto"].sum()), len(sin)
    lo, hi = clopper_pearson(k, n)
    print(f"\n2. Without yin2025/vvm_alto: {k}/{n} = {k / n:.0%}  95% CI [{lo:.0%}, {hi:.0%}]")
    print("   (announced before detecting; even so, it does not change the confirmatory verdict)")


if __name__ == "__main__":
    main()
