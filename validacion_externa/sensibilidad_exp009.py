"""EXPLORATORIO (escrito despues de ver el resultado primario; ver RESULTADO_externa_v2.md).

El protocolo prohibe extrapolar la rejilla diaria. EXP009 tiene su primera medicion de
lactato a las 24.5 h (el valor de t=0 es NaN), asi que el dia 1 (24 h) quedaba fuera del
rango muestreado y los dos reactores se excluyeron por "menos de 6 dias", aunque tienen
datos de sobra. Aqui se repite EXACTAMENTE el analisis principal tolerando 1 h de
extrapolacion constante al inicio (np.interp mantiene el primer valor). Nada mas cambia.
Las salidas van a sensibilidad_exp009/, sin tocar los archivos del analisis principal.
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
