"""External validation of the detector against published articles.

It follows validacion_externa/PROTOCOLO.md. Two steps, separated on purpose so
that git records that the detections were made before looking at the authors'
answers:

    python validacion_externa/comparar.py detectar   # curvas.csv -> detecciones.csv
    python validacion_externa/comparar.py comparar   # + respuestas.csv -> resultado.csv

Format of curvas.csv (one row per sample):
    articulo, curva, dia, lactato, empieza_en_cero (si/no)
Format of respuestas.csv (one row per curve):
    articulo, curva, dia_autor_min, dia_autor_max, sin_shift (si/no),
    definicion (pico/inicio_consumo/otra), cita, ubicacion
    (if the authors give a single day, dia_autor_min = dia_autor_max)

Developed by Arturo Rodriguez.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))

from lactateshift import detect_shift  # noqa: E402

# --- Frozen detector (PROTOCOLO.md) -------------------------------------------
# Original hash: 19e46eaec3035c219dd934018b9bc60d5e60ca1bd2bd73e2d93145cbfd089e13
# Updated on 2026-10-04: only docstrings and comments of detect.py changed; the
# code is the same (see RESULTADO.md, later note).
HUELLA = "1ccbd6b37e7a849c27780f4ec7ef0e2e27cb956e188104758e162786e8482990"
PARAMETROS = dict(smooth_window=3, n_consecutive=2, drop_threshold=0.30,
                  refine_peak=True, min_peak=None)
TOLERANCIA = 1          # days
EXITO = 0.80            # minimum proportion of hits


def verificar_congelado() -> None:
    real = hashlib.sha256((RAIZ / "src" / "lactateshift" / "detect.py").read_bytes()).hexdigest()
    if real != HUELLA:
        sys.exit("The detector changed since the protocol was frozen "
                 f"(hash {real[:12]}... instead of {HUELLA[:12]}...). "
                 "External validation cannot run with a different detector.")


def preparar_dias(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    """Applies the PROTOCOLO.md rules to the time axis.
    Returns integer days from 1, values and the offset applied."""
    desplazamiento = 1 if str(g["empieza_en_cero"].iloc[0]).strip().lower() == "si" else 0
    d = g["dia"].astype(float).round().astype(int) + desplazamiento
    t = pd.DataFrame({"dia": d, "lactato": g["lactato"].astype(float)})
    t = t.groupby("dia", as_index=False)["lactato"].mean()   # repeated days -> mean
    return t["dia"].to_numpy(), t["lactato"].to_numpy(), desplazamiento


def detectar() -> None:
    verificar_congelado()
    curvas = pd.read_csv(AQUI / "curvas.csv")
    filas = []
    for (art, cur), g in curvas.groupby(["articulo", "curva"], sort=False):
        dias, lac, desp = preparar_dias(g)
        r = detect_shift(dias, lac, **PARAMETROS)
        filas.append({"articulo": art, "curva": cur, "n_puntos": len(dias),
                      "hubo_shift": r.occurred,
                      "dia_detectado": (r.day - desp) if r.occurred else np.nan,
                      "motivo": r.reason})
    out = pd.DataFrame(filas)
    out.to_csv(AQUI / "detecciones.csv", index=False)
    print(out.to_string(index=False))
    print(f"\n{len(out)} curves. Detections saved; commit BEFORE filling in respuestas.csv.")


def clopper_pearson(k: int, n: int, a: float = 0.05) -> tuple[float, float]:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def comparar() -> None:
    verificar_congelado()
    det = pd.read_csv(AQUI / "detecciones.csv")
    resp = pd.read_csv(AQUI / "respuestas.csv")
    m = det.merge(resp, on=["articulo", "curva"], how="outer", indicator=True)
    huerfanas = m[m["_merge"] != "both"]
    if len(huerfanas):
        sys.exit("Curves without answer or answers without curve:\n"
                 + huerfanas[["articulo", "curva", "_merge"]].to_string(index=False))

    def evaluar(f):
        sin_autor = str(f["sin_shift"]).strip().lower() == "si"
        if sin_autor:
            return (0.0 if not f["hubo_shift"] else np.inf), (not f["hubo_shift"])
        if not f["hubo_shift"]:
            return np.inf, False
        d, a, b = f["dia_detectado"], f["dia_autor_min"], f["dia_autor_max"]
        dif = 0.0 if a <= d <= b else float(min(abs(d - a), abs(d - b)))
        return dif, dif <= TOLERANCIA

    ev = m.apply(evaluar, axis=1, result_type="expand")
    m["diferencia"], m["acierto"] = ev[0], ev[1].astype(bool)
    con_dia = m[(m["sin_shift"].astype(str).str.lower() != "si") & m["hubo_shift"]]
    m["error_con_signo"] = np.where(
        m.index.isin(con_dia.index),
        m["dia_detectado"] - (m["dia_autor_min"] + m["dia_autor_max"]) / 2, np.nan)

    cols = ["articulo", "curva", "definicion", "dia_autor_min", "dia_autor_max",
            "dia_detectado", "diferencia", "acierto"]
    m[cols + ["error_con_signo", "cita", "ubicacion"]].to_csv(AQUI / "resultado.csv", index=False)
    print(m[cols].to_string(index=False))

    n, k = len(m), int(m["acierto"].sum())
    lo, hi = clopper_pearson(k, n)
    exactos = int((m["diferencia"] == 0).sum())
    print(f"\nHits (±{TOLERANCIA} day): {k}/{n} = {k / n:.0%}  95% CI [{lo:.0%}, {hi:.0%}]")
    print(f"Exact match: {exactos}/{n}")
    if m["error_con_signo"].notna().any():
        print(f"Mean bias (detected - reported): {np.nanmean(m['error_con_signo']):+.2f} days")
    print("\nBy the authors' definition:")
    print(m.groupby("definicion")["acierto"].agg(["sum", "count"]).to_string())
    veredicto = "MET" if k / n >= EXITO else "NOT MET"
    print(f"\nProtocol criterion (≥{EXITO:.0%} hits): {veredicto}")
    if lo < EXITO <= k / n:
        print("Note: the proportion meets it, but the confidence interval includes values "
              "below the criterion. With this few curves it cannot be asserted with confidence.")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    if len(sys.argv) != 2 or sys.argv[1] not in ("detectar", "comparar"):
        sys.exit(__doc__)
    {"detectar": detectar, "comparar": comparar}[sys.argv[1]]()
