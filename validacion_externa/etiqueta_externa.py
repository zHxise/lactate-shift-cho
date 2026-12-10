"""Etiqueta del shift para los datos externos (protocolo PROTOCOLO_externa_v2.md).

Las funciones `tasas` y `dia_shift_por_tasa` son copias SIN CAMBIOS de
analysis/10_tasa_especifica.py y analysis/11_definicion_final.py (definicion
final del shift: tasa especifica q negativa 2 intervalos seguidos, caida de al
menos 15% del lactato suavizado, dia ajustado al maximo crudo +-1, sin termino
de dilucion). Lo unico nuevo es lo que el protocolo fija para otros datos:
rejilla diaria (dia d = t = 24 d horas, interpolacion lineal solo dentro del
rango muestreado), criterio de elegibilidad en g/L y el lector de las tablas
de Ramm et al.

Uso:
    python validacion_externa/etiqueta_externa.py --autoprueba   # compara con AZ, no toca datos externos
    python validacion_externa/etiqueta_externa.py --ramm         # SOLO tras congelar el modelo (paso 4)

Desarrollado por Arturo Rodriguez.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from lactateshift import regularize, smooth  # noqa: E402

AQUI = Path(__file__).resolve().parent
RAMM = AQUI / "fuentes" / "ramm" / "Individual raw data tables"

# --- constantes de la definicion (iguales a los scripts 10 y 11) ------------
SUAVIZADO = 3
N_CONSEC = 2
CAIDA_MIN = 0.15
# --- constantes fijadas por el protocolo para los datos externos ------------
LACTATO_MIN_GL = 0.5   # lactato maximo (g/L) para que haya acumulacion que fechar
DIAS_MIN = 6           # dias de rejilla minimos
DIA_EVENTO_MIN = 4     # un shift en el dia 3 o antes se excluye (igual que AZ)


def tasas(dias, lac, vcd, D):
    """Copia de analysis/10_tasa_especifica.py::tasas."""
    d, L = regularize(dias, lac)
    _, X = regularize(dias, vcd)
    L = smooth(L, SUAVIZADO)
    dL = np.diff(L)
    L_medio = (L[:-1] + L[1:]) / 2
    ivcd = (X[:-1] + X[1:]) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (dL + D * L_medio) / ivcd
    q[~np.isfinite(q) | (ivcd <= 0)] = np.nan
    return d[:-1], q


def dia_shift_por_tasa(dias, lac, vcd, D=0.0):
    """Copia de analysis/11_definicion_final.py::dia_shift_por_tasa."""
    d_ini, q = tasas(dias, lac, vcd, D)
    _, L_crudo = regularize(dias, lac)
    L_suave = smooth(L_crudo, SUAVIZADO)
    for i in range(len(q) - N_CONSEC + 1):
        if not np.any(q[:i] > 0):
            continue
        if np.all(q[i:i + N_CONSEC] < 0):
            pico, bajo = L_suave[i], L_suave[i]
            for k in range(i + 1, len(L_suave)):
                if L_suave[k] > pico:
                    break
                bajo = min(bajo, L_suave[k])
            if pico <= 0 or (pico - bajo) / pico < CAIDA_MIN:
                continue
            lo, hi = max(0, i - 1), min(len(L_crudo), i + 2)
            j = lo + int(np.nanargmax(L_crudo[lo:hi]))
            return float(d_ini[0] + j)
    return np.nan


# ----------------------------------------------------------------- rejilla
def rejilla_diaria(t_h, y, n_dias):
    """Valor de y en t = 24 d horas para d = 1..n_dias, por interpolacion lineal.

    Solo interpola dentro del rango muestreado; no extrapola. Los NaN de y se
    descartan antes de interpolar.
    """
    t = np.asarray(t_h, dtype=float)
    v = np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(v)
    t, v = t[ok], v[ok]
    orden = np.argsort(t)
    t, v = t[orden], v[orden]
    dias = np.arange(1, n_dias + 1)
    return np.interp(24.0 * dias, t, v)


def dias_disponibles(t_h, y):
    """Numero de dias d con 24 d horas dentro del rango muestreado (0 si no hay)."""
    t = np.asarray(t_h, dtype=float)
    ok = np.isfinite(t) & np.isfinite(np.asarray(y, dtype=float))
    if not ok.any():
        return 0
    t = t[ok]
    if t.min() > 24:
        return 0
    return int(np.floor(t.max() / 24.0))


# ------------------------------------------------------------ lector Ramm
def cargar_ramm(carpeta: Path = RAMM) -> dict[str, pd.DataFrame]:
    """Una tabla por reactor: t (h), vcd (celulas/mL), lactato (g/L), glucosa (g/L).

    Las tablas de celulas y de medio tienen tiempos propios; se devuelven sin
    mezclar (columnas t_cel/vcd y t_med/lactato/glucosa en un dict de dos
    DataFrames dentro de .attrs no es comodo, asi que se devuelven por separado).
    """
    cultivos = {}
    for f in sorted(carpeta.glob("EXP*.xlsx")):
        exp = f.stem.split("_")[0]
        regimen = "fed-batch" if "fed-batch" in f.stem else "batch"
        for r in ("R01", "R02"):
            cel = pd.read_excel(f, sheet_name=f"{r}_offline_CellAnalysis")
            med = pd.read_excel(f, sheet_name=f"{r}_offline_MediumAnalysis")
            cel = cel.rename(columns={"Time (h)": "t", "VCD Mean (cells/mL)": "vcd"})[["t", "vcd"]]
            med = med.rename(columns={"Time (h)": "t", "Lactate (g/L)": "lactato",
                                      "Glucose (g/L)": "glucosa"})[["t", "lactato", "glucosa"]]
            cel = cel.apply(pd.to_numeric, errors="coerce")
            med = med.apply(pd.to_numeric, errors="coerce")
            cultivos[f"{exp}_{r}"] = {"cel": cel, "med": med, "experimento": exp, "regimen": regimen}
    return cultivos


def etiquetar_cultivo(t_vcd, vcd, t_lac, lac):
    """Aplica el protocolo a un cultivo. Devuelve un dict con la etiqueta y el motivo de exclusion."""
    n = min(dias_disponibles(t_vcd, vcd), dias_disponibles(t_lac, lac))
    lac_max = float(np.nanmax(lac)) if np.isfinite(lac).any() else np.nan
    fila = {"dias_rejilla": n, "lactato_max_gl": lac_max, "evento": False, "dia": np.nan,
            "ultimo_dia": float(n), "motivo_exclusion": ""}
    if not (lac_max >= LACTATO_MIN_GL):
        fila["motivo_exclusion"] = "sin_acumulacion"
        return fila
    if n < DIAS_MIN:
        fila["motivo_exclusion"] = "menos_de_6_dias"
        return fila
    dias = np.arange(1, n + 1)
    L = rejilla_diaria(t_lac, lac, n)
    X = rejilla_diaria(t_vcd, vcd, n)
    d = dia_shift_por_tasa(dias, L, X, 0.0)
    if np.isfinite(d):
        fila.update(evento=True, dia=d)
        if d < DIA_EVENTO_MIN:
            fila["motivo_exclusion"] = "shift_dia_3_o_antes"
    return fila


def etiquetas_ramm() -> pd.DataFrame:
    filas = []
    for cult, c in cargar_ramm().items():
        fila = etiquetar_cultivo(c["cel"]["t"], c["cel"]["vcd"], c["med"]["t"], c["med"]["lactato"])
        filas.append({"cult": cult, "experimento": c["experimento"], "regimen": c["regimen"], **fila})
    df = pd.DataFrame(filas)
    df["elegible"] = df["motivo_exclusion"] == ""
    return df


# ------------------------------------------------------------- autoprueba
def autoprueba_az() -> bool:
    """Comprueba que la copia reproduce las etiquetas de AZ (script 11) con las mismas series diarias."""
    sys.path.insert(0, str(RAIZ / "analysis"))
    from _comun import TABLAS, cargar

    raw = cargar("Raw Data")
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    malos, n = [], 0
    for cult, g in raw.sort_values("day").groupby("cult"):
        g = g.dropna(subset=["[Lactate]", "VCD"])
        if len(g) < 4:
            continue
        d = dia_shift_por_tasa(g["day"].to_numpy(), g["[Lactate]"].to_numpy(), g["VCD"].to_numpy(), 0.0)
        esperado = et.loc[cult, "dia_D0.00"]
        n += 1
        if not ((np.isnan(d) and np.isnan(esperado)) or d == esperado):
            malos.append((cult, d, esperado))
    print(f"autoprueba AZ: {n} cultivos comparados, {len(malos)} distintos {malos[:5]}")
    # la rejilla de t=24d h sobre una serie ya diaria debe devolverla tal cual
    t = np.arange(0, 11) * 24.0
    y = np.linspace(0, 1, 11) ** 2
    assert np.allclose(rejilla_diaria(t, y, 10), y[1:]), "rejilla_diaria cambia una serie diaria"
    assert dias_disponibles(t, y) == 10
    print("autoprueba rejilla: ok")
    return not malos


def estructura_ramm() -> None:
    """Solo estructura del lector (sin lactato ni etiquetas)."""
    c = cargar_ramm()
    print(f"{len(c)} reactores; experimentos: {sorted({v['experimento'] for v in c.values()})}")
    print({k: (len(v['cel']), len(v['med'])) for k, v in list(c.items())[:6]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--autoprueba", action="store_true")
    ap.add_argument("--estructura", action="store_true")
    ap.add_argument("--ramm", action="store_true")
    a = ap.parse_args()
    if a.autoprueba:
        sys.exit(0 if autoprueba_az() else 1)
    if a.estructura:
        estructura_ramm()
    elif a.ramm:
        if not (AQUI / "MODELO_HASH.txt").exists():
            sys.exit("Falta MODELO_HASH.txt: el protocolo exige congelar el modelo antes de etiquetar Ramm.")
        et = etiquetas_ramm()
        et.to_csv(AQUI / "etiquetas_ramm.csv", index=False)
        print(et.to_string(index=False))
