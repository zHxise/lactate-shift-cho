"""11 - Final definition of the shift (by specific rate) and unbiased modelling set.

This script closes step 1 of the plan agreed after the October advice:

A. EVENT DEFINITION BY SPECIFIC RATE
   The shift is the last day of net per-cell lactate production: the start of
   the first interval in which the specific rate q (script 10) is negative for
   2 consecutive intervals. Since the series is smoothed with a centred moving
   average (which shifts the maximum), the day is adjusted to the maximum of the
   unsmoothed series within ±1 day, as refine_peak does in the concentration
   rule.
   Computed with dilution 0 and, as sensitivity, with 2% and 5% per day.

   Noise filter: with only "q negative for 2 intervals", plateaus with
   oscillations slipped in (C100: drops 9% and rises again). So it is also
   required that (smoothed) lactate fall at least 15% from that maximum before
   exceeding it again. 15% is about 3 times the typical analytical error of a
   lactate measurement (~5%); it is not the previous 30%, which left out real
   gentle shifts (the external validation failed precisely on drops of 16% and
   25%).

   Cultures without accumulation: if lactate never exceeds 3% of the dataset
   range in the whole culture, there is no peak to define and any "shift" is
   measurement noise. They are reported separately and excluded (C33 and C34).

B. WHICH CULTURES ARE EXCLUDED (and why it changes)
   Previously, cultures with shift day <= 4 were excluded, arguing that "the
   outcome is already in the data". Reviewing the 16 excluded ones, 15 have
   their lactate maximum exactly on day 4: at the close of day 4 NO drop has
   been seen yet (the first lower sample is that of day 5). Predicting them is
   anticipating by one day, which Dr. Kontoravdi considers useful (1-2 days).
   Also, 11 of those 16 have an early temperature change: excluding them biased
   the set against a specific recipe. New criterion: a culture is excluded only
   if the drop is already visible inside the window, that is, if the shift day
   is <= 3.

C. EFFECT ON MODELLING
   Repeats the comparison of script 09 (median, recipe only, variables of days
   1-4, both) with the new set and the same protocol (RF 300 trees,
   RepeatedKFold 5x5, imputation inside the fold), to see whether the
   conclusions change.

Run:  python analysis/11_definicion_final.py

Developed by Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactateshift import regularize, smooth  # noqa: E402

from _comun import TABLAS, VENTANA, cargar  # noqa: E402

warnings.filterwarnings("ignore")
tasa = import_module("10_tasa_especifica")      # function tasas()
receta_mod = import_module("09_receta_temperatura")  # function mae_cv()
SEED = 0
N_CONSEC = 2
CAIDA_MIN = 0.15
LACTATO_MIN = 0.03


def dia_shift_por_tasa(dias, lac, vcd, D=0.0):
    """Last day of net per-cell production, adjusted to the raw maximum."""
    d_ini, q = tasa.tasas(dias, lac, vcd, D)
    _, L_crudo = regularize(dias, lac)
    L_suave = smooth(L_crudo, tasa.SUAVIZADO)
    for i in range(len(q) - N_CONSEC + 1):
        if not np.any(q[:i] > 0):
            continue  # there has been no net production yet
        if np.all(q[i:i + N_CONSEC] < 0):
            pico, bajo = L_suave[i], L_suave[i]
            for k in range(i + 1, len(L_suave)):
                if L_suave[k] > pico:
                    break
                bajo = min(bajo, L_suave[k])
            if pico <= 0 or (pico - bajo) / pico < CAIDA_MIN:
                continue  # oscillation, not sustained consumption
            lo, hi = max(0, i - 1), min(len(L_crudo), i + 2)
            j = lo + int(np.nanargmax(L_crudo[lo:hi]))
            return float(d_ini[0] + j)
    return np.nan


def main() -> None:
    raw = cargar("Raw Data")
    viejo = pd.read_csv(TABLAS / "etiquetas_evento.csv", index_col="cult")

    # ---------------------------------------------------------------- A
    filas = []
    for cult, g in raw.sort_values("day").groupby("cult"):
        g = g.dropna(subset=["[Lactate]", "VCD"])
        fila = {"cult": cult, "ultimo_dia": float(raw.loc[raw["cult"] == cult, "day"].max())}
        for D in (0.0, 0.02, 0.05):
            fila[f"dia_D{D:.2f}"] = (dia_shift_por_tasa(g["day"].to_numpy(), g["[Lactate]"].to_numpy(),
                                                        g["VCD"].to_numpy(), D)
                                     if len(g) >= 4 else np.nan)
        filas.append(fila)
    ev = pd.DataFrame(filas).set_index("cult")
    ev["evento"] = ev["dia_D0.00"].notna()
    ev["dia"] = ev["dia_D0.00"]
    ev["tiempo"] = ev["dia"].fillna(ev["ultimo_dia"])
    lac_max = raw.groupby("cult")["[Lactate]"].max()
    ev["sin_acumulacion"] = lac_max.reindex(ev.index) < LACTATO_MIN
    ev["excluir"] = (ev["evento"] & (ev["dia"] <= VENTANA - 1)) | ev["sin_acumulacion"]
    ev.to_csv(TABLAS / "etiquetas_evento_tasa.csv")

    print("=== A. Definition by specific rate (D = 0) ===")
    print(f"with shift: {int(ev['evento'].sum())} of {len(ev)}; without shift: {list(ev.index[~ev['evento']])}")
    comp = ev.join(viejo[["occurred", "day"]])
    ambos = comp["evento"] & comp["occurred"]
    dif = comp.loc[ambos, "dia"] - comp.loc[ambos, "day"]
    print(f"vs concentration rule: same day in {int((dif == 0).sum())} of {int(ambos.sum())}; "
          f"different: {dif[dif != 0].to_dict()}")
    for D in (0.02, 0.05):
        x = ev[f"dia_D{D:.2f}"] - ev["dia"]
        x = x.dropna()
        print(f"sensitivity D = {D:.2f}/day: same day in {int((x == 0).sum())} of {len(x)}, "
              f"±1 in {int((x.abs() <= 1).sum())}")

    # ---------------------------------------------------------------- B
    print("\n=== B. Exclusion ===")
    print(f"old criterion (day <= {VENTANA}): {int((ev['evento'] & (ev['dia'] <= VENTANA)).sum())} excluded")
    print(f"cultures without lactate accumulation (maximum < {LACTATO_MIN}): {list(ev.index[ev['sin_acumulacion']])}")
    print(f"new criterion (day <= {VENTANA - 1}, drop already visible, or no accumulation): "
          f"{int(ev['excluir'].sum())} excluded -> {list(ev.index[ev['excluir']])}")
    mod = ev[~ev["excluir"]]
    print(f"modelling set: {len(mod)} cultures, {int(mod['evento'].sum())} with event, "
          f"{int((~mod['evento']).sum())} censored")
    print("event days:", mod.loc[mod["evento"], "dia"].value_counts().sort_index().to_dict())

    # ---------------------------------------------------------------- C
    f = pd.read_csv(TABLAS / "features_d1_4.csv", index_col="cult")
    meta = ["evento", "dia_evento", "tiempo", "excluir"]
    ext = [c for c in f.columns if c.startswith(("glutamine", "osmolality"))]
    nucleo = [c for c in f.columns if c not in meta + ext]
    rec = pd.read_csv(TABLAS / "receta_temperatura.csv", index_col="cult")
    c = mod[mod["evento"]].join(f[nucleo]).join(rec)
    c["tshift_day_f"] = c["tshift_day"].fillna(30)
    receta = ["T0", "tshift", "tshift_day_f", "escala"]
    y = c["dia"]
    rf = lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
    ridge = lambda: RidgeCV(alphas=np.logspace(-3, 3, 25))

    print(f"\n=== C. MAE in days, new set (n = {len(c)}) ===")
    res = [{"conjunto": "mediana", "ridge": receta_mod.mae_cv(DummyRegressor(strategy="median"), c[["escala"]], y),
            "random_forest": np.nan}]
    for nombre, cols in [("solo receta", receta), ("variables d1-4", nucleo),
                         ("d1-4 + receta", nucleo + [c for c in receta if c not in nucleo])]:  # without repeating 'escala'
        res.append({"conjunto": nombre, "ridge": receta_mod.mae_cv(ridge(), c[cols], y),
                    "random_forest": receta_mod.mae_cv(rf(), c[cols], y)})
    res = pd.DataFrame(res).round(3)
    res.to_csv(TABLAS / "modelado_conjunto_nuevo.csv", index=False)
    print(res.to_string(index=False))
    print("\nReference with the old set (script 09, n = 85): median 0.835, "
          "recipe RF 0.687, d1-4 RF 0.571, d1-4 + recipe RF 0.554")


if __name__ == "__main__":
    main()
