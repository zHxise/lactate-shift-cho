"""26 - The rival that knows the temperature recipe (the Zalai threat).

WHY THIS SCRIPT

Section 3.5 of the manuscript declares a threat and does not evaluate it. Zalai
et al. (2015) showed that the timing of the shift can be moved by choosing when
the pH and temperature changes are made. If in this platform the recipe largely
fixes the timing, then the correct rival of the risk model is not "culture day"
but "culture day plus the days remaining to the scheduled temperature change".
The manuscript itself calls it "the most serious threat to the interpretation of
the model".

This script evaluates it with the same protocol as script 15, so that the
comparison is the same as that of the main result:

  R0  day only                     (the published rival)
  R1  day + temperature recipe     (Zalai's rival, new here)
  M3  full model                   (day + recipe + measurements of the day)

The recipe variable is the distance in days to the scheduled change:
dias_al_cambio = change_day - day (positive before the change, 0 the day of the
change, negative afterwards), plus an indicator of whether the culture has a
change. For cultures without a change the distance is set to a sentinel value and
the indicator switches it off. It enters as categories (<=-3, -2, -1, 0, +1, +2,
>=+3) so as not to impose a functional form, as is done with the culture day.

This is a POST HOC analysis requested in review: it was not in any previous
protocol. It is reported as such.

READING

- If M3 still beats R1 by a margin whose CI excludes 0, Zalai's threat is
  bounded: the culture measurements contribute on top of the recipe, and not only
  on top of the calendar.
- If R1 catches up with M3, then what the model "discovers" is largely the
  recipe, and it must be said in the abstract.
- The comparison R1 against R0 tells how much of the model's information is
  already in the recipe.

OUTPUT
   outputs/tablas/26_rival_receta.csv

Requires: the dataset, etiquetas_evento_tasa.csv (script 11) and
receta_temperatura.csv (script 09).

Run:  python analysis/26_rival_receta.py

Developed by Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")

SEED = 0
N_BOOT = 300
DIA_MINIMO = 4
# categories of the distance to the scheduled temperature change
BINS = [("tm3", lambda d: d <= -3), ("tm2", lambda d: d == -2), ("tm1", lambda d: d == -1),
        ("t0", lambda d: d == 0), ("tp1", lambda d: d == 1), ("tp2", lambda d: d == 2),
        ("tp3", lambda d: d >= 3)]


def variables_receta(pp: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
    """Distance in days to the scheduled temperature change, as categories.

    dias_al_cambio = change_day - culture day. Positive before the change. Cultures
    without a change (or without temperature data) have all categories at 0 and the
    indicator 'tiene_cambio' at 0, so the model assigns them the baseline risk of the
    day.
    """
    pp = pp.copy()
    dia_cambio = rec["tshift_day"].reindex(pp["cult"]).to_numpy()
    tiene = ~np.isnan(dia_cambio)
    d = dia_cambio - pp["dia"].to_numpy()
    pp["tiene_cambio"] = tiene.astype(int)
    for nombre, regla in BINS:
        pp[nombre] = np.where(tiene, regla(np.nan_to_num(d, nan=99)), False).astype(int)
    return pp


def evaluar(pp: pd.DataFrame, cols: dict) -> pd.DataFrame:
    """Out-of-fold AUC of each variable set, on all rows and on days >= 4."""
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    y = pp["y"].to_numpy()
    pred = {k: c15.predicciones_fuera_de_fold(pp, v) for k, v in cols.items()}
    pp4 = pp[tarde].reset_index(drop=True)
    filas = []
    for k, p in pred.items():
        filas.append({"modelo": k, "n_variables": len(cols[k]),
                      "auc_todas": roc_auc_score(y, p),
                      "auc_dia4mas": roc_auc_score(y[tarde], p[tarde])})
    res = pd.DataFrame(filas).set_index("modelo")

    # paired differences with CI by bootstrap of cultures, on days >= 4
    comparaciones = [("R1_receta", "R0_dia"), ("M3_completo", "R0_dia"), ("M3_completo", "R1_receta")]
    difs = []
    for a, b in comparaciones:
        _, ic = c15.bootstrap_auc(pp4, pred[b][tarde], pred[a][tarde], n=N_BOOT)
        difs.append({"comparacion": f"{a} - {b}",
                     "dif_auc_dia4mas": res.loc[a, "auc_dia4mas"] - res.loc[b, "auc_dia4mas"],
                     "ic_bajo": ic[0], "ic_alto": ic[1],
                     "ic_excluye_0": bool(ic[0] > 0 or ic[1] < 0)})
    return res.reset_index(), pd.DataFrame(difs)


def main() -> None:
    raw = cargar("Raw Data")
    for archivo in ("etiquetas_evento_tasa.csv", "receta_temperatura.csv"):
        if not (TABLAS / archivo).exists():
            raise FileNotFoundError(
                f"{TABLAS / archivo} is missing.\n"
                "Run first: python analysis/09_receta_temperatura.py and 11_definicion_final.py")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    rec = pd.read_csv(TABLAS / "receta_temperatura.csv", index_col="cult")

    pp = est.persona_periodo(raw_l, et, adelanto=1)
    pp = variables_receta(pp, rec)
    con_cambio = int(pp.groupby("cult")["tiene_cambio"].max().sum())
    print(f"{len(pp)} rows, {pp['cult'].nunique()} cultures, {int(pp['y'].sum())} events; "
          f"{con_cambio} cultures with a scheduled temperature change")

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta_T = ["tiene_cambio"] + [n for n, _ in BINS]
    mediciones = list(est.MEDICIONES.values()) + ["dvcd"]
    cols = {
        "R0_dia": dia,
        "R1_receta": dia + receta_T,
        "M3_completo": dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + mediciones,
        "M3_mas_receta": dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + mediciones + receta_T,
    }
    res, difs = evaluar(pp, cols)
    print("\n=== Out-of-fold AUC (5 splits grouped by culture x 5 repetitions) ===")
    print(res.round(4).to_string(index=False))
    print(f"\n=== Differences on days >= {DIA_MINIMO} (95% CI by bootstrap of cultures) ===")
    print(difs.round(4).to_string(index=False))

    salida = res.merge(difs.assign(modelo=difs["comparacion"].str.split(" - ").str[0]),
                       on="modelo", how="outer")
    salida.round(5).to_csv(TABLAS / "26_rival_receta.csv", index=False)

    d_m3_r1 = difs.set_index("comparacion").loc["M3_completo - R1_receta"]
    print("\nReading:")
    if d_m3_r1["ic_excluye_0"] and d_m3_r1["dif_auc_dia4mas"] > 0:
        print("  The full model beats the rival that knows the recipe: the culture")
        print("  measurements contribute on top of the calendar AND of the temperature recipe.")
    else:
        print("  The rival that knows the recipe CATCHES UP with the full model: much of what")
        print("  the model detects is already in the recipe. It must be said in the abstract.")
    print(f"\nTable in {TABLAS / '26_rival_receta.csv'}")
    print("POST HOC analysis requested in review; it was not in any previous protocol.")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
