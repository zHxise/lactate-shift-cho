"""24 - Honest references for the true 2-day forecast.

WHY THIS SCRIPT

The result that weighs most in the manuscript is the true 2-day forecast of
model 2 (script 18): from days >= 4, without knowing future VCD, model 2 errs
less than "today's lactate plus the mean increment of the training cultures". A
reviewer may answer two things, and both are fair:

(a) That reference is a straw man. The mean training increment is a population
    average applied to one particular culture: it introduces a constant bias and
    is easy to beat. The references an operator would really use are even
    simpler and harder: assume that lactate does NOT change in two days (pure
    persistence), or extend in a straight line the slope of the last two
    measured points.
(b) The negative control is missing. Script 18 already has the control "the
    switch is fed with a risk that only knows the culture day" for the PROFILE
    and for the explanatory reconstruction, but does not publish it for the true
    2-day forecast. If model 2 won just as much with that blind switch, the
    advantage would not come from the culture measurements but from the
    two-state form and the calendar.

This script answers both on EXACTLY the same rows and the same validation as
script 18: the same window (VCD >= 85% of the maximum), the same 5 folds grouped
by culture, the same forecast origins (each day t with t >= 4 that has one
previous and two later days inside the window) and the same paired bootstrap of
cultures.

WHAT IS COMPARED (all as RMSE of lactate at 2 days, normalized units)

  references without a model
    1. pure persistence:         L(t+2) = L(t)
    2. local slope:              L(t+2) = L(t) + 2*(L(t) - L(t-1))
    3. mean training increment (that of script 18, for comparison)
  models
    4. model 1 without switch, extrapolated VCD
    5. model 2 two states, frozen switch, extrapolated VCD
    6. model 2 with the switch fed by a risk that ONLY knows the culture day
       <- NEGATIVE CONTROL that was missing
    7. model 2 with the observed VCD (explanatory reference, not a forecast)

References 1 and 2 need no training, so they are computed directly on the same
series and the same origins; they do not depend on the fold and therefore no
leakage is possible. The model columns come from m2.correr, the same function
script 18 uses, called twice: with the M3 variable set of the risk model and with
the day indicators only (negative control).

All differences are reported against two points of reference (the best of the
simple references and model 2) with 95% CI by paired bootstrap of cultures
(m1.ic_pareado, 2000 replicates, seed 0).

OUTPUT
   outputs/tablas/24_referencias_pronostico.csv
   (one row per method; the per-culture detail is also saved in
    outputs/tablas/24_referencias_por_cultivo.csv to redo the CIs)

Requires: the dataset in data/raw/ and script 11 run
(outputs/tablas/etiquetas_evento_tasa.csv).

Run:  python analysis/24_referencias_pronostico.py
      (takes less than 1 min: two passes of the script 18 kinetics)

Developed by Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
m1 = import_module("17_modelo1_crecimiento")
m2 = import_module("18_modelo2_dos_estados")

SEED = 0
DIA_MINIMO = 4  # same minimum origin as script 18


def referencias_simples(S: dict) -> pd.DataFrame:
    """Pure persistence and local slope, on the same origins as script 18.

    The loop over origins is the same: i from 1 to len(obs)-3 and only the days of
    the index >= DIA_MINIMO. This way the RMSE is comparable row by row with the
    pron2 columns that m2.correr returns.
    """
    filas = []
    for c in sorted(S):
        s = S[c]
        obs = s["L"].to_numpy()
        e_persistencia, e_pendiente, origenes = [], [], []
        for i in range(1, len(obs) - 2):
            if s.index[i] < DIA_MINIMO:
                continue
            origenes.append(int(s.index[i]))
            e_persistencia.append(obs[i] - obs[i + 2])
            pendiente = obs[i] - obs[i - 1]          # last two measured points
            e_pendiente.append(obs[i] + 2 * pendiente - obs[i + 2])
        rm = lambda e: float(np.sqrt(np.nanmean(np.square(e)))) if len(e) else np.nan
        filas.append({"cult": c, "origenes": len(origenes),
                      "pron2_persistencia": rm(e_persistencia),
                      "pron2_pendiente_local": rm(e_pendiente)})
    return pd.DataFrame(filas).set_index("cult")


def main() -> None:
    raw = cargar("Raw Data")          # warns clearly if the dataset is missing
    archivo_et = TABLAS / "etiquetas_evento_tasa.csv"
    if not archivo_et.exists():
        raise FileNotFoundError(
            f"{archivo_et} is missing.\nRun first: python analysis/11_definicion_final.py"
        )
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(archivo_et, index_col="cult")

    S = m1.series(raw_l, et, m1.CORTE_VCD)       # same window as script 18
    pp = est.persona_periodo(raw_l, et, adelanto=1)
    ciego = et.copy()
    ciego["evento"] = False
    ciego["tiempo"] = ciego["ultimo_dia"]
    pp_ciego = est.persona_periodo(raw_l, ciego, adelanto=1)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    m3 = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]

    print("=== True 2-day forecast, origins >= day 4 (same validation as script 18) ===")
    print("model 2 with the full risk (M3)...")
    t_m2 = m2.correr(S, pp, pp_ciego, et, m3, True, "M2")
    print("negative control: risk that only knows the culture day...")
    t_dia = m2.correr(S, pp, pp_ciego, et, dia, True, "solodia")
    simples = referencias_simples(S)

    t = simples.join(t_m2).join(t_dia)
    t.round(6).to_csv(TABLAS / "24_referencias_por_cultivo.csv")
    print(f"\ncultures: {len(t)} | forecast origins: {int(t['origenes'].sum())} "
          f"(median {t['origenes'].median():.0f} per culture)")

    metodos = [
        ("persistencia pura (el lactato no cambia)", "pron2_persistencia", "referencia"),
        ("pendiente local de los dos ultimos puntos", "pron2_pendiente_local", "referencia"),
        ("lactato de hoy + incremento medio de entrenamiento", "M2_pron2_base", "referencia"),
        ("M1 sin interruptor, VCD extrapolada", "M2_pron2_M1", "modelo"),
        ("M2 dos estados, interruptor congelado, VCD extrapolada", "M2_pron2_M2", "modelo"),
        ("M2 con riesgo que solo conoce el dia (control negativo)", "solodia_pron2_M2", "control"),
        ("M2 con VCD observada (referencia explicativa, no pronostico)", "M2_pron2_M2_vcd_obs", "explicativo"),
    ]

    # The hardest simple reference is the one that errs least of the three without a model.
    simples_cols = [c for _, c, tipo in metodos if tipo == "referencia"]
    mejor_simple = t[simples_cols].mean().idxmin()
    nombre_mejor = next(n for n, c, _ in metodos if c == mejor_simple)
    print(f"hardest simple reference: {nombre_mejor} (RMSE {t[mejor_simple].mean():.4f})")

    filas = []
    for nombre, col, tipo in metodos:
        d_s, ic_s = m1.ic_pareado(t[col], t[mejor_simple])
        d_m, ic_m = m1.ic_pareado(t[col], t["M2_pron2_M2"])
        filas.append({"metodo": nombre, "tipo": tipo, "columna": col,
                      "cultivos": int(t[col].notna().sum()),
                      "rmse_2dias": t[col].mean(),
                      "dif_vs_mejor_referencia": d_s,
                      "ic_bajo": ic_s[0], "ic_alto": ic_s[1],
                      "dif_vs_M2": d_m, "ic_M2_bajo": ic_m[0], "ic_M2_alto": ic_m[1]})
    res = pd.DataFrame(filas)
    res.insert(4, "mejor_referencia", nombre_mejor)
    res.round(4).to_csv(TABLAS / "24_referencias_pronostico.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n" + res.drop(columns=["columna", "mejor_referencia"]).round(4).to_string(index=False))
    print("\nNegative in dif_vs_mejor_referencia = the method errs less than the hardest simple "
          "reference. 95% CI by paired bootstrap of cultures.")
    fila_m2 = res[res["columna"] == "M2_pron2_M2"].iloc[0]
    fila_ctrl = res[res["columna"] == "solodia_pron2_M2"].iloc[0]
    print(f"\nM2 beats the hardest reference: {fila_m2['ic_alto'] < 0} "
          f"({fila_m2['dif_vs_mejor_referencia']:+.4f} [{fila_m2['ic_bajo']:+.4f}, {fila_m2['ic_alto']:+.4f}])")
    print(f"Negative control (risk with day only) against M2: "
          f"{fila_ctrl['dif_vs_M2']:+.4f} [{fila_ctrl['ic_M2_bajo']:+.4f}, {fila_ctrl['ic_M2_alto']:+.4f}] "
          "-> if positive and its CI excludes 0, the culture measurements are what contribute.")
    print(f"\nTables in {TABLAS}: 24_referencias_pronostico.csv and 24_referencias_por_cultivo.csv")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
