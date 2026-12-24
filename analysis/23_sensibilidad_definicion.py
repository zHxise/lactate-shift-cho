"""23 - Sensitivity of the two decisions that were made looking at the data.

WHY THIS SCRIPT

Two numbers of the analysis were set by own criterion and not by an external
rule, and a reviewer can rightly say that they were chosen after seeing the data:

1. The minimum 15% lactate drop required by the shift definition (script 11,
   constant CAIDA_MIN). The script's argument is that 15% is about 3 times the
   typical analytical error of a lactate measurement, but nobody has published
   what happens with 10%, 20%, 25% or 30%.
2. The kinetics window, which ends when VCD falls below 85% of its maximum
   (script 17, constant CORTE_VCD). Script 17 already reports the sensitivity of
   the PROFILE with 75% and with the full culture, but not that of the true 2-day
   forecast, which is the result used as the main argument.

This script answers both objections with full sensitivity curves. It rewrites
nothing: it reuses as they are the functions of scripts 11 (label), 12 and 15
(risk model and its metrics), 17 (kinetics without switch) and 18 (kinetics with
switch). The drop threshold is changed by putting another value in the constant
of module 11 before calling its detector, and it is restored on exit: the script
11 file is not touched.

A. THRESHOLD OF THE SHIFT DEFINITION (10, 15, 20, 25 and 30%)
   For each threshold:
   - how many cultures have a shift, how many are censored and how many are
     excluded with the same criterion as script 11 (day <= 3 or no accumulation);
   - the median shift day;
   - how many cultures change day (and how many change occurrence) with respect
     to the 15% threshold used in the manuscript;
   - the AUC of risk model M3 against the "day only" rival, measured only on the
     rows of days >= 4 (the ones that matter: before day 4 there are almost no
     events and the observation window has not closed yet), with an interval by
     bootstrap of whole CULTURES.
   The AUC is computed with the same protocol as script 15: out-of-fold
   predictions averaged over 5 splits grouped by culture
   (predicciones_fuera_de_fold) and the interval with bootstrap_auc. Seed 0 and
   300 bootstrap replicates, the same ones script 12 uses for its coefficients,
   so that all intervals of the manuscript come from the same procedure.
   The label of each threshold is rebuilt entirely (event, day, time,
   exclusions), so the risk model is retrained and revalidated against ITS OWN
   label, not against the 15% one.

B. KINETICS WINDOW (VCD >= 75%, >= 85% and full culture)
   For each window, and for both models:
   - RMSE of the profile (explanatory reconstruction with the measured VCD);
   - RMSE of the TRUE 2-day forecast from days >= 4, with extrapolated VCD and
     frozen switch, which is column pron2 of script 18;
   - paired differences against the simple reference and against model 1, with CI
     by bootstrap of cultures (m1.ic_pareado).
   If the manuscript's conclusion ("model 2 beats the simple reference in the
   2-day forecast") only holds with the 85% cut, this table shows it.

OUTPUTS
   outputs/tablas/23_sensibilidad_umbral.csv
   outputs/tablas/23_sensibilidad_ventana.csv

Requires: the dataset in data/raw/ and script 11 run beforehand
(outputs/tablas/etiquetas_evento_tasa.csv), which defines the label of part B.

Run:  python analysis/23_sensibilidad_definicion.py
      (takes ~1-3 min on a laptop; part B refits both kinetics three times, with
      validation by culture)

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

from _comun import TABLAS, VENTANA, cargar  # noqa: E402

warnings.filterwarnings("ignore")
d11 = import_module("11_definicion_final")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
m1 = import_module("17_modelo1_crecimiento")
m2 = import_module("18_modelo2_dos_estados")

SEED = 0
UMBRALES = (0.10, 0.15, 0.20, 0.25, 0.30)
UMBRAL_REFERENCIA = 0.15          # the manuscript's one (d11.CAIDA_MIN)
CORTES = (0.75, 0.85, None)       # None = full culture
N_BOOT = 300                      # same replicates and seed as script 12
DIA_MINIMO_AUC = 4                # the AUC is measured on days >= 4


def etiquetas_con_umbral(raw: pd.DataFrame, caida: float) -> pd.DataFrame:
    """Shift label with another minimum lactate drop threshold.

    Repeats block A of script 11 (dilution 0) changing only CAIDA_MIN. The value is
    always restored, even if the computation fails, so that one threshold does not
    contaminate the next.
    """
    previo = d11.CAIDA_MIN
    d11.CAIDA_MIN = caida
    try:
        filas = []
        for cult, g in raw.sort_values("day").groupby("cult"):
            g = g.dropna(subset=["[Lactate]", "VCD"])
            dia = (d11.dia_shift_por_tasa(g["day"].to_numpy(), g["[Lactate]"].to_numpy(),
                                          g["VCD"].to_numpy(), 0.0)
                   if len(g) >= 4 else np.nan)
            filas.append({"cult": cult, "dia": dia,
                          "ultimo_dia": float(raw.loc[raw["cult"] == cult, "day"].max())})
    finally:
        d11.CAIDA_MIN = previo

    ev = pd.DataFrame(filas).set_index("cult")
    ev["evento"] = ev["dia"].notna()
    ev["tiempo"] = ev["dia"].fillna(ev["ultimo_dia"])
    lac_max = raw.groupby("cult")["[Lactate]"].max()
    ev["sin_acumulacion"] = lac_max.reindex(ev.index) < d11.LACTATO_MIN
    # same criterion as script 11: the drop already visible inside the window
    ev["excluir"] = (ev["evento"] & (ev["dia"] <= VENTANA - 1)) | ev["sin_acumulacion"]
    return ev


def auc_dias_tardios(raw_l: pd.DataFrame, ev: pd.DataFrame, cols_m3, cols_dia) -> dict:
    """AUC of M3 and of the 'day only' rival on the rows of days >= 4.

    Protocol of script 15: out-of-fold predictions averaged over 5 splits grouped by
    culture, and intervals by bootstrap of cultures.
    """
    pp = est.persona_periodo(raw_l, ev, adelanto=1)
    if pp.empty or pp["y"].sum() < 5:
        return {"filas": len(pp), "eventos": int(pp["y"].sum()) if len(pp) else 0}
    p0 = c15.predicciones_fuera_de_fold(pp, cols_dia)
    p3 = c15.predicciones_fuera_de_fold(pp, cols_m3)
    tarde = (pp["dia"] >= DIA_MINIMO_AUC).to_numpy()
    pp4 = pp[tarde].reset_index(drop=True)
    p0_4, p3_4 = p0[tarde], p3[tarde]
    ic3, ic_dif = c15.bootstrap_auc(pp4, p0_4, p3_4, n=N_BOOT)
    return {"filas": len(pp), "eventos": int(pp["y"].sum()),
            "filas_dia4mas": len(pp4), "eventos_dia4mas": int(pp4["y"].sum()),
            "auc_solo_dia": roc_auc_score(pp4["y"], p0_4),
            "auc_m3": roc_auc_score(pp4["y"], p3_4),
            "auc_m3_ic_bajo": ic3[0], "auc_m3_ic_alto": ic3[1],
            "mejora_sobre_dia": roc_auc_score(pp4["y"], p3_4) - roc_auc_score(pp4["y"], p0_4),
            "mejora_ic_bajo": ic_dif[0], "mejora_ic_alto": ic_dif[1]}


def parte_a(raw: pd.DataFrame, raw_l: pd.DataFrame, cols_m3, cols_dia) -> pd.DataFrame:
    etiquetas = {u: etiquetas_con_umbral(raw, u) for u in UMBRALES}
    ref = etiquetas[UMBRAL_REFERENCIA]
    filas = []
    for u in UMBRALES:
        ev = etiquetas[u]
        mod = ev[~ev["excluir"]]
        ambos = ev["evento"] & ref["evento"]
        fila = {
            "umbral_caida": u,
            "cultivos": len(ev),
            "con_shift": int(ev["evento"].sum()),
            "censurados": int((~ev["evento"]).sum()),
            "excluidos": int(ev["excluir"].sum()),
            "en_modelado": len(mod),
            "eventos_en_modelado": int(mod["evento"].sum()),
            "dia_mediano": float(ev.loc[ev["evento"], "dia"].median()),
            "dia_p25": float(ev.loc[ev["evento"], "dia"].quantile(0.25)),
            "dia_p75": float(ev.loc[ev["evento"], "dia"].quantile(0.75)),
            "cambian_ocurrencia_vs_15": int((ev["evento"] != ref["evento"]).sum()),
            "cambian_dia_vs_15": int((ev.loc[ambos, "dia"] != ref.loc[ambos, "dia"]).sum()),
            "comparables_vs_15": int(ambos.sum()),
            "dif_dia_mediana_vs_15": float((ev.loc[ambos, "dia"] - ref.loc[ambos, "dia"]).median()),
        }
        fila.update(auc_dias_tardios(raw_l, ev, cols_m3, cols_dia))
        filas.append(fila)
        print(f"  threshold {u:.0%}: {fila['con_shift']} with shift, median day "
              f"{fila['dia_mediano']:.0f}, change day vs 15% "
              f"{fila['cambian_dia_vs_15']}/{fila['comparables_vs_15']} | "
              f"AUC M3 (days >= {DIA_MINIMO_AUC}) {fila.get('auc_m3', float('nan')):.3f} "
              f"vs day only {fila.get('auc_solo_dia', float('nan')):.3f}")
    return pd.DataFrame(filas)


def parte_b(raw_l: pd.DataFrame, et: pd.DataFrame, cols_m3) -> pd.DataFrame:
    filas = []
    pp = est.persona_periodo(raw_l, et, adelanto=1)
    ciego = et.copy()
    ciego["evento"] = False
    ciego["tiempo"] = ciego["ultimo_dia"]
    pp_ciego = est.persona_periodo(raw_l, ciego, adelanto=1)
    for corte in CORTES:
        nombre = "completa" if corte is None else f"VCD>={corte:.0%} del max"
        S = m1.series(raw_l, et, corte)
        ev1, _ = m1.evaluar(S, et, m2.D)                       # model 1
        t2 = m2.correr(S, pp, pp_ciego, et, cols_m3, True, "M2")  # model 2
        t = ev1.join(t2)
        dias = pd.Series({c: len(s) for c, s in S.items()})
        d_m2_base, ic_m2_base = m1.ic_pareado(t["M2_pron2_M2"], t["M2_pron2_base"])
        d_m1_base, ic_m1_base = m1.ic_pareado(t["M2_pron2_M1"], t["M2_pron2_base"])
        d_m2_m1, ic_m2_m1 = m1.ic_pareado(t["M2_pron2_M2"], t["M2_pron2_M1"])
        d_perf, ic_perf = m1.ic_pareado(t["M2_rmse_pred"], t["rmse_condicionado"])
        fila = {"ventana": nombre, "cultivos": len(t),
                "dias_por_cultivo_mediana": float(dias.median()),
                "dias_por_cultivo_total": int(dias.sum()),
                "rmse_perfil_promedio": t["rmse_perfil_promedio"].mean(),
                "rmse_perfil_M1": t["rmse_condicionado"].mean(),
                "rmse_perfil_M2": t["M2_rmse_pred"].mean(),
                "dif_perfil_M2_vs_M1": d_perf,
                "dif_perfil_ic_bajo": ic_perf[0], "dif_perfil_ic_alto": ic_perf[1],
                "cultivos_con_pronostico": int(t["M2_pron2_M2"].notna().sum()),
                "pron2_incremento_medio": t["M2_pron2_base"].mean(),
                "pron2_M1": t["M2_pron2_M1"].mean(),
                "pron2_M2": t["M2_pron2_M2"].mean(),
                "pron2_M2_vcd_observada": t["M2_pron2_M2_vcd_obs"].mean(),
                "dif_pron2_M1_vs_incremento": d_m1_base,
                "ic_M1_bajo": ic_m1_base[0], "ic_M1_alto": ic_m1_base[1],
                "dif_pron2_M2_vs_incremento": d_m2_base,
                "ic_M2_bajo": ic_m2_base[0], "ic_M2_alto": ic_m2_base[1],
                "dif_pron2_M2_vs_M1": d_m2_m1,
                "ic_M2_vs_M1_bajo": ic_m2_m1[0], "ic_M2_vs_M1_alto": ic_m2_m1[1]}
        filas.append(fila)
        print(f"  [{nombre}] profile: M1 {fila['rmse_perfil_M1']:.4f}, M2 {fila['rmse_perfil_M2']:.4f} "
              f"(dif {d_perf:+.4f} [{ic_perf[0]:+.4f}, {ic_perf[1]:+.4f}])")
        print(f"      2-day forecast (days >= 4): reference {fila['pron2_incremento_medio']:.4f}, "
              f"M1 {fila['pron2_M1']:.4f}, M2 {fila['pron2_M2']:.4f} | M2 - reference "
              f"{d_m2_base:+.4f} [{ic_m2_base[0]:+.4f}, {ic_m2_base[1]:+.4f}]")
    return pd.DataFrame(filas)


def main() -> None:
    raw = cargar("Raw Data")          # warns clearly if the dataset is missing
    archivo_et = TABLAS / "etiquetas_evento_tasa.csv"
    if not archivo_et.exists():
        raise FileNotFoundError(
            f"{archivo_et} is missing. Part B uses the manuscript label.\n"
            "Run first: python analysis/11_definicion_final.py"
        )
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(archivo_et, index_col="cult")

    cols_dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    cols_m3 = (cols_dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"]
               + list(est.MEDICIONES.values()) + ["dvcd"])

    print("=== A. Minimum drop threshold of the shift definition ===")
    a = parte_a(raw, raw_l, cols_m3, cols_dia)
    a.round(4).to_csv(TABLAS / "23_sensibilidad_umbral.csv", index=False)

    # Check: with 15% the recomputed label must be that of script 11.
    ref = etiquetas_con_umbral(raw, UMBRAL_REFERENCIA)
    comunes = ref.index.intersection(et.index)
    igual_dia = int((ref.loc[comunes, "dia"].fillna(-1) == et.loc[comunes, "dia"].fillna(-1)).sum())
    print(f"\nconsistency check: with {UMBRAL_REFERENCIA:.0%} the day of "
          f"script 11 is reproduced in {igual_dia} of {len(comunes)} cultures")

    print("\n=== B. Kinetics window (cut by VCD decline) ===")
    b = parte_b(raw_l, et, cols_m3)
    b.round(4).to_csv(TABLAS / "23_sensibilidad_ventana.csv", index=False)

    print(f"\nTables in {TABLAS}: 23_sensibilidad_umbral.csv and 23_sensibilidad_ventana.csv")
    print("Reading: in A, a threshold changes the LABEL; what matters is whether the median day and "
          "the AUC move little. In B, negative = the model errs less than the reference.")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
