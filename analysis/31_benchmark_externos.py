"""31 - The benchmark with outside participants.

WHY THIS SCRIPT

The central objection that can be made: the article is titled "benchmarking" and
the protocol is never applied to any model other than its own. A benchmark with a
single participant is not a benchmark.

This script puts in competition, under the SAME frozen protocol (discrete-time
event with censoring, StratifiedGroupKFold 5x5 grouped by culture, seed 0, CI by
bootstrap of cultures), the published hypotheses about what anticipates the
lactate shift. Each one is implemented as a REDUCED version with the variables
this set has; it is not the model of those authors, it is their SIGNAL evaluated
here. That is declared as a limitation and not concealed: none of those groups
published code that can be run on these data, and their input variables (feeding
regime, measured dissolved oxygen, transcriptome) are not all here.

Participants:
  B0  Calendar only                            protocol reference
  B1  Zalai et al. (2015)        pH and temperature recipe
  B2  Li et al. (2026)           pH and its daily change (their detection signal)
  B3  Okamura et al. (2024a)     oxygen and glutamine depletion
  B4  Kotidis et al. (2019)      brake by lactate itself
  B5  Sietaram et al. (2025)     glucose threshold
  B6  Torres et al. (2025)       glutamine depletion
  B7  Ben Yahia et al. (2017)    segmented linear break of the trajectory
  B8  This work, 4 variables     day, VCD, change of VCD, pH
  B9  This work, 23 variables    full model

B7 is the only one that is not a risk regression: it is truly reimplemented. For
each culture and each day d, a two-line model is fitted by least squares to the
lactate of days 1..d, with the break searched on a grid, and the risk score is
the estimated break day read backwards (the closer the break, the higher the
risk). It only uses data up to today, like all the others.

The metrics are the same for all, which is the point of the protocol: AUC on days
>= 4, within-day AUC out of fold, within-day AUC with all data, the exclusion
bias as the difference between the two, and events per parameter.

OUTPUT
   outputs/tablas/31_benchmark_externos.csv
   outputs/tablas/31_benchmark_difs.csv

Run:  python analysis/31_benchmark_externos.py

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
s27 = import_module("27_parsimonia_y_rivales")

SEED = 0
N_BOOT = 300
DIA_MINIMO = 4


def quiebre_segmentado(dias: np.ndarray, valores: np.ndarray) -> float:
    """Break day of two lines fitted to the lactate observed up to today.

    Ben Yahia et al. (2017) locate the metabolic break points of a CHO fed-batch with
    segmented linear models. That idea is reimplemented here with the only thing
    available in this set: the lactate series. For each candidate break k,
    y = a + b*t + c*max(t-k, 0) is fitted and the k with the smallest sum of squares
    is kept. Returns that k. With fewer than four points there is no break to
    estimate and it returns NaN.
    """
    m = np.isfinite(valores)
    t, y = dias[m].astype(float), valores[m].astype(float)
    if len(t) < 4:
        return np.nan
    mejor, mejor_sse = np.nan, np.inf
    for k in np.arange(t.min() + 1, t.max(), 0.5):
        X = np.column_stack([np.ones_like(t), t, np.maximum(t - k, 0.0)])
        beta, res, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        if rank < 3:
            continue
        sse = float(np.sum((y - X @ beta) ** 2))
        # it only counts as a break if the second line goes down relative to the first
        if beta[2] < 0 and sse < mejor_sse:
            mejor, mejor_sse = float(k), sse
    if not np.isfinite(mejor):
        # without a downward break: the culture is still rising, minimum risk
        return float(t.max() + 10.0)
    return mejor


def puntaje_ben_yahia(pp: pd.DataFrame, lac_serie: pd.Series) -> np.ndarray:
    """Daily risk according to the extrapolated break, only with data up to today."""
    p = np.full(len(pp), np.nan)
    for i, (cult, dia) in enumerate(zip(pp["cult"], pp["dia"])):
        hist = lac_serie.loc[cult]
        hist = hist[hist.index <= dia]
        k = quiebre_segmentado(hist.index.to_numpy(), hist.to_numpy())
        if not np.isfinite(k):
            p[i] = 0.0
        else:
            # the closer the break to today, the higher the risk
            p[i] = 1.0 / (1.0 + max(k - dia, 0.0))
    return p


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = est.persona_periodo(raw_l, et, adelanto=1).sort_values(["cult", "dia"]).reset_index(drop=True)

    pp["dph"] = pp.groupby("cult")["ph"].diff()
    pp["dglutamina"] = pp.groupby("cult")["glutamina"].diff()
    pp["dglucosa"] = pp.groupby("cult")["glucosa"].diff()
    pp["dpo2"] = pp.groupby("cult")["po2"].diff()
    lac = raw_l.sort_values("day").set_index(["cult", "day"])["[Lactate]"]
    pp["lactato"] = [lac.get((c, d), np.nan) for c, d in zip(pp["cult"], pp["dia"])]
    pp["lactato"] = pp.groupby("cult")["lactato"].ffill()
    pp["dlactato"] = pp.groupby("cult")["lactato"].diff()

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    mediciones = list(est.MEDICIONES.values()) + ["dvcd"]

    participantes = {
        "B0_calendario (referencia del protocolo)": dia,
        "B1_Zalai2015_receta_pH_T": dia + receta,
        "B2_Li2026_pH": dia + ["ph", "dph"],
        "B3_Okamura2024a_O2_glutamina": dia + ["po2", "dpo2", "glutamina", "dglutamina"],
        "B4_Kotidis2019_freno_lactato": dia + ["lactato", "dlactato"],
        "B5_Sietaram2025_glucosa": dia + ["glucosa", "dglucosa"],
        "B6_Torres2024_glutamina": dia + ["glutamina", "dglutamina"],
        "B8_este_trabajo_4var": dia + ["vcd", "dvcd", "ph"],
        "B9_este_trabajo_23var": dia + receta + mediciones,
    }

    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    y = pp["y"].to_numpy()
    n_ev = int(y.sum())
    pp4 = pp[tarde].reset_index(drop=True)

    pred = {k: c15.predicciones_fuera_de_fold(pp, v) for k, v in participantes.items()}
    dentro = {k: c15.modelo_robusto().fit(pp[v], pp["y"]).predict_proba(pp[v])[:, 1]
              for k, v in participantes.items()}

    # B7 is not fitted: it is a rule, so it has no distinct out-of-fold and in-sample
    # versions. The same series is evaluated in both columns.
    lac_serie = lac.copy()
    p7 = puntaje_ben_yahia(pp, lac_serie)
    pred["B7_BenYahia2016_quiebre_segmentado"] = p7
    dentro["B7_BenYahia2016_quiebre_segmentado"] = p7
    participantes["B7_BenYahia2016_quiebre_segmentado"] = []  # 0 fitted parameters

    orden = ["B0_calendario (referencia del protocolo)", "B1_Zalai2015_receta_pH_T",
             "B2_Li2026_pH", "B3_Okamura2024a_O2_glutamina", "B4_Kotidis2019_freno_lactato",
             "B5_Sietaram2025_glucosa", "B6_Torres2024_glutamina",
             "B7_BenYahia2016_quiebre_segmentado", "B8_este_trabajo_4var",
             "B9_este_trabajo_23var"]

    filas = []
    for k in orden:
        cols = participantes[k]
        npar = len(cols) + 1 if cols else 0
        p = pred[k]
        comun, _ = s27.auc_dentro_del_dia(pp4, p[tarde])
        ic = s27.ic_auc_dentro_del_dia(pp4, p[tarde])
        todos, _ = s27.auc_dentro_del_dia(pp4, dentro[k][tarde])
        filas.append({
            "participante": k,
            "n_parametros": npar,
            "eventos_por_parametro": round(n_ev / npar, 2) if npar else np.nan,
            "auc_dia4mas": roc_auc_score(y[tarde], p[tarde]),
            "auc_dentro_del_dia_fuera_de_fold": comun,
            "ic_bajo": ic[0], "ic_alto": ic[1],
            "auc_dentro_del_dia_todos_los_datos": todos,
            "sesgo_de_exclusion": todos - comun,
        })
    res = pd.DataFrame(filas)

    ref = "B9_este_trabajo_23var"
    difs = []
    for k in orden:
        if k == ref:
            continue
        _, ic = c15.bootstrap_auc(pp4, pred[k][tarde], pred[ref][tarde], n=N_BOOT)
        d = roc_auc_score(y[tarde], pred[ref][tarde]) - roc_auc_score(y[tarde], pred[k][tarde])
        difs.append({"comparacion": f"{ref} - {k}", "dif_auc_dia4mas": d,
                     "ic_bajo": ic[0], "ic_alto": ic[1],
                     "ic_excluye_0": bool(ic[0] > 0 or ic[1] < 0)})
    difs = pd.DataFrame(difs)

    print(f"{len(pp)} rows, {pp['cult'].nunique()} cultures, {n_ev} events\n")
    print("=== Benchmark: published hypotheses under the same frozen protocol ===")
    print(res.round(4).to_string(index=False))
    print("\n=== Differences against the full model (95% CI, bootstrap of cultures) ===")
    print(difs.round(4).to_string(index=False))

    res.round(5).to_csv(TABLAS / "31_benchmark_externos.csv", index=False)
    difs.round(5).to_csv(TABLAS / "31_benchmark_difs.csv", index=False)
    print(f"\nWritten to {TABLAS}/31_benchmark_externos.csv and 31_benchmark_difs.csv")


if __name__ == "__main__":
    main()
