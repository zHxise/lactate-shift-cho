"""27 - Parsimony ladder, common metric and the rival that only looks at pH.

WHY THIS SCRIPT

Three objections that the manuscript did not answer:

1. "The model has 23 coefficients and 100 events (EPV ~ 4.3). With day-3 VCD
   explaining R2 = 0.46 of the shift day and an odds ratio of 15, most likely the
   model is in practice 'day + VCD'. The missing rival is not day only: it is
   day + VCD."
   -> Parsimony ladder: one variable is added at a time and how much each step
      contributes is measured, with the same protocol as script 15.

2. "The abstract compares 0.898 out of fold against 0.727 in sample. They are two
   different protocols."
   -> Common metric: within-day AUC, weighted by events. The calendar does not
      inflate it. A model that only knows the day produces the SAME prediction
      for all cultures at risk that day, so its true value is exactly 0.5. Any
      departure from 0.5 in the out-of-fold version is exclusion bias and nothing
      else, so this metric also serves as a METER of the bias: here it measures
      it as 0.5 - 0.178 = 0.322 AUC points.

3. "Li et al. (2026) detect the switch automatically with pH and feeding. If pH
   is enough, the full model is superfluous."
   -> pH rival: day + pH + daily change of pH. It is the closest one can get to
      Li with this dataset (there is daily pH, there is no feeding regime). It is
      not their model: it is their SIGNAL, evaluated here with the same
      protocol. If that rival catches up with the full model, the contribution of
      the rest of the measurements does not hold.

All of this is POST HOC, requested in review. It was not in any previous
protocol.

4. "The figures of the references table do not come from any file of the
   repository."
   -> They are recomputed here, with the same protocol and the same run: the two
      references based on measured lactate and the gradient boosting, so that the
      whole table of the manuscript is reproducible with a single script.

OUTPUT
   outputs/tablas/27_parsimonia.csv
   outputs/tablas/27_metrica_comun.csv

NOTE. The figures quoted in this header are those that motivated the script,
computed with scikit-learn 1.7.2. The current ones (1.9.1) are in the output
tables and in the README.

Run:  python analysis/27_parsimonia_y_rivales.py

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


def auc_dentro_del_dia(pp: pd.DataFrame, p: np.ndarray) -> tuple:
    """AUC computed WITHIN each day and averaged with weight = events of that day.

    Why it is the common metric the review asked for: it compares with each other the
    cultures that are still at risk that day. The calendar is constant within a day,
    so a model that only knows the day predicts the same for all and its true AUC is
    exactly 0.5 (ties in all pairs).

    Out of fold that stops holding, and not because the model learns anything: each
    split trains without the evaluated culture, its event leaves the frequency of
    that day and its risk goes down. That is why the out-of-fold version of this
    metric measures exclusion bias in pure form. Both are reported: the all-data one
    (0.5 for the rival, by construction) and the out-of-fold one.
    """
    d = pp.assign(p=p)
    num = den = 0.0
    detalle = []
    for dia, g in d.groupby("dia"):
        if g["y"].nunique() < 2:
            continue
        a = roc_auc_score(g["y"], g["p"])
        n_ev = int(g["y"].sum())
        detalle.append({"dia": int(dia), "eventos": n_ev, "en_riesgo": len(g), "auc": a})
        num += a * n_ev
        den += n_ev
    return num / den, pd.DataFrame(detalle)


def ic_auc_dentro_del_dia(pp, p, n=N_BOOT):
    """CI of the common metric resampling whole cultures."""
    rng = np.random.default_rng(SEED)
    cultivos = pp["cult"].unique()
    idx = {c: np.where(pp["cult"].to_numpy() == c)[0] for c in cultivos}
    vals = []
    for _ in range(n):
        filas = np.concatenate([idx[c] for c in rng.choice(cultivos, len(cultivos), replace=True)])
        b = pp.iloc[filas]
        try:
            v, _ = auc_dentro_del_dia(b, p[filas])
        except ValueError:
            continue
        if np.isfinite(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5])


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = est.persona_periodo(raw_l, et, adelanto=1)

    # daily change of pH: the signal Li et al. (2026) use to detect the switch
    pp = pp.sort_values(["cult", "dia"]).reset_index(drop=True)
    pp["dph"] = pp.groupby("cult")["ph"].diff()

    # lactate measured up to today: only for the references, never for the model
    lac = (raw_l.sort_values("day").set_index(["cult", "day"])["[Lactate]"])
    pp["lactato"] = [lac.get((c, d), np.nan) for c, d in zip(pp["cult"], pp["dia"])]
    pp["lactato"] = pp.groupby("cult")["lactato"].ffill()
    pp["dlactato"] = pp.groupby("cult")["lactato"].diff()

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    mediciones = list(est.MEDICIONES.values()) + ["dvcd"]

    escalera = {
        "R0_dia": dia,
        "P1_dia_vcd": dia + ["vcd"],
        "P2_dia_vcd_dvcd": dia + ["vcd", "dvcd"],
        "P3_dia_vcd_dvcd_ph": dia + ["vcd", "dvcd", "ph"],
        "R_pH_solo": dia + ["ph", "dph"],
        "M3_completo": dia + receta + mediciones,
        # references based on measured lactate (those of the manuscript table)
        "Ref_dia_lactato": dia + ["lactato", "dlactato"],
        "M3_mas_lactato": dia + receta + mediciones + ["lactato", "dlactato"],
    }

    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    y = pp["y"].to_numpy()
    n_ev = int(y.sum())
    pred = {k: c15.predicciones_fuera_de_fold(pp, v) for k, v in escalera.items()}
    # same variables, fitted with ALL cultures: without exclusion bias, but
    # optimistic for models with many variables. Only to measure the bias.
    dentro = {k: c15.modelo_robusto().fit(pp[v], pp["y"]).predict_proba(pp[v])[:, 1]
              for k, v in escalera.items()}

    filas = []
    for k, cols in escalera.items():
        p = pred[k]
        comun, _ = auc_dentro_del_dia(pp[tarde].reset_index(drop=True), p[tarde])
        ic_comun = ic_auc_dentro_del_dia(pp[tarde].reset_index(drop=True), p[tarde])
        filas.append({
            "modelo": k, "n_parametros": len(cols) + 1,
            "eventos_por_parametro": round(n_ev / (len(cols) + 1), 2),
            "auc_dia4mas": roc_auc_score(y[tarde], p[tarde]),
            "auc_todas": roc_auc_score(y, p),
            "auc_dentro_del_dia": comun,
            "auc_dentro_ic_bajo": ic_comun[0], "auc_dentro_ic_alto": ic_comun[1],
            "auc_dentro_del_dia_todos_los_datos": auc_dentro_del_dia(
                pp[tarde].reset_index(drop=True), dentro[k][tarde])[0],
            "brier_todas": float(np.mean((p - y) ** 2)),
        })
    res = pd.DataFrame(filas)

    # paired differences between consecutive steps and against the full model
    pp4 = pp[tarde].reset_index(drop=True)
    orden = list(escalera)
    pares = [(orden[i], orden[i - 1]) for i in range(1, 4)]          # steps
    pares += [("M3_completo", "P3_dia_vcd_dvcd_ph"), ("M3_completo", "P1_dia_vcd"),
              ("M3_completo", "R_pH_solo"), ("R_pH_solo", "R0_dia"),
              ("M3_completo", "Ref_dia_lactato"), ("M3_mas_lactato", "M3_completo"),
              ("P3_dia_vcd_dvcd_ph", "R_pH_solo"), ("P3_dia_vcd_dvcd_ph", "Ref_dia_lactato")]
    difs = []
    for a, b in pares:
        _, ic = c15.bootstrap_auc(pp4, pred[b][tarde], pred[a][tarde], n=N_BOOT)
        difs.append({"comparacion": f"{a} - {b}",
                     "dif_auc_dia4mas": roc_auc_score(y[tarde], pred[a][tarde]) - roc_auc_score(y[tarde], pred[b][tarde]),
                     "ic_bajo": ic[0], "ic_alto": ic[1],
                     "ic_excluye_0": bool(ic[0] > 0 or ic[1] < 0)})
    difs = pd.DataFrame(difs)

    print(f"{len(pp)} rows, {pp['cult'].nunique()} cultures, {n_ev} events\n")
    print("=== Parsimony ladder (out-of-fold AUC, days >= 4) ===")
    print(res.round(4).to_string(index=False))
    print("\n=== Paired differences (95% CI by bootstrap of cultures) ===")
    print(difs.round(4).to_string(index=False))

    res.round(5).to_csv(TABLAS / "27_parsimonia.csv", index=False)
    difs.round(5).to_csv(TABLAS / "27_metrica_comun.csv", index=False)

    sesgo = res.set_index("modelo").loc["R0_dia"]
    print(f"\nExclusion bias measured with the common metric: "
          f"{sesgo['auc_dentro_del_dia_todos_los_datos']:.3f} with all data "
          f"(0.5 by construction) against {sesgo['auc_dentro_del_dia']:.3f} out of fold.")
    print("\nReading:")
    d = difs.set_index("comparacion")
    if d.loc["M3_completo - P1_dia_vcd", "ic_excluye_0"]:
        print("  The full model beats 'day + VCD': the other measurements contribute.")
    else:
        print("  The full model does NOT clearly beat 'day + VCD': it must be said that")
        print("  in practice the model is day + VCD and present the parsimonious one.")
    if d.loc["M3_completo - R_pH_solo", "ic_excluye_0"]:
        print("  The full model beats the rival that only looks at pH (the signal of Li 2026).")
    else:
        print("  The pH rival CATCHES UP with the full model: pH is enough, as Li 2026 suggests.")
    print(f"\nTables in {TABLAS}")
    print("POST HOC analysis requested in review.")


if __name__ == "__main__":
    main()
