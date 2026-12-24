"""37 - Two errors caught by the review: the dilution figure and the average across
     folds.

WHY THIS SCRIPT

A. THE DILUTION FIGURE IS CORRECT, BUT THE REPOSITORY LEADS TO MISREADING IT.

   Reading the CSV it is easy to conclude that the README and the manuscript are
   wrong when they say "with an assumed dilution of 2% per day, 98 of 100 shift
   days do not change; with 5%, 90 of 100". That comes from reading
   `shift_por_tasa_resumen.csv`, whose column `mismo_dia` says 53 and 41.

   The figure of the text is the correct one and comes from
   `etiquetas_evento_tasa.csv`, which is the manuscript label: the rate day
   ALREADY ADJUSTED to the raw maximum. There `dia_D0.02` coincides with
   `dia_D0.00` in 98 of 100 cultures and `dia_D0.05` in 90 of 100. This is
   checked again below.

   What is wrong is the repository, because it leads to that reading:

   1. Two files with almost the same name hold different quantities.
      `shift_por_tasa.csv` has `dia_q_D*`, the rate day WITHOUT the adjustment to
      the raw maximum, which is an intermediate step and not the article label.
   2. The columns that were called `mismo_dia` and `a_1_dia` (now
      `mismo_dia_que_concentracion` and `a_1_dia_de_concentracion`, renamed in
      script 10 for this reason) do not compare each dilution against the version
      without dilution, which is what their names suggest: they compare the rate
      day against the CONCENTRATION day, which is another definition. That is why
      with 0% dilution `mismo_dia` is already 60 and not 103: what they measure
      is not dilution, it is the change of definition.

   So this part corrects no figure. It computes the sensitivity to dilution on
   both definitions separately, so that neither of the two readings is left
   without a number, and states which is which.

B. THE AVERAGE ACROSS FOLDS (Parker, Gunter and Bedo 2007).

   The within-day AUC is computed today on the out-of-fold predictions of the 25
   splits already CONCATENATED. Parker et al., the article this work cites as the
   source of the stratification bias, concludes that the bias comes from pooling
   that way and that averaging the AUC of each fold avoids it. The manuscript
   never reports the averaged version, so it cannot be known how much of the
   0.322 is that.

   Here both are computed for the full model and for the calendar rival: the
   pooled one (the one the manuscript reports) and the per-fold average, with the
   AUC computed within each day WITHIN each fold and averaged with event weight.
   If the calendar rival gives 0.5 when averaging per fold, the bias is an effect
   of concatenation and it must be said in those words.

OUTPUT
   outputs/tablas/37_dilucion.csv
   outputs/tablas/37_promedio_por_pliegue.csv

NOTE. The figures quoted in this header are those that motivated the script,
computed with scikit-learn 1.7.2. The current ones (1.9.1) are in the output
tables and in the README.

Run:  python analysis/37_dilucion_y_promedio_por_pliegue.py

Developed by Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
s27 = import_module("27_parsimonia_y_rivales")

SEED = 0
DIA_MINIMO = 4
N_REP = 5


def auc_dentro_del_dia_en(sub):
    """Within-day AUC, averaged with event weight, on a subset.

    It is separated from that of script 27 so it can be applied to ONE fold at a
    time. Returns (auc, events_used): days without both outcomes do not count, so the
    total weight is not the number of events of the subset.
    """
    num = den = 0.0
    for _, g in sub.groupby("dia"):
        if g["y"].nunique() < 2:
            continue
        n_ev = int(g["y"].sum())
        num += roc_auc_score(g["y"], g["p"]) * n_ev
        den += n_ev
    return (num / den if den else np.nan), den


def parte_a():
    """Dilution, on both definitions, saying which is which."""
    print("=== A. How much the assumed dilution moves the shift day ===")
    filas = []

    # 1. The manuscript label: rate day adjusted to the raw maximum.
    #    This is where the 98 and the 90 of the README come from, and they are checked here.
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    et = et[~et["excluir"]]
    print("  On the manuscript label (rate day adjusted to the raw maximum):")
    for tasa in ("0.02", "0.05"):
        j = et[[f"dia_D{tasa}", "dia_D0.00"]].dropna()
        a, b = j.iloc[:, 0], j.iloc[:, 1]
        filas.append({
            "definicion": "etiqueta_del_manuscrito",
            "dilucion_por_dia": float(tasa),
            "cultivos_con_dia_en_ambas": len(j),
            "mismo_dia": int((a == b).sum()),
            "dentro_de_un_dia": int((a - b).abs().le(1).sum()),
            "dif_maxima": float((a - b).abs().max()),
        })
        print(f"    {float(tasa):.0%}: same day {filas[-1]['mismo_dia']} of {len(j)}, "
              f"within one day {filas[-1]['dentro_de_un_dia']} of {len(j)}")

    # 2. The intermediate step without the adjustment, which is what leads to the error.
    d = pd.read_csv(TABLAS / "shift_por_tasa.csv")
    d = d[~d["excluir"]]
    base = d["dia_q_D0.00"]
    print("  On the intermediate step without the adjustment (dia_q_*), which is NOT the label:")
    for tasa in ("0.01", "0.02", "0.03", "0.05"):
        j = pd.concat([base, d[f"dia_q_D{tasa}"]], axis=1).dropna()
        a, b = j.iloc[:, 0], j.iloc[:, 1]
        filas.append({
            "definicion": "paso_intermedio_sin_ajuste",
            "dilucion_por_dia": float(tasa),
            "cultivos_con_dia_en_ambas": len(j),
            "mismo_dia": int((a == b).sum()),
            "dentro_de_un_dia": int((a - b).abs().le(1).sum()),
            "dif_maxima": float((b - a).abs().max()),
        })
        print(f"    {float(tasa):.0%}: same day {filas[-1]['mismo_dia']} of {len(j)}, "
              f"within one day {filas[-1]['dentro_de_un_dia']} of {len(j)}")

    # 3. What the columns of the summary really measure, to leave it written.
    j = pd.concat([d["dia_conc"], base], axis=1).dropna()
    iguales = int((j.iloc[:, 0] == j.iloc[:, 1]).sum())
    print(f"  And what the summary measures: the rate day without dilution coincides with the "
          f"concentration day in {iguales} of {len(j)} cultures. That discrepancy is the "
          f"change of definition, not dilution.")

    out = pd.DataFrame(filas)
    out.to_csv(TABLAS / "37_dilucion.csv", index=False)
    return out


def parte_b():
    """The within-day AUC: pooled across folds versus averaged per fold."""
    print("\n=== B. Pooling the folds versus averaging them (Parker et al. 2007) ===")
    raw = cargar("Raw Data")
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    raw_l, _ = c15.qc_gases(raw)
    pp = est.persona_periodo(raw_l, et, adelanto=1).sort_values(
        ["cult", "dia"]).reset_index(drop=True)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    completo = dia + receta + list(est.MEDICIONES.values()) + ["dvcd"]
    modelos = {"completo": completo, "calendario": dia}

    filas = []
    for nombre, cols in modelos.items():
        # Pooled: the 25 splits concatenated, which is what the manuscript reports. It is
        # recomputed here so that both come from the same run.
        p_agrupada = c15.predicciones_fuera_de_fold(pp, cols, n_rep=N_REP)
        sub = pp.assign(p=p_agrupada)
        sub = sub[sub["dia"] >= DIA_MINIMO]
        auc_agr, _ = auc_dentro_del_dia_en(sub)

        # Averaged: the AUC of each fold separately, on its own held-out cultures, and
        # averaged with the weight of the events that fold could use.
        num = den = 0.0
        por_pliegue = []
        for rep in range(N_REP):
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
            for tr, te in cv.split(pp, pp["y"], pp["cult"]):
                m = c15.modelo_robusto().fit(pp.iloc[tr][cols], pp.iloc[tr]["y"])
                g = pp.iloc[te].assign(p=m.predict_proba(pp.iloc[te][cols])[:, 1])
                g = g[g["dia"] >= DIA_MINIMO]
                a, ev = auc_dentro_del_dia_en(g)
                if np.isfinite(a) and ev:
                    por_pliegue.append(a)
                    num += a * ev
                    den += ev
        auc_prom = num / den
        filas.append({
            "modelo": nombre,
            "auc_dentro_del_dia_agrupada": round(auc_agr, 4),
            "auc_dentro_del_dia_promediada": round(auc_prom, 4),
            "diferencia": round(auc_prom - auc_agr, 4),
            "pliegues_con_auc": len(por_pliegue),
            "auc_por_pliegue_min": round(float(np.min(por_pliegue)), 4),
            "auc_por_pliegue_max": round(float(np.max(por_pliegue)), 4),
        })
        print(f"  {nombre}: pooled {auc_agr:.4f}, averaged per fold "
              f"{auc_prom:.4f} (difference {auc_prom - auc_agr:+.4f}), "
              f"{len(por_pliegue)} folds with defined AUC")

    out = pd.DataFrame(filas)
    cal = out[out["modelo"] == "calendario"].iloc[0]
    print(f"\n  Reading: the calendar rival goes from {cal['auc_dentro_del_dia_agrupada']:.4f} "
          f"pooled to {cal['auc_dentro_del_dia_promediada']:.4f} averaging per fold, "
          f"against the 0.5 it must get by construction.")
    print("  That is, the measured bias "
          + ("DOES" if abs(cal["auc_dentro_del_dia_promediada"] - 0.5)
             < abs(cal["auc_dentro_del_dia_agrupada"] - 0.5) / 2 else "does NOT")
          + " disappear when averaging, which is what Parker et al. prescribe.")
    out.to_csv(TABLAS / "37_promedio_por_pliegue.csv", index=False)
    return out


def main() -> None:
    parte_a()
    parte_b()
    print("\nWritten: outputs/tablas/37_dilucion.csv, 37_promedio_por_pliegue.csv")


if __name__ == "__main__":
    main()
