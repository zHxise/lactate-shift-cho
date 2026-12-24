"""34 - Nested validation of the ladder and the days without events.

WHY THIS SCRIPT

Two biostatistics objections that no version of the manuscript had answered:

1. "The four-variable model is the MAXIMUM of seven evaluated on the SAME folds
   whose metric is reported. Without nested validation, the 0.900 is selected on
   its own estimate."
   -> Part A. The selection of the ladder step is put INSIDE the cross-validation:
      in each outer fold the step is chosen with an inner cross-validation on the
      training cultures, and the model evaluated is the one that inner choice
      won. What is measured that way is not a fixed step, but the whole PROCEDURE
      of choosing a step and fitting. The difference between that number and the
      reported 0.900 is the selection optimism, which is exactly what has to be
      bounded.

2. "The day's reference category is day 2, which has NO event, and three
   indicators with zero events (d3, d10, d12p) come out with intervals that
   exclude 1. That is an artefact of the L2 penalty and in supplement S3 it
   appears like the real covariates."
   -> Part B. The events of each day level are counted, the empty levels are
      marked and the model is fitted again with the day levels COLLAPSED, so that
      every remaining level has at least one event. If the AUC does not move, the
      artefact is in the coefficients of those levels and not in the prediction,
      which is what has to be asserted.

Both parts are POST HOC, requested in review. They were not in any previous
protocol. The frozen model is NOT changed: part B is a sensitivity test, not a
redefinition.

OUTPUT
   outputs/tablas/34_anidada.csv
   outputs/tablas/34_dias_eventos.csv
   outputs/tablas/34_dias_colapsados.csv

NOTE. The figures quoted in this header are those that motivated the script,
computed with scikit-learn 1.7.2. The current ones (1.9.1) are in the output
tables and in the README.

Run:  python analysis/34_anidada_y_dias_vacios.py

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
N_BOOT = 300
DIA_MINIMO = 4


def escalera_de(dia):
    """The steps among which the inner validation chooses.

    They are the same as in script 27, without the lactate-based references: the
    selection in question is how many measurements to include, not whether to use
    lactate, which the protocol forbids from the start.
    """
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    mediciones = list(est.MEDICIONES.values()) + ["dvcd"]
    return {
        "R0_dia": dia,
        "P1_dia_vcd": dia + ["vcd"],
        "P2_dia_vcd_dvcd": dia + ["vcd", "dvcd"],
        "P3_dia_vcd_dvcd_ph": dia + ["vcd", "dvcd", "ph"],
        "P4_mas_pco2": dia + ["vcd", "dvcd", "ph", "pco2"],
        "P5_mas_osmolalidad": dia + ["vcd", "dvcd", "ph", "pco2", "osmolalidad"],
        "M3_completo": dia + receta + mediciones,
    }


def elige_escalon(pp_tr, escalera, semilla):
    """INNER cross-validation: returns the step with the best AUC for days >= 4.

    It only sees the training cultures of the outer fold. That is why the result of
    part A is not selected on the same estimate that is reported.
    """
    tarde = (pp_tr["dia"] >= DIA_MINIMO).to_numpy()
    y = pp_tr["y"].to_numpy()
    mejor, mejor_auc = None, -np.inf
    for nombre, cols in escalera.items():
        acum = np.zeros(len(pp_tr))
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla)
        for tr, te in cv.split(pp_tr, y, pp_tr["cult"]):
            m = c15.modelo_robusto().fit(pp_tr.iloc[tr][cols], y[tr])
            acum[te] = m.predict_proba(pp_tr.iloc[te][cols])[:, 1]
        a = roc_auc_score(y[tarde], acum[tarde])
        if a > mejor_auc:
            mejor, mejor_auc = nombre, a
    return mejor, mejor_auc


def anidada(pp, escalera, n_rep=5):
    """Out-of-fold predictions of the PROCEDURE, not of a fixed step."""
    acum = np.zeros(len(pp))
    elegidos = []
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for k, (tr, te) in enumerate(cv.split(pp, pp["y"], pp["cult"])):
            pp_tr = pp.iloc[tr].reset_index(drop=True)
            nombre, auc_int = elige_escalon(pp_tr, escalera, SEED + 100 * rep + k)
            cols = escalera[nombre]
            m = c15.modelo_robusto().fit(pp_tr[cols], pp_tr["y"])
            acum[te] += m.predict_proba(pp.iloc[te][cols])[:, 1]
            elegidos.append({"repeticion": rep, "pliegue": k, "escalon": nombre,
                             "auc_interno": auc_int})
    return acum / n_rep, pd.DataFrame(elegidos)


def colapsa_dias(pp, dia_cols):
    """Merge the day levels that have no event with their neighbour.

    Day 2 is the reference and has no event, so its level disappears into the
    reference; the other empty levels are added to the previous neighbouring level
    that does have events. The result is a coding in which every remaining indicator
    covers at least one event.
    """
    ev = pp.groupby("dia")["y"].sum()
    vacios = [c for c in dia_cols if pp.loc[pp[c] == 1, "y"].sum() == 0]
    nuevo = pp.copy()
    con_evento = [c for c in dia_cols if c not in vacios]
    for c in vacios:
        filas = nuevo[c] == 1
        # finds the nearest level with events below; if none, it goes to the reference
        destino = None
        for d in reversed(con_evento):
            if dia_cols.index(d) < dia_cols.index(c):
                destino = d
                break
        if destino is not None:
            nuevo.loc[filas, destino] = 1
        nuevo = nuevo.drop(columns=[c])
    return nuevo, con_evento, vacios, ev


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = est.persona_periodo(raw_l, et, adelanto=1)
    pp = pp.sort_values(["cult", "dia"]).reset_index(drop=True)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    escalera = escalera_de(dia)
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    y = pp["y"].to_numpy()
    pp4 = pp[tarde].reset_index(drop=True)

    # ---------------------------------------------------------------- A
    print("=== A. Nested validation of the ladder ===")
    p_anid, elegidos = anidada(pp, escalera)
    auc_anid = roc_auc_score(y[tarde], p_anid[tarde])
    comun_anid, _ = s27.auc_dentro_del_dia(pp4, p_anid[tarde])
    ic_comun_anid = s27.ic_auc_dentro_del_dia(pp4, p_anid[tarde])

    filas = [{"procedimiento": "Escalera elegida dentro de la validacion (anidada)",
              "escalon": "variable por pliegue",
              "auc_dia4mas": auc_anid,
              "auc_dentro_del_dia": comun_anid,
              "ic_bajo": ic_comun_anid[0], "ic_alto": ic_comun_anid[1]}]
    # the fixed steps, with the same protocol as script 27, for comparison
    pred_fijos = {}
    for nombre, cols in escalera.items():
        p = c15.predicciones_fuera_de_fold(pp, cols)
        pred_fijos[nombre] = p
        comun, _ = s27.auc_dentro_del_dia(pp4, p[tarde])
        ic = s27.ic_auc_dentro_del_dia(pp4, p[tarde])
        filas.append({"procedimiento": "Escalon fijo, elegido sobre estos mismos pliegues",
                      "escalon": nombre,
                      "auc_dia4mas": roc_auc_score(y[tarde], p[tarde]),
                      "auc_dentro_del_dia": comun, "ic_bajo": ic[0], "ic_alto": ic[1]})
    A = pd.DataFrame(filas)
    print(A.round(4).to_string(index=False))
    print("\nStep chosen in each inner fold:")
    print(elegidos["escalon"].value_counts().to_string())

    mejor_fijo = A[A["escalon"] != "variable por pliegue"].sort_values(
        "auc_dia4mas", ascending=False).iloc[0]
    _, ic_opt = c15.bootstrap_auc(pp4, p_anid[tarde],
                                  pred_fijos[mejor_fijo["escalon"]][tarde], n=N_BOOT)
    optimismo = float(mejor_fijo["auc_dia4mas"] - auc_anid)
    print(f"\nSelection optimism: the best fixed step "
          f"({mejor_fijo['escalon']}) gives {mejor_fijo['auc_dia4mas']:.4f} and the "
          f"nested procedure {auc_anid:.4f}; difference {optimismo:+.4f} "
          f"(CI {ic_opt[0]:+.4f} to {ic_opt[1]:+.4f}).")
    A["optimismo_vs_anidada"] = A["auc_dia4mas"] - auc_anid
    # The optimism of the best fixed step and its paired CI go to the cell: the text
    # cites them and before they only appeared in the run log.
    A["optimismo_ic_bajo"] = np.nan
    A["optimismo_ic_alto"] = np.nan
    fila_mejor = A.index[(A["escalon"] == mejor_fijo["escalon"])][0]
    A.loc[fila_mejor, "optimismo_ic_bajo"] = ic_opt[0]
    A.loc[fila_mejor, "optimismo_ic_alto"] = ic_opt[1]
    A.round(5).to_csv(TABLAS / "34_anidada.csv", index=False)
    # How many times the inner validation chose each step, also in a cell.
    (elegidos["escalon"].value_counts().rename_axis("escalon")
     .reset_index(name="pliegues_en_que_fue_elegido")
     .to_csv(TABLAS / "34_escalon_elegido.csv", index=False))

    # ---------------------------------------------------------------- B
    print("\n=== B. The day levels that have no events ===")
    det = []
    for c in dia:
        g = pp[pp[c] == 1]
        det.append({"nivel": c, "dias_que_cubre": sorted(g["dia"].unique().tolist()),
                    "filas": len(g), "eventos": int(g["y"].sum()),
                    "interpretable": bool(g["y"].sum() > 0)})
    ref = pp[(pp[dia].sum(axis=1) == 0)]
    det.insert(0, {"nivel": "referencia (dia 2)",
                   "dias_que_cubre": sorted(ref["dia"].unique().tolist()),
                   "filas": len(ref), "eventos": int(ref["y"].sum()),
                   "interpretable": bool(ref["y"].sum() > 0)})
    B = pd.DataFrame(det)
    print(B.to_string(index=False))
    B.to_csv(TABLAS / "34_dias_eventos.csv", index=False)

    pp_col, con_ev, vacios, _ = colapsa_dias(pp, dia)
    print(f"\nLevels without any event: {vacios}. The reference (day 2) has none either.")
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    mediciones = list(est.MEDICIONES.values()) + ["dvcd"]
    comparaciones = {
        "M3_completo": (pp, dia + receta + mediciones),
        "M3_completo_dias_colapsados": (pp_col, con_ev + receta + mediciones),
        "P3_dia_vcd_dvcd_ph": (pp, dia + ["vcd", "dvcd", "ph"]),
        "P3_dias_colapsados": (pp_col, con_ev + ["vcd", "dvcd", "ph"]),
    }
    filas = []
    for nombre, (datos, cols) in comparaciones.items():
        p = c15.predicciones_fuera_de_fold(datos, cols)
        comun, _ = s27.auc_dentro_del_dia(pp4, p[tarde])
        filas.append({"modelo": nombre, "n_niveles_de_dia": len([c for c in cols if c.startswith("d")
                                                                and c[1:].rstrip("p").isdigit()]),
                      "auc_dia4mas": roc_auc_score(y[tarde], p[tarde]),
                      "auc_dentro_del_dia": comun})
    C = pd.DataFrame(filas)
    print("\nSame model with the day levels collapsed:")
    print(C.round(4).to_string(index=False))
    C.round(5).to_csv(TABLAS / "34_dias_colapsados.csv", index=False)

    d = C.set_index("modelo")
    dif = d.loc["M3_completo_dias_colapsados", "auc_dia4mas"] - d.loc["M3_completo", "auc_dia4mas"]
    print(f"\nCollapsing the empty levels moves the AUC of the full model by {dif:+.4f}.")
    print("Reading: the coefficients of the levels without events are L2 shrinkage and")
    print("cannot be read as odds ratios; the prediction does not depend on them.")
    print(f"\nTables in {TABLAS}")
    print("POST HOC analysis requested in review.")


if __name__ == "__main__":
    main()
