"""41 - The figures of the main comparison, the order of the ladder and reversibility.

WHY THIS SCRIPT

Four objections that remained open after v18:

A. "The figures that support the main comparison are not in outputs/." The 0.727
   and the +0.171 of section 3.2, the model without pH, pCO2 or osmolality, the
   improvements by volume group and the intervals of Table 2 came from
   calculations that were never saved. Here they are recomputed with the
   functions of script 15 (1000 replicates, seed 0) and saved.

B. "The nesting of script 34 chooses the cut, not the order." The order of the
   ladder (VCD, its change, pH, pCO2, osmolality) was set by script 27, which is
   later than the coefficients of the full model. The expensive part of searching
   for variables is the order, so here it is nested too: in each outer fold a
   complete forward selection is done with the training cultures only. The size
   is fixed in advance (day and three variables, like the four-variable model) so
   as not to add another search.

C. "The variation between repetitions is not reported." The bootstrap CI
   resamples cultures over ONE already averaged prediction; it does not see how
   much the result changes when the split changes. Here the AUC of each of the 5
   repetitions is computed separately.

D. "The switch is monotone and cannot represent re-production." The number of
   re-productions of script 16 that fall inside the kinetics window is counted.

POST HOC verification analysis. It changes neither the model nor the label.

OUTPUT
   outputs/tablas/41_comparacion_principal.csv
   outputs/tablas/41_auc_por_dia_ic.csv
   outputs/tablas/41_orden_anidado.csv
   outputs/tablas/41_orden_elegido.csv
   outputs/tablas/41_repeticiones.csv
   outputs/tablas/41_reversibilidad_en_ventana.csv

Needs scripts 10, 11, 16 and 40 beforehand.
NOTE. The figures quoted in this header are those that motivated the script,
computed with scikit-learn 1.7.2. The current ones (1.9.1) are in the output
tables and in the README.

Run:  python analysis/41_comparacion_principal_y_orden.py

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
N_VARIABLES = 3        # besides the day: the size of the four-variable model


def auc_tarde(pp, p):
    t = (pp["dia"] >= DIA_MINIMO).to_numpy()
    return roc_auc_score(pp["y"].to_numpy()[t], np.asarray(p)[t])


# ---------------------------------------------------------------- A
def fila(nombre, pp, p_ref, p_mod, subconjunto):
    """AUC of the two models and their difference, with CI by bootstrap of cultures."""
    q = pp[subconjunto].reset_index(drop=True)
    a, b = p_ref[subconjunto], p_mod[subconjunto]
    ic, ic_dif = c15.bootstrap_auc(q, a, b)
    y = q["y"]
    return {"comparacion": nombre, "filas": len(q), "cultivos": q["cult"].nunique(), "eventos": int(y.sum()),
            "auc_referencia": roc_auc_score(y, a), "auc_modelo": roc_auc_score(y, b),
            "ic_bajo": ic[0], "ic_alto": ic[1],
            "diferencia": roc_auc_score(y, b) - roc_auc_score(y, a),
            "dif_ic_bajo": ic_dif[0], "dif_ic_alto": ic_dif[1]}


def grupo_fuera(pp, cols, grupo):
    """Trains without the volume group and predicts only on it."""
    te = (pp["grupo"] == grupo).to_numpy()
    p = np.full(len(pp), np.nan)
    p[te] = c15.modelo_robusto().fit(pp.loc[~te, cols], pp.loc[~te, "y"]).predict_proba(pp.loc[te, cols])[:, 1]
    return p


# ---------------------------------------------------------------- B
def adelante(pp_tr, dia, bloques, semilla):
    """Forward selection: each time adds the variable that most raises the inner AUC."""
    y = pp_tr["y"].to_numpy()
    cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla).split(pp_tr, y, pp_tr["cult"]))
    elegidas = []
    for _ in range(N_VARIABLES):
        mejor = None
        for v in bloques:
            if v in elegidas:
                continue
            cols, p = dia + elegidas + [v], np.zeros(len(pp_tr))
            for tr, te in cv:
                p[te] = c15.modelo_robusto().fit(pp_tr.iloc[tr][cols], y[tr]).predict_proba(pp_tr.iloc[te][cols])[:, 1]
            a = auc_tarde(pp_tr, p)
            if mejor is None or a > mejor[1]:
                mejor = (v, a)
        elegidas.append(mejor[0])
    return elegidas


def por_repeticion(pp, cols):
    """One out-of-fold prediction per repetition, with the splits of script 15."""
    for rep in range(5):
        p = np.zeros(len(pp))
        for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep).split(pp, pp["y"], pp["cult"]):
            p[te] = c15.modelo_robusto().fit(pp.iloc[tr][cols], pp.iloc[tr]["y"]).predict_proba(pp.iloc[te][cols])[:, 1]
        yield rep, p


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = est.persona_periodo(raw_l, et, adelanto=1).reset_index(drop=True)
    pp1 = est.persona_periodo(raw_l, et, adelanto=2).reset_index(drop=True)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    med = list(est.MEDICIONES.values()) + ["dvcd"]
    m3 = dia + receta + med
    sin_ph = [c for c in m3 if c not in ("ph", "pco2", "osmolalidad")]
    cuatro = dia + ["vcd", "dvcd", "ph"]
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    todas = np.ones(len(pp), bool)

    p0, p3, p_sin, p4 = (c15.predicciones_fuera_de_fold(pp, c) for c in (dia, m3, sin_ph, cuatro))
    # the most demanding rival: day only, fitted with all cultures
    p0_todos = c15.modelo_robusto().fit(pp[dia], pp["y"]).predict_proba(pp[dia])[:, 1]

    # ---------------------------------------------------------------- A
    filas = [fila("completo contra dia solo, fuera de fold, dias >= 4", pp, p0, p3, tarde),
             fila("completo contra dia solo ajustado con todos, dias >= 4 (principal)", pp, p0_todos, p3, tarde),
             fila("completo contra dia solo, fuera de fold, todas las filas", pp, p0, p3, todas),
             fila("completo contra dia solo ajustado con todos, todas las filas", pp, p0_todos, p3, todas),
             fila("sin pH, pCO2 ni osmolalidad contra completo, dias >= 4", pp, p3, p_sin, tarde),
             fila("sin pH, pCO2 ni osmolalidad contra dia solo, dias >= 4", pp, p0, p_sin, tarde)]
    q0, q3 = (c15.predicciones_fuera_de_fold(pp1, c) for c in (dia, m3))
    filas.append(fila("completo contra dia solo con datos hasta el dia anterior, dias >= 4", pp1, q0, q3,
                      (pp1["dia"] >= DIA_MINIMO).to_numpy()))
    n_gr = pp.groupby("grupo")["cult"].nunique()
    for g in n_gr[n_gr >= 15].index:
        filas.append(fila(f"grupo de volumen {g:.5f} fuera, todas las filas", pp, grupo_fuera(pp, dia, g),
                          grupo_fuera(pp, m3, g), (pp["grupo"] == g).to_numpy()))
    A = pd.DataFrame(filas)
    A.round(5).to_csv(TABLAS / "41_comparacion_principal.csv", index=False)
    print("=== A. Main comparison ===")
    print(A.drop(columns=["filas"]).round(3).to_string(index=False))

    # Table 2: the 104 whole cultures are resampled, as elsewhere, and in each
    # replicate those still at risk that day are taken
    y, dd = pp["y"].to_numpy(), pp["dia"].to_numpy()
    rng, cultivos = np.random.default_rng(SEED), pp["cult"].unique()
    idx = {c: np.where(pp["cult"].to_numpy() == c)[0] for c in cultivos}
    boot = {d: [] for d in (4, 5, 6, 7, 8, 9)}
    for _ in range(c15.N_BOOT_AUC):
        f = np.concatenate([idx[c] for c in rng.choice(cultivos, len(cultivos), replace=True)])
        for d in boot:
            h = f[dd[f] == d]
            if 0 < y[h].sum() < len(h):
                boot[d].append(roc_auc_score(y[h], p3[h]))
    dias = []
    for d, v in boot.items():
        g = dd == d
        ic = np.percentile(v, [2.5, 97.5])
        # how much the day-only risk drops in the cultures that shift that day
        baja = p0[g & (y == 0)].mean() - p0[g & (y == 1)].mean()
        dias.append({"dia": d, "eventos": int(y[g].sum()), "en_riesgo": int(g.sum()),
                     "auc": roc_auc_score(y[g], p3[g]), "ic_bajo": ic[0], "ic_alto": ic[1],
                     "riesgo_dia_solo_sin_menos_con_evento": baja})
    dias = pd.DataFrame(dias)
    dias.round(5).to_csv(TABLAS / "41_auc_por_dia_ic.csv", index=False)
    print("\n" + dias.round(3).to_string(index=False))

    # ---------------------------------------------------------------- B
    p_an, elegidas = np.zeros(len(pp)), []
    for rep in range(5):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for k, (tr, te) in enumerate(cv.split(pp, pp["y"], pp["cult"])):
            pp_tr = pp.iloc[tr].reset_index(drop=True)
            sel = adelante(pp_tr, dia, receta + med, SEED + 100 * rep + k)
            p_an[te] += c15.modelo_robusto().fit(pp_tr[dia + sel], pp_tr["y"]).predict_proba(pp.iloc[te][dia + sel])[:, 1] / 5
            elegidas.append({"repeticion": rep, "pliegue": k, **{f"v{i + 1}": v for i, v in enumerate(sel)}})
    E = pd.DataFrame(elegidas)
    E.to_csv(TABLAS / "41_orden_elegido.csv", index=False)
    pp4 = pp[tarde].reset_index(drop=True)
    B = []
    for nombre, ref in (("cuatro variables fijas", p4), ("completo", p3)):
        f = fila(f"orden anidado contra {nombre}, dias >= 4", pp, ref, p_an, tarde)
        f["dentro_del_dia_modelo"] = s27.auc_dentro_del_dia(pp4, p_an[tarde])[0]
        f["dentro_del_dia_referencia"] = s27.auc_dentro_del_dia(pp4, ref[tarde])[0]
        B.append(f)
    B = pd.DataFrame(B)
    B.round(5).to_csv(TABLAS / "41_orden_anidado.csv", index=False)
    print("\n=== B. Nested order ===")
    print(B.round(4).T.to_string())
    for v in ("v1", "v2", "v3"):
        print(v, E[v].value_counts().to_dict())
    print("in the set:", E[["v1", "v2", "v3"]].stack().value_counts().to_dict())

    # ---------------------------------------------------------------- C
    C = []
    for nombre, cols in (("dia solo", dia), ("cuatro variables", cuatro), ("completo", m3)):
        for rep, p in por_repeticion(pp, cols):
            C.append({"modelo": nombre, "repeticion": rep, "auc_dia4mas": auc_tarde(pp, p),
                      "auc_todas": roc_auc_score(pp["y"], p),
                      "auc_dentro_del_dia": s27.auc_dentro_del_dia(pp4, p[tarde])[0]})
    C = pd.DataFrame(C)
    C.round(5).to_csv(TABLAS / "41_repeticiones.csv", index=False)
    print("\n=== C. Variation between the 5 repetitions ===")
    print(C.groupby("modelo")[["auc_dia4mas", "auc_todas", "auc_dentro_del_dia"]].agg(["mean", "std", "min", "max"]).round(4).T.to_string())
    w = C.pivot(index="repeticion", columns="modelo", values="auc_dia4mas")
    for r in ("dia solo", "cuatro variables"):
        x = w["completo"] - w[r]
        print(f"full - {r}: {x.min():+.4f} to {x.max():+.4f}, SD {x.std():.4f}")

    x = w["completo"] - auc_tarde(pp, p0_todos)
    print(f"full - day only fitted with all: {x.min():+.4f} to {x.max():+.4f}")

    # ---------------------------------------------------------------- D
    rev = pd.read_csv(TABLAS / "reversibilidad_shift.csv").set_index("cult")
    fin = pd.read_csv(TABLAS / "40_fin_de_ventana.csv").set_index("cult")["fin_publicada"]
    D = []
    for c in [c for c in rev.columns if c.startswith("reproduce")]:
        r = rev[c].dropna()
        D.append({"criterio": c, "cultivos": len(r), "dia_mediano": r.median(),
                  "dentro_de_la_ventana": int((r <= fin.reindex(r.index)).sum())})
    D = pd.DataFrame(D)
    D.to_csv(TABLAS / "41_reversibilidad_en_ventana.csv", index=False)
    print("\n=== D. Re-productions inside the kinetics window ===")
    print(D.to_string(index=False))


if __name__ == "__main__":
    main()
