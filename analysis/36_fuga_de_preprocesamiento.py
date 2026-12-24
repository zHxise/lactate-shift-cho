"""36 - How much it changes to move the preprocessing inside the folds.

WHY THIS SCRIPT

The most uncomfortable objection of all, because it points at the very thesis of
the work:

  "The preprocessing is fitted on the whole set. Min-max at the source,
   interquartile-range scaling on the complete set, gas masking on the complete
   set, and the kinetics window defined by the maximum VCD of the whole series of
   each culture. An article whose thesis is that comparisons in this field are
   inflated by how they are validated cannot leave three preprocessing steps
   outside the folds."

What is true has to be separated from what is not, and measured instead of
argued.

WHAT TURNS OUT TO BE FALSE
   Interquartile-range scaling and median imputation are NOT outside the folds.
   They live inside modelo_robusto(), which is a scikit-learn Pipeline, and that
   Pipeline is fitted with pp.iloc[tr] in each fold (script 15,
   predicciones_fuera_de_fold). That is, they were already estimated with the
   training cultures only. Part A checks it against a deliberately transductive
   version, which is the one the objection assumes.

WHAT TURNS OUT TO BE TRUE
   1. Gas masking computes the 3 IQR fences of pH with the WHOLE set. It does not
      use the label, but it uses test rows. Part B puts it inside the fold: the
      fences are estimated with the training cultures only and applied to the
      test ones.
   2. The kinetics window ends on the first day VCD falls below 85% of the
      maximum seen UP TO THAT DAY (script 17, CORTE_VCD = 0.85, cummax). The
      review assumed it used the maximum of the full series and that is not so.
      Part C compares both definitions; script 40 checks it against Tables 6
      and 7.
   3. The min-max normalization of the source was computed over the 106 cultures
      and has no possible fix: the dataset arrives that way. It is declared and
      that is it.

OUTPUT
   outputs/tablas/36_fuga_preprocesamiento.csv

Run:  python analysis/36_fuga_de_preprocesamiento.py

Developed by Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
s27 = import_module("27_parsimonia_y_rivales")

SEED = 0
DIA_MINIMO = 4
GASES = ["pH", "pCO2", "pO2"]
CEROS = ["pCO2", "pO2"]


def qc_gases_con_cercas(raw, q1, q3):
    """The same quality control, but with fences given from outside.

    This way the fences can be estimated with the training cultures and applied to
    the test ones.
    """
    raw = raw.copy()
    iqr = q3 - q1
    malas = (raw["pH"] < q1 - 3 * iqr) | (raw["pH"] > q3 + 3 * iqr)
    raw.loc[malas, GASES] = np.nan
    for g in CEROS:
        raw.loc[raw[g] == 0, g] = np.nan
    return raw, int(malas.sum())


def predicciones_transductivas(pp, cols, n_rep=5):
    """What the objection assumes the protocol does: scale and impute with EVERYTHING.

    The imputer and the scaler are fitted only once, with the whole set, and only the
    regression is refitted inside each fold. It serves to measure how much that leak
    would have inflated the figure, if it existed.
    """
    imp = SimpleImputer(strategy="median").fit(pp[cols])
    esc = RobustScaler().fit(imp.transform(pp[cols]))
    X = esc.transform(imp.transform(pp[cols]))
    acum = np.zeros(len(pp))
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(pp, pp["y"], pp["cult"]):
            m = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], pp.iloc[tr]["y"])
            acum[te] += m.predict_proba(X[te])[:, 1]
    return acum / n_rep


def predicciones_qc_dentro_del_pliegue(raw, et, cols, n_rep=5):
    """The fences of the gas control, estimated with training only.

    Quality control changes the input data, so the person-period table has to be
    rebuilt inside each fold. It is done by culture: the training ones set the
    fences, the test ones are masked with them.
    """
    cultivos = sorted(raw["cult"].unique())
    # reference table only to know the rows and the groups
    base, _ = c15.qc_gases(raw)
    pp_ref = est.persona_periodo(base, et, adelanto=1).sort_values(
        ["cult", "dia"]).reset_index(drop=True)
    acum = np.zeros(len(pp_ref))
    cercas = []
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(pp_ref, pp_ref["y"], pp_ref["cult"]):
            cult_tr = set(pp_ref.iloc[tr]["cult"])
            q1, q3 = raw.loc[raw["cult"].isin(cult_tr), "pH"].quantile([0.25, 0.75])
            cercas.append((float(q1), float(q3)))
            raw_f, n_mal = qc_gases_con_cercas(raw, q1, q3)
            pp_f = est.persona_periodo(raw_f, et, adelanto=1).sort_values(
                ["cult", "dia"]).reset_index(drop=True)
            # the rows are the same: QC only sets missing values, it does not remove days
            m = c15.modelo_robusto().fit(pp_f.iloc[tr][cols], pp_f.iloc[tr]["y"])
            acum[te] += m.predict_proba(pp_f.iloc[te][cols])[:, 1]
    return acum / n_rep, pp_ref, cercas


def main() -> None:
    raw = cargar("Raw Data")
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    raw_l, _ = c15.qc_gases(raw)
    pp = est.persona_periodo(raw_l, et, adelanto=1).sort_values(
        ["cult", "dia"]).reset_index(drop=True)
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    y = pp["y"].to_numpy()
    pp4 = pp[tarde].reset_index(drop=True)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    cols = dia + receta + list(est.MEDICIONES.values()) + ["dvcd"]

    filas = []

    # --------------------------------------------------------------- A
    print("=== A. Scaling and imputation were already inside the fold ===")
    p_prot = c15.predicciones_fuera_de_fold(pp, cols)
    a_prot = roc_auc_score(y[tarde], p_prot[tarde])
    c_prot, _ = s27.auc_dentro_del_dia(pp4, p_prot[tarde])
    p_trans = predicciones_transductivas(pp, cols)
    a_trans = roc_auc_score(y[tarde], p_trans[tarde])
    c_trans, _ = s27.auc_dentro_del_dia(pp4, p_trans[tarde])
    print(f"  Protocol as it is (Pipeline inside the fold): "
          f"AUC day>=4 {a_prot:.4f}, within day {c_prot:.4f}")
    print(f"  Transductive version (scale and impute with everything): "
          f"AUC day>=4 {a_trans:.4f}, within day {c_trans:.4f}")
    print(f"  Difference: {a_trans - a_prot:+.4f} in AUC day>=4, "
          f"{c_trans - c_prot:+.4f} within day.")
    filas += [
        {"paso": "Escalado e imputacion", "version": "dentro del pliegue (la del protocolo)",
         "auc_dia4mas": a_prot, "auc_dentro_del_dia": c_prot},
        {"paso": "Escalado e imputacion", "version": "transductiva (lo que supone la objecion)",
         "auc_dia4mas": a_trans, "auc_dentro_del_dia": c_trans},
    ]

    # --------------------------------------------------------------- B
    print("\n=== B. Gas quality control, inside the fold ===")
    p_qc, pp_ref, cercas = predicciones_qc_dentro_del_pliegue(raw, et, cols)
    a_qc = roc_auc_score(y[tarde], p_qc[tarde])
    c_qc, _ = s27.auc_dentro_del_dia(pp4, p_qc[tarde])
    q1s = [c[0] for c in cercas]
    q3s = [c[1] for c in cercas]
    print(f"  pH fences per fold: Q1 from {min(q1s):.4f} to {max(q1s):.4f}, "
          f"Q3 from {min(q3s):.4f} to {max(q3s):.4f} in {len(cercas)} folds.")
    print(f"  With the fences estimated with training only: "
          f"AUC day>=4 {a_qc:.4f}, within day {c_qc:.4f}")
    print(f"  Difference against the protocol: {a_qc - a_prot:+.4f} in AUC day>=4, "
          f"{c_qc - c_prot:+.4f} within day.")
    filas.append({"paso": "Control de calidad de gases", "version": "cercas dentro del pliegue",
                  "auc_dia4mas": a_qc, "auc_dentro_del_dia": c_qc})

    # --------------------------------------------------------------- C
    print("\n=== C. The kinetics window, prospective ===")
    # NOTE (corrected with script 40): script 17 already cuts with the maximum seen
    # UP TO THAT DAY (cummax), which is the prospective version below. The
    # retrospective one is what the review assumed, not what Tables 6 and 7 use.
    vcd = raw.sort_values(["cult", "day"]).groupby("cult")
    comp = []
    for c, g in vcd:
        x = g["VCD"].to_numpy(dtype=float)
        dias = g["day"].to_numpy()
        # Retrospective: the maximum is that of the full series and the window ends on
        # the first day AFTER the peak on which VCD falls below 85% of that maximum.
        i_pico = int(np.nanargmax(x))
        tras = np.arange(i_pico + 1, len(x))
        baja_retro = tras[x[tras] < 0.85 * np.nanmax(x)]
        fin_retro = int(dias[baja_retro[0]]) if len(baja_retro) else int(dias[-1])
        # Prospective: the maximum is that seen UP TO THAT DAY and the peak is also
        # declared on the fly, which is the only thing available online.
        max_hasta_hoy = np.fmax.accumulate(x)
        fin_prosp = int(dias[-1])
        for j in range(1, len(x)):
            if x[j] < 0.85 * max_hasta_hoy[j - 1]:
                fin_prosp = int(dias[j])
                break
        comp.append({"cult": c, "fin_retrospectivo": fin_retro, "fin_prospectivo": fin_prosp})
    C = pd.DataFrame(comp)
    C["diferencia"] = C["fin_prospectivo"] - C["fin_retrospectivo"]
    iguales = int((C["diferencia"] == 0).sum())
    print(f"  The prospective and retrospective windows end on the same day in "
          f"{iguales} of {len(C)} cultures.")
    print(f"  Difference: median {C['diferencia'].median():.1f} days, "
          f"minimum {C['diferencia'].min()}, maximum {C['diferencia'].max()}.")
    print(f"  They coincide in {iguales} cultures and the prospective one cuts earlier in "
          f"{int((C['diferencia'] < 0).sum())}, later in {int((C['diferencia'] > 0).sum())}.")
    print("  Where they differ it is because the prospective one declares the peak on the fly:")
    print("  an early drop followed by recovery closes its window earlier.")
    C.to_csv(TABLAS / "36_ventana_prospectiva.csv", index=False)
    filas.append({"paso": "Ventana cinetica", "version": f"prospectiva igual a retrospectiva en {iguales} de {len(C)} cultivos",
                  "auc_dia4mas": np.nan, "auc_dentro_del_dia": np.nan})

    res = pd.DataFrame(filas)
    res.round(5).to_csv(TABLAS / "36_fuga_preprocesamiento.csv", index=False)
    print(f"\n{res.round(4).to_string(index=False)}")
    print(f"\nTables in {TABLAS}")
    print("POST HOC analysis requested in review.")


if __name__ == "__main__":
    main()
