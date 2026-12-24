"""09 - Does the temperature profile (the process recipe) explain the shift day?

Reason: the Temperature variable takes only 4 normalized values (0, 0.571,
0.714 and 1). They are setpoints, not varying measurements. 37 cultures have a
temperature change (from 1.0 to 0.0) between days 3 and 8. The recipe fixes
that day before inoculation, so it is information known in advance and does
not depend on the culture's state... unless in the plant the change is
triggered by a culture criterion (for example, reaching a certain VCD). That
has to be asked, not assumed.

What it does:
A. Describes the temperature recipe per culture (initial temperature, whether
   there is a change and on which day) and crosses it with the lactate shift
   day.
B. Compares the error of predicting the shift day with:
   - baseline (median),
   - the recipe only (initial temperature, whether there is a change, change
     day, volume),
   - the 28 variables of days 1-4 (those of script 04),
   - the 28 variables + the recipe.
   Same validation as script 04 (RepeatedKFold 5x5, imputation and scaling
   inside the fold).
C. Late rebound: cultures that, after the shift, exceed the first lactate
   peak again. Crossed with the recipe and the final titer.

Run:  python analysis/09_receta_temperatura.py

Developed by Arturo Rodriguez.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from _comun import TABLAS, cargar

warnings.filterwarnings("ignore")
SEED = 0
SIN_CAMBIO = 30  # "dummy" day for cultures without a temperature change


def receta_temperatura(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per culture: initial temperature, whether it changes and the change
    day.
    """
    filas = []
    for c, g in raw.sort_values("day").groupby("cult"):
        t = g.set_index("day")["Temperature"].round(3).dropna()
        if t.empty:
            filas.append({"cult": c, "T0": np.nan, "tshift": np.nan, "tshift_day": np.nan})
            continue
        cambios = t[t != t.iloc[0]]
        filas.append({"cult": c, "T0": t.iloc[0],
                      "tshift": int(not cambios.empty),
                      "tshift_day": float(cambios.index[0]) if not cambios.empty else np.nan})
    return pd.DataFrame(filas).set_index("cult")


def mae_cv(modelo, X, y) -> float:
    cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    m = []
    for tr, te in cv.split(X):
        p = Pipeline([("i", SimpleImputer(strategy="median")),
                      ("s", StandardScaler()), ("m", modelo)])
        p.fit(X.iloc[tr], y.iloc[tr])
        m.append(mean_absolute_error(y.iloc[te], p.predict(X.iloc[te])))
    return float(np.mean(m))


def main() -> None:
    raw = cargar("Raw Data")
    rec = receta_temperatura(raw)
    rec.to_csv(TABLAS / "receta_temperatura.csv")

    t = pd.read_csv(TABLAS / "features_d1_4.csv", index_col="cult")
    t = t[~t["excluir"]].join(rec)
    meta = ["evento", "dia_evento", "tiempo", "excluir"]
    ext = [c for c in t.columns if c.startswith(("glutamine", "osmolality"))]
    nucleo = [c for c in t.columns if c not in meta + ext + list(rec.columns)]

    # --- A. recipe vs shift day ---------------------------------------
    c = t[t["evento"]].copy()
    print("=== A. Temperature recipe in the modelling set ===")
    print("cultures with a temperature change by volume group:")
    print(pd.crosstab(c["escala"].round(5), c["tshift"]).to_string())
    con = c[c["tshift"] == 1]
    dif = (con["dia_evento"] - con["tshift_day"]).value_counts().sort_index()
    print("\nshift day minus temperature change day:", dif.to_dict())
    rho = spearmanr(con["tshift_day"], con["dia_evento"])
    print(f"Spearman change day vs shift day: {rho.statistic:.2f} "
          f"(p = {rho.pvalue:.4f}, n = {len(con)})")
    print("shift day, median with change / without change:",
          con["dia_evento"].median(), "/", c.loc[c["tshift"] == 0, "dia_evento"].median())

    # --- B. how much the recipe explains --------------------------------------
    c["tshift_day_f"] = c["tshift_day"].fillna(SIN_CAMBIO)
    receta = ["T0", "tshift", "tshift_day_f", "escala"]
    y = c["dia_evento"]
    rf = lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                       random_state=SEED, n_jobs=-1)
    ridge = lambda: RidgeCV(alphas=np.logspace(-3, 3, 25))
    filas = [{"conjunto": "baseline (mediana)", "ridge": mae_cv(DummyRegressor(strategy="median"), c[["escala"]], y),
              "random_forest": np.nan}]
    for nombre, cols in [("solo receta", receta), ("variables d1-4", nucleo),
                         ("variables d1-4 + receta", nucleo + [c for c in receta if c not in nucleo])]:  # without repeating 'escala'
        filas.append({"conjunto": nombre, "ridge": mae_cv(ridge(), c[cols], y),
                      "random_forest": mae_cv(rf(), c[cols], y)})
    res = pd.DataFrame(filas).round(3)
    res.to_csv(TABLAS / "receta_vs_variables.csv", index=False)
    print("\n=== B. MAE in days (RepeatedKFold 5x5) ===")
    print(res.to_string(index=False))

    # --- C. late rebound --------------------------------------------------
    lac = raw.pivot(index="cult", columns="day", values="[Lactate]")
    mab = (raw.sort_values("day").groupby("cult")["[mAb]"]
           .apply(lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan))
    reb = {}
    for cult, fila in c.iterrows():
        s = lac.loc[cult].dropna()
        reb[cult] = bool((s.loc[fila["dia_evento"] + 1:] > s.loc[:fila["dia_evento"]].max()).any())
    c["rebote"] = pd.Series(reb)
    c["mab_final"] = mab
    c[["rebote", "mab_final", "tshift"]].to_csv(TABLAS / "rebote.csv")
    print("\n=== C. Late rebound (exceeds the first peak again) ===")
    print(f"{int(c['rebote'].sum())} of {len(c)} cultures")
    print("rebound vs temperature change:")
    print(pd.crosstab(c["tshift"], c["rebote"]).to_string())
    print("normalized final titer (median) without / with rebound:",
          c.groupby("rebote")["mab_final"].median().round(3).to_dict())

    # Exploratory: can the rebound be anticipated from days 1-4? Out-of-fold AUC, 10
    # different stratified partitions.
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    yb = c["rebote"].astype(int)
    aucs = []
    for nombre, cols in [("solo volumen", ["escala"]),
                         ("receta", ["escala", "T0", "tshift"]),
                         ("variables d1-4", nucleo)]:
        a = []
        for s_ in range(10):
            clf = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),
                            ("m", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                         class_weight="balanced", random_state=s_))])
            pr = cross_val_predict(clf, c[cols], yb, method="predict_proba",
                                   cv=StratifiedKFold(5, shuffle=True, random_state=s_))[:, 1]
            a.append(roc_auc_score(yb, pr))
        aucs.append({"variables": nombre, "auc_media": round(float(np.mean(a)), 3),
                     "auc_sd": round(float(np.std(a)), 3)})
    aucs = pd.DataFrame(aucs)
    aucs.to_csv(TABLAS / "rebote_auc.csv", index=False)
    print("\nExploratory AUC to anticipate the rebound (10 5-fold partitions):")
    print(aucs.to_string(index=False))

    # --- D. same protocol on subsets ------------------------------
    # All with a 300-tree RF and 5x5, so that the figures are comparable with each
    # other. (Script 07 uses 150 trees and 2 repeats within scale, which is why its
    # 0.713 differs slightly from the one here.)
    print("\n=== D. MAE by subset, same protocol (RF 300, 5x5) ===")
    sub = []
    grupos = {
        "todos (85)": c,
        "sin cambio de temperatura": c[c["tshift"] == 0],
        "grupo de volumen 0.00202": c[c["escala"].round(5) == 0.00202],
    }
    for nombre, g in grupos.items():
        yy = g["dia_evento"]
        rec_cols = [x for x in receta if g[x].nunique() > 1] or ["escala"]
        fila = {"subconjunto": nombre, "n": len(g),
                "mediana": mae_cv(DummyRegressor(strategy="median"), g[["escala"]], yy),
                "solo_receta": mae_cv(rf(), g[rec_cols], yy),
                "variables_d1_4": mae_cv(rf(), g[nucleo], yy),
                "d1_4_mas_receta": mae_cv(rf(), g[nucleo + [c for c in rec_cols if c not in nucleo]], yy)}
        sub.append(fila)
    sub = pd.DataFrame(sub).round(3)
    sub.to_csv(TABLAS / "receta_por_subconjunto.csv", index=False)
    print(sub.to_string(index=False))

    print("\nRelation of shift day vs final titer by volume group (Spearman):")
    for v, g in c.groupby(c["escala"].round(5)):
        if g["mab_final"].notna().sum() >= 10:
            r = spearmanr(g["dia_evento"], g["mab_final"], nan_policy="omit")
            print(f"  {v}: rho {r.statistic:+.2f} (p = {r.pvalue:.3f}, n = {len(g)})")


if __name__ == "__main__":
    main()
