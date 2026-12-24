"""12 - Day-by-day shift predictor (discrete risk model, interpretable).

Where the idea comes from: in COSMIC-dFBA (Gopalakrishnan et al. 2024) the
change of metabolic state is predicted with a simple logistic model from the
bioreactor conditions (metabolites running out, oxygen and temperature). Here
that idea is adapted to the lactate shift in fed-batch, with what this project
needs: timing of the shift, what is associated with it, interpretability and
1-2 days of anticipation.

WHAT IS MODELLED
Each culture contributes one row per day while it has not yet shifted
("person-period" format). The question of each row is:

    given that the culture is still producing lactate on day t,
    is day t its last day of production?

That is the "hazard function" of a discrete-time survival model, estimated with
an ordinary logistic regression. Advantages:
- the prediction is updated every day (no fixed 4-day window any more);
- cultures without a shift (censored) enter without tricks: they contribute
  their rows up to the last day, all with 0;
- each coefficient reads as "how much the risk that today is the last day of
  production changes per standard deviation of the variable".

Label: final definition of script 11 (specific rate, 15% filter). C33 and C34
are excluded (they do not accumulate lactate).

ANTICIPATION
- 1-day lead: data up to day t are used. The lactate drop is seen up to the
  sample of day t+1.
- 2-day lead: data up to day t-1 are used.

VARIABLES (all known at prediction time)
- culture day, as categories (one indicator per day): the baseline risk changes
  with culture age and NOT linearly. With day as a number the baseline came out
  artificially weak (AUC 0.79 against 0.83 with categories), and the
  measurements seemed to add more than they do: VCD, which rises with time,
  absorbed the non-linear part of the day.
- recipe: temperature of the day, whether the temperature dropped today, and
  whether it drops tomorrow (assumes the change is scheduled in advance, which
  the dataset does not confirm; script 39 measures the cost of not knowing it).
- measurements: VCD and its daily change, glutamine, glutamate, ammonium, pH,
  osmolality, glucose, pO2 and pCO2.
- NOTHING about lactate is used: lactate defines the label, using it would be
  measuring the outcome with the same instrument.
Gaps are filled only forwards within each culture (never with future data); what
is still missing is imputed with the training fold median.

VALIDATION
There are now several rows per culture, so the split is made BY CULTURE
(StratifiedGroupKFold): the rows of one culture are never split between training
and test. Mixing them would be information leakage.
The per-row AUC of four nested models is compared:
  M0 day only | M1 day + recipe | M2 day + measurements | M3 day + recipe + measurements
And M3 leaving out a whole volume group.
M3 coefficients with intervals by bootstrap of cultures.

Run:  python analysis/12_estado_celular.py

Developed by Arturo Rodriguez.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from _comun import TABLAS, cargar

warnings.filterwarnings("ignore")
SEED = 0
MEDICIONES = {"VCD": "vcd", "[Glutamine]": "glutamina", "[Glutamate]": "glutamato",
              "[NH3]": "amonio", "pH": "ph", "Osmolality": "osmolalidad",
              "[Glucose]": "glucosa", "pO2": "po2", "pCO2": "pco2"}


def persona_periodo(raw: pd.DataFrame, et: pd.DataFrame, adelanto: int) -> pd.DataFrame:
    """One row per culture and day up to the shift (or censoring)."""
    filas = []
    for cult, g in raw.sort_values("day").groupby("cult"):
        if cult not in et.index or et.loc[cult, "excluir"]:
            continue
        g = g.set_index("day")
        dias = np.arange(1, int(g.index.max()) + 1)
        g = g.reindex(dias)
        x = g[list(MEDICIONES)].ffill().rename(columns=MEDICIONES)  # forwards only
        x["dvcd"] = x["vcd"].diff()
        temp = g["Temperature"].ffill()
        rec = pd.DataFrame({"temperatura": temp,
                            "bajo_T_hoy": (temp.diff() < 0).astype(int),
                            # scheduled in advance: known the day before
                            "baja_T_manana": (temp.shift(-1) < temp).astype(int)}, index=dias)
        X = x.join(rec)
        if adelanto == 2:  # predicted with what was known the day before...
            med = [c for c in X.columns if c not in ("baja_T_manana",)]
            X[med] = X[med].shift(1)
            # ...and the scheduled recipe is still known: drops tomorrow or the day after
            X["baja_T_manana"] = ((temp.shift(-1) < temp) | (temp.diff() < 0)).astype(int)
        evento, dia_ev, tiempo = et.loc[cult, ["evento", "dia", "tiempo"]]
        ultimo = int(dia_ev) if evento else int(tiempo)
        for d in range(2, ultimo + 1):
            fila = X.loc[d].to_dict()
            fila.update({"cult": cult, "dia": d,
                         **{f"d{k}": int(d == k) for k in range(3, 12)}, "d12p": int(d >= 12), "y": int(bool(evento) and d == ultimo),
                         "grupo": round(float(g["Culture Volume"].dropna().iloc[0]), 5)})
            filas.append(fila)
    return pd.DataFrame(filas)


def modelo():
    return Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),
                     ("m", LogisticRegression(C=1.0, max_iter=2000))])


def auc_cv(pp, cols, n_rep=5):
    aucs, briers = [], []
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        pred = np.full(len(pp), np.nan)
        for tr, te in cv.split(pp, pp["y"], pp["cult"]):
            m = modelo().fit(pp.iloc[tr][cols], pp.iloc[tr]["y"])
            pred[te] = m.predict_proba(pp.iloc[te][cols])[:, 1]
        aucs.append(roc_auc_score(pp["y"], pred))
        briers.append(brier_score_loss(pp["y"], pred))
    return float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(briers))


def main() -> None:
    raw = cargar("Raw Data")
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    medic = list(MEDICIONES.values()) + ["dvcd"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]  # day 2 = reference
    conjuntos = {"M0 dia": dia, "M1 dia + receta": dia + receta,
                 "M2 dia + mediciones": dia + medic,
                 "M3 dia + receta + mediciones": dia + receta + medic}

    resumen = []
    for adelanto in (1, 2):
        pp = persona_periodo(raw, et, adelanto)
        print(f"\n=== Lead of {adelanto} day(s): {len(pp)} rows, {pp['cult'].nunique()} cultures, "
              f"{int(pp['y'].sum())} events ===")
        for nombre, cols in conjuntos.items():
            auc, sd, br = auc_cv(pp, cols)
            resumen.append({"adelanto_dias": adelanto, "modelo": nombre,
                            "auc": round(auc, 3), "auc_sd": round(sd, 3), "brier": round(br, 4)})
            print(f"  {nombre:30s} AUC {auc:.3f} +- {sd:.3f} | Brier {br:.4f}")
        if adelanto == 1:
            pp1 = pp

    pd.DataFrame(resumen).to_csv(TABLAS / "estado_auc.csv", index=False)

    # --- transfer: leave out a volume group ------------------
    print("\n=== M3 leaving out a volume group (1-day lead) ===")
    cols = conjuntos["M3 dia + receta + mediciones"]
    logo = []
    for gr, n in pp1.groupby("grupo")["cult"].nunique().items():
        if n < 15:
            continue
        te = pp1["grupo"] == gr
        m = modelo().fit(pp1.loc[~te, cols], pp1.loc[~te, "y"])
        p = m.predict_proba(pp1.loc[te, cols])[:, 1]
        m0 = modelo().fit(pp1.loc[~te, dia], pp1.loc[~te, "y"])
        p0 = m0.predict_proba(pp1.loc[te, dia])[:, 1]
        logo.append({"grupo": f"{gr:.5f}", "cultivos": n, "auc_M3": roc_auc_score(pp1.loc[te, "y"], p),
                     "auc_M0_dia": roc_auc_score(pp1.loc[te, "y"], p0)})
    logo = pd.DataFrame(logo).round(3)
    logo.to_csv(TABLAS / "estado_logo.csv", index=False)
    print(logo.to_string(index=False))

    # --- coefficients with bootstrap by culture ---------------------------
    print("\n=== M3 coefficients (1-day lead): odds ratio per standard deviation ===")
    full = modelo().fit(pp1[cols], pp1["y"])
    coef = pd.Series(full.named_steps["m"].coef_[0], index=cols)
    rng = np.random.default_rng(SEED)
    cultivos = pp1["cult"].unique()
    boot = []
    for _ in range(300):
        elegidos = rng.choice(cultivos, size=len(cultivos), replace=True)
        b = pd.concat([pp1[pp1["cult"] == c] for c in elegidos])
        if b["y"].nunique() < 2:
            continue
        boot.append(modelo().fit(b[cols], b["y"]).named_steps["m"].coef_[0])
    boot = np.array(boot)
    tabla = pd.DataFrame({"odds_ratio": np.exp(coef),
                          "ic_bajo": np.exp(np.percentile(boot, 2.5, axis=0)),
                          "ic_alto": np.exp(np.percentile(boot, 97.5, axis=0))}, index=cols)
    tabla = tabla.drop(index=dia)  # the day indicators are the baseline risk
    tabla["ic_excluye_1"] = (tabla["ic_bajo"] > 1) | (tabla["ic_alto"] < 1)
    tabla = tabla.reindex(tabla["odds_ratio"].apply(lambda v: abs(np.log(v))).sort_values(ascending=False).index)
    tabla.round(3).to_csv(TABLAS / "estado_coeficientes.csv")
    print(tabla.round(2).to_string())
    print("\nOdds ratio > 1: high values of the variable are associated with TODAY being the last "
          "day of production (imminent shift). < 1: they delay it. Association, not cause.")


if __name__ == "__main__":
    main()
