"""07 - Do the process variables add anything beyond scale?

Scale alone already predicts something (MAE 0.795 against 0.835), so the
global median is a weak baseline.

A. Baseline: median of the culture's own scale (with the training fold).
   Bootstrap interval over cultures (each culture's out-of-fold error is
   averaged and cultures are resampled).
B. Within a single scale (43 cultures), with a permutation test.
C. Error by true event day.

Run:  python analysis/07_baseline_por_escala.py

Developed by Arturo Rodriguez.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from _comun import TABLAS

warnings.filterwarnings("ignore")
SEED = 0


def pipe(m):
    return Pipeline([("i", SimpleImputer(strategy="median")),
                     ("s", StandardScaler()), ("m", m)])


def rf(n=300):
    return RandomForestRegressor(n_estimators=n, min_samples_leaf=3,
                                 random_state=SEED, n_jobs=-1)


def cargar():
    t = pd.read_csv(TABLAS / "features_d1_4.csv", index_col="cult")
    t = t[~t["excluir"]]
    meta = ["evento", "dia_evento", "tiempo", "excluir"]
    ext = [c for c in t.columns if c.startswith(("glutamine", "osmolality"))]
    nucleo = [c for c in t.columns if c not in meta + ext]
    return t[t["evento"]], nucleo


def errores_por_cultivo(c, nucleo):
    """Out-of-fold absolute error of each culture, averaged over 5x5."""
    y, esc = c["dia_evento"], c["escala"]
    acum = {k: np.zeros(len(c)) for k in ["global", "escala", "ridge", "rf"]}
    veces = np.zeros(len(c))
    for tr, te in RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(c):
        ytr, yte = y.iloc[tr], y.iloc[te].to_numpy()
        med_esc = ytr.groupby(esc.iloc[tr]).median()
        preds = {
            "global": np.full(len(te), ytr.median()),
            # if the test scale is not in train, fall back to the global median
            "escala": esc.iloc[te].map(med_esc).fillna(ytr.median()).to_numpy(),
            "ridge": pipe(RidgeCV(alphas=np.logspace(-3, 3, 25)))
                     .fit(c[nucleo].iloc[tr], ytr).predict(c[nucleo].iloc[te]),
            "rf": pipe(rf()).fit(c[nucleo].iloc[tr], ytr).predict(c[nucleo].iloc[te]),
        }
        for k, p in preds.items():
            acum[k][te] += np.abs(yte - p)
        veces[te] += 1
    return pd.DataFrame({k: v / veces for k, v in acum.items()}, index=c.index)


def bootstrap(d, n=5000):
    rng = np.random.default_rng(SEED)
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return np.percentile(b, [2.5, 97.5])


def main() -> None:
    c, nucleo = cargar()
    y = c["dia_evento"]

    # ------------------------------------------------------------------ A
    print("=" * 72)
    print("A. Strong rival: the median of the culture's own scale")
    print("=" * 72)
    e = errores_por_cultivo(c, nucleo)
    print("Out-of-fold MAE (5x5 CV, same folds for all):")
    for k, nombre in [("global", "mediana global"), ("escala", "mediana de la escala"),
                      ("ridge", "ridge"), ("rf", "random forest")]:
        print(f"  {nombre:22s} {e[k].mean():.3f}")
    e.mean().rename("mae").to_csv(TABLAS / "baseline_por_escala_mae.csv")

    print("\nDifference in error (baseline - model), bootstrap over cultures:")
    print("positive = the model errs less\n")
    filas = []
    for m, mn in [("ridge", "ridge"), ("rf", "random forest")]:
        for b, bn in [("global", "mediana global"), ("escala", "mediana de la escala")]:
            d = (e[b] - e[m]).to_numpy()
            lo, hi = bootstrap(d)
            if lo >= 0.01:
                veredicto = "gana"
            elif hi < 0:
                veredicto = "pierde"
            elif lo >= 0:
                veredicto = "en el limite (el IC toca cero)"
            else:
                veredicto = "no concluyente"
            print(f"  {mn:14s} vs {bn:22s} {d.mean():+.3f}  CI95 [{lo:+.3f}, {hi:+.3f}]  -> {veredicto}")
            filas.append({"modelo": mn, "baseline": bn, "diferencia": round(d.mean(), 3),
                          "ic_bajo": round(lo, 3), "ic_alto": round(hi, 3)})
    pd.DataFrame(filas).to_csv(TABLAS / "baseline_por_escala.csv", index=False)

    # ------------------------------------------------------------------ B
    print("\n" + "=" * 72)
    print("B. Within a single scale")
    print("=" * 72)
    esc = c["escala"].round(6)
    grande = esc.value_counts().idxmax()
    s = c[esc == grande]
    ys = s["dia_evento"]
    cols = [x for x in nucleo if x != "escala"]
    print(f"scale {grande}: {len(s)} cultures, mean day {ys.mean():.2f}, sd {ys.std():.2f}")

    def mae_dentro(yy, modelo, reps):
        out = []
        for tr, te in RepeatedKFold(n_splits=5, n_repeats=reps, random_state=SEED).split(s):
            p = pipe(modelo()).fit(s[cols].iloc[tr], yy.iloc[tr]).predict(s[cols].iloc[te])
            out.append(np.abs(yy.iloc[te].to_numpy() - p).mean())
        return float(np.mean(out))

    med = []
    for tr, te in RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(s):
        med.append(np.abs(ys.iloc[te].to_numpy() - ys.iloc[tr].median()).mean())
    mae_ridge = mae_dentro(ys, lambda: RidgeCV(alphas=np.logspace(-3, 3, 25)), 5)
    print(f"  median        {np.mean(med):.3f}")
    print(f"  ridge         {mae_ridge:.3f}")
    obs = mae_dentro(ys, lambda: rf(150), 2)
    print(f"  random forest {obs:.3f}")

    rng = np.random.default_rng(SEED)
    nulos = np.array([mae_dentro(pd.Series(rng.permutation(ys.to_numpy()), index=ys.index),
                                 lambda: rf(150), 1) for _ in range(40)])
    p = ((nulos <= obs).sum() + 1) / (len(nulos) + 1)
    print(f"\n  permutation within the scale (RF, {len(nulos)} shuffles): null {nulos.mean():.3f} "
          f"+- {nulos.std():.3f}, p = {p:.3f}  (minimum possible {1 / (len(nulos) + 1):.3f})")
    pd.DataFrame([{"escala": grande, "n": len(s), "mediana": float(np.mean(med)),
                   "ridge": mae_ridge, "random_forest": obs,
                   "nulo_media": nulos.mean(), "nulo_sd": nulos.std(),
                   "p_valor": p, "barajadas": len(nulos)}]
                 ).to_csv(TABLAS / "dentro_de_escala.csv", index=False)

    # ------------------------------------------------------------------ C
    print("\n" + "=" * 72)
    print("C. Where the advantage comes from: mean error by true event day")
    print("=" * 72)
    tabla = (e.assign(dia=y.to_numpy())
               .groupby("dia")
               .agg(n=("rf", "size"), mediana_escala=("escala", "mean"),
                    random_forest=("rf", "mean"))
               .round(2))
    print(tabla.to_string())
    tabla.to_csv(TABLAS / "baseline_por_escala_por_dia.csv")
    print(f"\nTables in {TABLAS}")


if __name__ == "__main__":
    main()
