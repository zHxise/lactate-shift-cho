"""14 - Simple kinetic model of the lactate profile (step 3).

Dr. Kontoravdi prefers a mechanistic and interpretable approach, and is
interested in the lactate profile, not only in the shift day. This is the
simplest model that meets that, following the logic of COSMIC-dFBA: the
metabolism of the culture is a mixture of two cell states, each with its own
kinetics.

DAILY LACTATE BALANCE (without dilution, which is unknown)

    delta L = (1 - f) * [ alfa * delta X  +  beta * IVCD ]  -  f * k * L * IVCD

    L      lactate;  X  VCD;  IVCD  integrated cell density of the day
    f      fraction of cells in the consumption state (0 before the shift, 1 after)
    alfa   growth-linked lactate production     } Luedeking-Piret, the
    beta   per-cell production not linked to growth } classical form
    k      consumption per cell, proportional to available lactate (first-order
           kinetics: the more lactate there is, the faster it is consumed)

Three parameters with biological meaning, fitted by least squares. Relative
units (the data are normalized): the values serve to compare cultures with each
other, not to report mmol/cell/day.

WHAT IS EVALUATED
A. Global fit with the observed state (f from the script 11 label): validation
   by culture (the parameters are fitted without the culture being simulated).
   The full profile is simulated from the day-1 lactate, using the measured VCD,
   and compared with a baseline: the average profile by day.
B. The same but with f PREDICTED by the daily risk model (script 12, M3, out of
   fold): f = cumulative probability of having shifted. It is the version that
   could be used without knowing the outcome.
C. Parameters per culture and their relation to the temperature recipe.

Declared limitations:
- Future VCD is taken as measured: the model reconstructs the lactate profile
  given the biomass, it does not forecast the biomass.
- Two states do not explain the late rebound (16 cultures produce again); that
  is why the simulation is evaluated up to day 10.
- No dilution: if feeding dilutes, k absorbs part of that effect.

Run:  python analysis/14_modelo_cinetico.py

Developed by Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.stats import mannwhitneyu
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactateshift import regularize  # noqa: E402

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
DIA_MAX = 10
SEED = 0


def series(raw, et):
    """Per culture: days, L and X on a daily grid (internal gaps interpolated)."""
    out = {}
    for cult, g in raw.sort_values("day").groupby("cult"):
        if et.loc[cult, "excluir"]:
            continue
        g = g.dropna(subset=["[Lactate]", "VCD"])
        if len(g) < 5:
            continue
        d, L = regularize(g["day"].to_numpy(), g["[Lactate]"].to_numpy())
        _, X = regularize(g["day"].to_numpy(), g["VCD"].to_numpy())
        out[cult] = pd.DataFrame({"L": L, "X": X}, index=d.astype(int))
    return out


def intervalos(s, f):
    """Columns of the regression for each day t -> t+1."""
    L, X = s["L"].to_numpy(), s["X"].to_numpy()
    dX, ivcd = np.diff(X), (X[:-1] + X[1:]) / 2
    f = f[:-1]
    A = np.column_stack([(1 - f) * dX, (1 - f) * ivcd, -f * L[:-1] * ivcd])
    return A, np.diff(L)


def f_observada(s, et_c):
    dias = s.index.to_numpy()
    if not et_c["evento"]:
        return np.zeros(len(dias))
    return (dias >= et_c["dia"]).astype(float)


def ajustar(bloques):
    A = np.vstack([b[0] for b in bloques])
    y = np.concatenate([b[1] for b in bloques])
    ok = np.isfinite(A).all(axis=1) & np.isfinite(y)
    # alfa and beta free; k >= 0 (consumption)
    r = lsq_linear(A[ok], y[ok], bounds=([-np.inf, -np.inf, 0], [np.inf, np.inf, np.inf]))
    return r.x


def simular(s, f, p):
    L = s["L"].to_numpy()
    X = s["X"].to_numpy()
    sim = np.empty(len(L))
    sim[0] = L[0]
    for t in range(len(L) - 1):
        ivcd = (X[t] + X[t + 1]) / 2
        dL = (1 - f[t]) * (p[0] * (X[t + 1] - X[t]) + p[1] * ivcd) - f[t] * p[2] * sim[t] * ivcd
        sim[t + 1] = max(sim[t] + dL, 0.0)
    return sim


def f_predicha(raw, et, cultivos_tr, cultivos_te):
    """f = P(has already shifted) with the M3 risk model trained without the test cultures."""
    pp = est.persona_periodo(raw, et, adelanto=1)
    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    cols = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]
    tr = pp[pp["cult"].isin(cultivos_tr)]
    m = est.modelo().fit(tr[cols], tr["y"])
    # rows of ALL days of the test cultures (without cutting at the event)
    et_ciego = et.copy()
    et_ciego["evento"] = False
    et_ciego["tiempo"] = et_ciego["ultimo_dia"]  # up to the last measured day
    todos = est.persona_periodo(raw, et_ciego.loc[cultivos_te], adelanto=1)
    todos["h"] = m.predict_proba(todos[cols])[:, 1]
    res = {}
    for c, g in todos.groupby("cult"):
        sobrevive = np.cumprod(1 - g.sort_values("dia")["h"].to_numpy())
        res[c] = pd.Series(1 - sobrevive, index=g.sort_values("dia")["dia"].to_numpy())
    return res


def main() -> None:
    raw = cargar("Raw Data")
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    S = series(raw, et)
    cult = np.array(sorted(S))
    print(f"cultures: {len(cult)}")

    filas, ejemplos = [], {}
    for tr_i, te_i in GroupKFold(n_splits=5).split(cult, groups=cult):
        tr, te = cult[tr_i], cult[te_i]
        p = ajustar([intervalos(S[c], f_observada(S[c], et.loc[c])) for c in tr])
        fp = f_predicha(raw, et, tr, te)
        # baseline: average profile by day of the training cultures
        prom = pd.concat([S[c]["L"] for c in tr], axis=1).mean(axis=1)
        for c in te:
            s = S[c]
            dias = s.index.to_numpy()
            f_obs = f_observada(s, et.loc[c])
            f_pr = fp[c].reindex(dias).fillna(0).to_numpy() if c in fp else np.zeros(len(dias))
            sim_obs, sim_pr = simular(s, f_obs, p), simular(s, f_pr, p)
            m = dias <= DIA_MAX
            obs = s["L"].to_numpy()
            base = prom.reindex(dias).to_numpy()
            filas.append({"cult": c,
                          "rmse_f_observada": np.sqrt(np.mean((sim_obs[m] - obs[m]) ** 2)),
                          "rmse_f_predicha": np.sqrt(np.mean((sim_pr[m] - obs[m]) ** 2)),
                          "rmse_perfil_promedio": np.sqrt(np.nanmean((base[m] - obs[m]) ** 2))})
            ejemplos[c] = pd.DataFrame({"observado": obs, "sim_f_observada": sim_obs,
                                        "sim_f_predicha": sim_pr}, index=dias)
    ev = pd.DataFrame(filas).set_index("cult")
    ev.to_csv(TABLAS / "cinetico_rmse.csv")
    pd.concat(ejemplos, names=["cult", "dia"]).to_csv(TABLAS / "cinetico_perfiles.csv")

    print(f"\n=== A/B. Error of the lactate profile up to day {DIA_MAX} (RMSE, normalized units) ===")
    print("validation by culture (5 folds); median and mean across cultures:")
    print(ev.agg(["median", "mean"]).round(4).to_string())
    print(f"the model with observed f beats the average profile in "
          f"{int((ev['rmse_f_observada'] < ev['rmse_perfil_promedio']).sum())} of {len(ev)} cultures; "
          f"with predicted f in {int((ev['rmse_f_predicha'] < ev['rmse_perfil_promedio']).sum())}")

    p_all = ajustar([intervalos(S[c], f_observada(S[c], et.loc[c])) for c in cult])
    print(f"\nglobal parameters: alfa {p_all[0]:.3f} | beta {p_all[1]:.3f} | k {p_all[2]:.3f}")

    # --- C. parameters per culture vs recipe ------------------------------
    rec = pd.read_csv(TABLAS / "receta_temperatura.csv", index_col="cult")
    vol = raw.groupby("cult")["Culture Volume"].first().round(5)
    par = []
    for c in cult:
        A, y = intervalos(S[c], f_observada(S[c], et.loc[c]))
        n_crec = int((A[:, 0] != 0).sum() + (A[:, 1] != 0).sum() > 0)
        if (A[:, 2] != 0).sum() < 2 or (A[:, 1] != 0).sum() < 3:
            continue  # too few days in one state to estimate
        ok = np.isfinite(A).all(axis=1) & np.isfinite(y)
        r = lsq_linear(A[ok], y[ok], bounds=([-np.inf, -np.inf, 0], [np.inf, np.inf, np.inf]))
        par.append({"cult": c, "alfa": r.x[0], "beta": r.x[1], "k": r.x[2]})
    par = pd.DataFrame(par).set_index("cult").join(rec[["T0", "tshift"]]).join(vol.rename("grupo"))
    par.to_csv(TABLAS / "cinetico_parametros.csv")
    print(f"\n=== C. Parameters per culture ({len(par)} cultures with enough days in both states) ===")
    print(par.groupby("tshift")[["alfa", "beta", "k"]].median().round(3).rename(
        index={0: "no T change", 1: "with T change"}).to_string())
    g = par[par["grupo"] == 0.00202]
    if g["tshift"].nunique() == 2:
        print("\nwithin group 0.00202 (Mann-Whitney, with vs without temperature change):")
        for v in ("alfa", "beta", "k"):
            a, b = g.loc[g["tshift"] == 1, v], g.loc[g["tshift"] == 0, v]
            print(f"  {v:5s} median {a.median():.3f} vs {b.median():.3f}  p = {mannwhitneyu(a, b).pvalue:.3f}  "
                  f"(n = {len(a)} vs {len(b)})")


if __name__ == "__main__":
    main()
