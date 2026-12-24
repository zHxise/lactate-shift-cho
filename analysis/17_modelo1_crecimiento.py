"""17 - Structure 1: growth-coupled lactate kinetics, WITHOUT switch.

It is the null hypothesis of the model proposal: if a model in which the shift
"comes out on its own" (production falls when growth slows and consumption
always exists) explains the data, a regulated switch is not needed. Any model
with a switch (structure 2) has to beat this one.

DAILY BALANCE (normalized units)

    dL + d*L = alfa*dX+ + beta*I - k*L*I + (effects of pH and pCO2 on alfa)

    dX+  growth of the day (positive part only: max(dX, 0))
    I    integrated cell density of the day (trapezoid)
    d    feed dilution: unknown -> 0, 1, 2 and 3% per day are tried
    alfa growth-linked production (>= 0)
    beta per-cell production not linked to growth (>= 0; forcing it to be
         positive stops it "hiding" the dilution, as happened in script 14)
    k    per-cell consumption proportional to lactate (>= 0), ALWAYS active
    pH and pCO2 of the previous day modulate production additively:
         alfa*dX+ + a_p*dX+*pH' + a_c*dX+*pCO2', with pH' and pCO2' standardized
         with the training cultures. Linearized this way the model stays linear
         in the parameters.

The shift is not a parameter: it is defined in the SIMULATION as in the data
(first day on which simulated net production is negative 2 days in a row).

WINDOW: only the phase before decline. Script 16 showed that more than half of
the cultures produce lactate again late, when VCD is already falling; that is
another phenomenon. The window ends on the first day VCD falls below 85% of its
maximum up to that day (rule based on VCD only, so as not to trim using lactate
itself). Sensitivity: 75% and full culture.

DIFFERENCES BETWEEN CULTURES (partial): each culture has its own alfa, "shrunk"
towards the global alfa (approximate random effects by empirical Bayes). For a
NEW culture its alfa is estimated with days 1-4 only (what would be known at the
close of day 4): "conditioned" mode. "Population" mode: uses the global alfa.

EVALUATION (validation by culture, 5 folds)
- Simulation of the full profile within the window, from the day-1 lactate and
  with the measured VCD (explanatory mode: it does not forecast biomass).
- 2-day forecast: from the lactate observed at t, simulate t+2.
- Simulated shift day vs label (±1 day).
Baselines: average profile by day; at 2 days, today's lactate + average
increment of those days in the training cultures.
Differences with CI by bootstrap of cultures (paired).

Run:  python analysis/17_modelo1_crecimiento.py

Developed by Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactateshift import regularize  # noqa: E402

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
c15 = import_module("15_correcciones_auditoria")
SEED = 0
DILUCIONES = (0.0, 0.01, 0.02, 0.03)
CORTE_VCD = 0.85
NOMBRES = ["alfa", "beta", "k", "a_p", "a_c"]


def series(raw_l, et, corte):
    """Per culture: daily grid with L, X, pH and pCO2 (lagged 1 day) and end of window."""
    out = {}
    for cult, g in raw_l.sort_values("day").groupby("cult"):
        if cult not in et.index or et.loc[cult, "excluir"]:
            continue
        gg = g.dropna(subset=["[Lactate]", "VCD"])
        if len(gg) < 5:
            continue
        d, L = regularize(gg["day"].to_numpy(), gg["[Lactate]"].to_numpy())
        _, X = regularize(gg["day"].to_numpy(), gg["VCD"].to_numpy())
        s = pd.DataFrame({"L": L, "X": X}, index=d.astype(int))
        gas = g.set_index("day")[["pH", "pCO2"]].reindex(s.index).ffill().bfill()  # bfill only covers day 1
        s["ph_prev"] = gas["pH"].shift(1).fillna(gas["pH"])
        s["pco2_prev"] = gas["pCO2"].shift(1).fillna(gas["pCO2"])
        if corte is None:
            fin = int(s.index.max())
        else:
            caida = s.index[s["X"] < corte * s["X"].cummax()]
            fin = int(caida.min()) if len(caida) else int(s.index.max())
        out[cult] = s.loc[:fin]
    return out


def matriz(s, d, mu, sd):
    """Columns of the regression for each interval t -> t+1."""
    L, X = s["L"].to_numpy(), s["X"].to_numpy()
    dX = np.diff(X)
    dXp = np.maximum(dX, 0)
    ivcd = (X[:-1] + X[1:]) / 2
    ph = (s["ph_prev"].to_numpy()[:-1] - mu[0]) / sd[0]
    co = (s["pco2_prev"].to_numpy()[:-1] - mu[1]) / sd[1]
    ph, co = np.nan_to_num(ph), np.nan_to_num(co)
    A = np.column_stack([dXp, ivcd, -L[:-1] * ivcd, dXp * ph, dXp * co])
    y = np.diff(L) + d * L[:-1]
    return A, y


def ajustar_ef(bloques, lo_comp):
    """Fit with each training culture's OWN alfa (fixed effects).

    bloques: list of (A, y), one per culture, with column 0 = the alfa term.
    lo_comp: lower bounds of the shared parameters (columns 1..).
    Returns p (p[0] = mean alfa of the cultures, used as the value towards which a
    new culture's alfa is shrunk; p[1:] = shared parameters) and the mean squared
    error of the fit.

    Why: with a single alfa for all, the shared parameters absorb the differences
    BETWEEN cultures (the one producing more lactate per cell also accumulates
    more). A later review showed that this flips the sign of lactate inhibition (a
    Simpson-type effect) and puts all models at a disadvantage. With alfa per
    culture, the shared parameters are estimated with the variation WITHIN each
    culture.
    """
    bl = []
    for A, y in bloques:
        ok = np.isfinite(A).all(axis=1) & np.isfinite(y)
        if ok.sum():
            bl.append((A[ok], y[ok]))
    n, m = len(bl), bl[0][0].shape[1] - 1
    filas, ys = [], []
    for j, (A, y) in enumerate(bl):
        Z = np.zeros((len(y), n))
        Z[:, j] = A[:, 0]
        filas.append(np.hstack([Z, A[:, 1:]]))
        ys.append(y)
    X, Y = np.vstack(filas), np.concatenate(ys)
    r = lsq_linear(X, Y, bounds=([0] * n + list(lo_comp), [np.inf] * (n + m)))
    alfas = r.x[:n]
    con_senal = [np.any(A[:, 0] > 0) for A, _ in bl]  # cultures without growth do not inform alfa
    p = np.concatenate([[np.mean(alfas[con_senal])], r.x[n:]])
    return p, float(np.mean((X @ r.x - Y) ** 2))


def ajustar(S, cultivos, d, mu, sd):
    bloques = [matriz(S[c], d, mu, sd) for c in cultivos]
    p, mse = ajustar_ef(bloques, [0, 0, -np.inf, -np.inf])
    return p, mse, None


def lambda_pooling(S, cultivos, p, d, mu, sd):
    """Empirical Bayes for each culture's alfa: lambda = sigma^2 / tau^2."""
    est, se2, res = [], [], []
    for c in cultivos:
        A, y = matriz(S[c], d, mu, sd)
        base = A[:, 1:] @ p[1:]
        x = A[:, 0] * (1 + 0)  # alfa column (without modulation for the simple estimate)
        num = x @ (y - base)
        den = x @ x
        if den > 1e-10:
            a_i = num / den
            r = y - base - a_i * x
            res.extend(r)
            est.append(a_i)
            se2.append(np.var(r) / den if len(r) > 1 else np.nan)
    sigma2 = np.var(res)
    tau2 = max(np.nanvar(est) - np.nanmean(se2), 1e-6)
    return sigma2 / tau2


def alfa_condicionada(s, p, d, mu, sd, lam, hasta_dia=4):
    """Culture's alfa estimated with days 1..hasta_dia only, shrunk towards the global one."""
    A, y = matriz(s.loc[:hasta_dia], d, mu, sd)
    if len(y) == 0:
        return p[0]
    # Correction from the review: the simulator uses
    #   alfa*dX+ + a_p*dX+*pH' + a_c*dX+*pCO2'
    # (the modulation is additive and is NOT multiplied by alfa). The earlier version
    # estimated alfa as if it also multiplied the modulation, so it counted those
    # terms twice and model 1 was at a disadvantage. The estimate now uses exactly the
    # equation that is simulated.
    x = A[:, 0]
    base = A[:, 1] * p[1] + A[:, 2] * p[2] + A[:, 3] * p[3] + A[:, 4] * p[4]
    a = (x @ (y - base) + lam * p[0]) / (x @ x + lam)
    return max(a, 0.0)


def simular(s, p, alfa, d, mu, sd, desde=None):
    """Simulate L within the window with the measured VCD. desde=(t0, L0) for short forecasts."""
    A, _ = matriz(s, d, mu, sd)
    L = s["L"].to_numpy().copy()
    sim = np.full(len(L), np.nan)
    i0 = 0 if desde is None else desde
    sim[i0] = L[i0]
    for t in range(i0, len(L) - 1):
        dXp, ivcd = A[t, 0], A[t, 1]
        prod = alfa * dXp + p[3] * A[t, 3] + p[4] * A[t, 4] + p[1] * ivcd
        cons = p[2] * sim[t] * ivcd
        sim[t + 1] = max(sim[t] + prod - cons - d * sim[t], 0.0)
    return sim


def dia_shift_sim(s, sim):
    """First day with simulated net production negative for 2 consecutive intervals."""
    dL = np.diff(sim)
    for t in range(len(dL) - 1):
        if dL[t] < 0 and dL[t + 1] < 0 and np.any(dL[:t] > 0):
            return float(s.index[t])
    return np.nan


def evaluar(S, et, d):
    cult = np.array(sorted(S))
    filas, params = [], []
    for tr_i, te_i in GroupKFold(n_splits=5).split(cult, groups=cult):
        tr, te = cult[tr_i], cult[te_i]
        todo = pd.concat([S[c] for c in tr])
        mu = (todo["ph_prev"].mean(), todo["pco2_prev"].mean())
        sd = (todo["ph_prev"].std(), todo["pco2_prev"].std())
        p, _, _ = ajustar(S, tr, d, mu, sd)
        params.append(p)
        lam = lambda_pooling(S, tr, p, d, mu, sd)
        prom = pd.concat([S[c]["L"] for c in tr], axis=1).mean(axis=1)
        inc2 = pd.concat([S[c]["L"].diff(2).shift(-2) for c in tr], axis=1).mean(axis=1)
        for c in te:
            s = S[c]
            obs = s["L"].to_numpy()
            a_c = alfa_condicionada(s, p, d, mu, sd, lam)
            sim_pob = simular(s, p, p[0], d, mu, sd)
            sim_con = simular(s, p, a_c, d, mu, sd)
            base = prom.reindex(s.index).to_numpy()
            # 2-day forecast from each observed t
            e2_mod, e2_base = [], []
            for i in range(len(obs) - 2):
                sm = simular(s.iloc[i:i + 3], p, a_c, d, mu, sd)
                e2_mod.append(sm[2] - obs[i + 2])
                b = obs[i] + inc2.reindex([s.index[i]]).to_numpy()[0]
                e2_base.append(b - obs[i + 2])
            rm = lambda e: float(np.sqrt(np.nanmean(np.square(e)))) if len(e) else np.nan
            ds_lab = et.loc[c, "dia"] if et.loc[c, "evento"] else np.nan
            ds_sim = dia_shift_sim(s, sim_con)
            filas.append({"cult": c, "dias": len(obs),
                          "rmse_poblacion": rm(sim_pob - obs), "rmse_condicionado": rm(sim_con - obs),
                          "rmse_perfil_promedio": rm(base - obs),
                          "rmse2_modelo": rm(e2_mod), "rmse2_baseline": rm(e2_base),
                          "dia_shift_etiqueta": ds_lab if (np.isfinite(ds_lab) and ds_lab < s.index.max()) else np.nan,
                          "dia_shift_simulado": ds_sim})
    return pd.DataFrame(filas).set_index("cult"), np.mean(params, axis=0)


def ic_pareado(a, b, n=2000):
    rng = np.random.default_rng(SEED)
    d = (a - b).dropna().to_numpy()
    bs = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return d.mean(), np.percentile(bs, [2.5, 97.5])


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")

    resumen = []
    for corte in (CORTE_VCD, 0.75, None):
        S = series(raw_l, et, corte)
        for d in DILUCIONES:
            if corte != CORTE_VCD and d not in (0.0, 0.02):
                continue  # window sensitivity at two dilutions only
            ev, p = evaluar(S, et, d)
            dif_sim, ic_sim = ic_pareado(ev["rmse_condicionado"], ev["rmse_perfil_promedio"])
            dif_2, ic_2 = ic_pareado(ev["rmse2_modelo"], ev["rmse2_baseline"])
            both = ev.dropna(subset=["dia_shift_etiqueta", "dia_shift_simulado"])
            acierto = np.mean(np.abs(both["dia_shift_etiqueta"] - both["dia_shift_simulado"]) <= 1) if len(both) else np.nan
            fila = {"ventana": "completa" if corte is None else f"VCD>={corte:.0%} del max",
                    "dilucion": d, "cultivos": len(ev),
                    "rmse_poblacion": ev["rmse_poblacion"].mean(),
                    "rmse_condicionado": ev["rmse_condicionado"].mean(),
                    "rmse_perfil_promedio": ev["rmse_perfil_promedio"].mean(),
                    "dif_vs_promedio": dif_sim, "dif_ic_bajo": ic_sim[0], "dif_ic_alto": ic_sim[1],
                    "rmse2_modelo": ev["rmse2_modelo"].mean(), "rmse2_baseline": ev["rmse2_baseline"].mean(),
                    "dif2": dif_2, "dif2_ic_bajo": ic_2[0], "dif2_ic_alto": ic_2[1],
                    "shift_en_ventana": len(both), "shift_simulado_pm1": acierto,
                    **{f"param_{n}": v for n, v in zip(NOMBRES, p)}}
            resumen.append(fila)
            print(f"[{fila['ventana']}, d={d:.2f}] profile RMSE: model cond. {fila['rmse_condicionado']:.4f} "
                  f"(population {fila['rmse_poblacion']:.4f}) vs average {fila['rmse_perfil_promedio']:.4f} "
                  f"| dif {dif_sim:+.4f} [{ic_sim[0]:+.4f}, {ic_sim[1]:+.4f}]")
            print(f"      at 2 days: model {fila['rmse2_modelo']:.4f} vs baseline {fila['rmse2_baseline']:.4f} "
                  f"| dif {dif_2:+.4f} [{ic_2[0]:+.4f}, {ic_2[1]:+.4f}] | simulated shift within ±1 day: "
                  f"{acierto:.0%} of {len(both)} | params {np.round(p, 3)}")
            if corte == CORTE_VCD and d == 0.0:
                ev.to_csv(TABLAS / "modelo1_por_cultivo.csv")
    pd.DataFrame(resumen).round(4).to_csv(TABLAS / "modelo1_resumen.csv", index=False)
    print("\nNegative = the model errs less than the baseline. Parameters = mean of the 5 folds "
          "(alfa, beta, k, a_p, a_c).")


if __name__ == "__main__":
    main()
