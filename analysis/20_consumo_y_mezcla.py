"""20 - Two modifications of model 2 suggested by the literature review.

A. SATURABLE PER-CELL CONSUMPTION
   Model 2 consumes lactate as k*L*IVCD (first order in L). The literature
   measures almost constant specific consumption rates while there is lactate
   (Lopez-Meza 2016; Okamura 2024; Ben Yahia 2017) or uses a saturable form
   (Xing 2024; Wang 2026). Here:
       consumption = F * q_c * L/(K + L) * IVCD
   large K -> back to first order (k = q_c/K): the test is nested.
   small K -> almost zero order: consumes at a constant rate until depletion.
   K is NOT fitted with the test cultures: in each fold it is chosen from a grid
   with the fitting error on the training cultures.
   Previous diagnosis without a model (in this script, part 0): the specific
   consumption rate after the shift against lactate relative to the culture's
   peak.

B. THE SHIFT AS A CULTURE EVENT (MIXTURE OF TRAJECTORIES)
   Model 2 mixes RATES: a day with F = 0.5 produces at half and consumes at half.
   That amounts to reading F as the fraction of cells that have already changed
   (as Wang 2026). Our F is something else: the probability that the culture has
   already changed. The form coherent with that reading is to average
   TRAJECTORIES: simulate an abrupt change on each possible day tau and weight
   each trajectory by P(tau) = F_tau - F_(tau-1); the rest (1 - F_last) is
   "does not change within the window".

Both are evaluated with a perfect switch (labelled shift: isolates the kinetics)
and with predicted F (real use), with the same split and validation grouped by
culture as scripts 17 and 18. The structure control (risk with day only) is also
repeated with the new consumption, to see whether the conclusion "the structure
alone adds nothing" changes.

CONSUMPTION FLOOR (correction from a later review): with min-max data 0 is the
minimum of the dataset, not necessarily zero lactate. The saturable form uses
(L - L*)+ / (K + (L - L*)+), where L* is the normalized lactate level at which
consumption stops. (K, L*) are chosen together in each fold with the training
cultures only. An earlier version tried only L* <= 0 and concluded that "the data
prefer L* = 0"; that was circular and was discarded. L* is NOT interpreted as a
concentration.

All fits use each training culture's own alfa (fixed effects; see m1.ajustar_ef).

Additional metric (suggested by the review): RESTART at the shift. With the
labelled shift, simulation starts from the lactate observed on the shift day
onwards; thus only the shape of consumption counts, not what happened before.

DECISION RULES (fixed before running):
  A is adopted if, with a perfect switch AND with predicted F, the RMSE of the
    days after the shift improves over first order with a paired CI (bootstrap by
    culture) completely < 0, and the chosen K does not sit at the upper end of
    the grid in most folds.
  B is adopted if it improves the post-shift RMSE over the mixture of rates with
    CI < 0 and does not worsen the exact-day hit rate.
If they are not met, it is reported all the same: that is also a result.

Run:  python analysis/20_consumo_y_mezcla.py

Developed by Arturo Rodriguez.
"""

import warnings
from importlib import import_module

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from _comun import TABLAS, cargar

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
m1 = import_module("17_modelo1_crecimiento")
m2 = import_module("18_modelo2_dos_estados")

# K in units of normalized lactate (peaks are usually between 0.1 and 0.4).
# np.inf = first order (the current form).
REJILLA_K = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
# floor L* (in normalized lactate): positive = consumption stops above the data's 0
REJILLA_PISO = [-0.05, -0.02, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07]
LINEAL = (np.inf, 0.0)  # first order


def g(L, forma):
    """Dependence of consumption on lactate. forma = (K, floor). K = inf -> first order."""
    K, piso = forma
    L = np.maximum(L, 0.0)
    if np.isinf(K):
        return L
    Lp = np.maximum(L - piso, 0.0)
    return Lp / (K + Lp)


# ---------------------------------------------------------------- model 2 with g(L)
def matriz(s, F, mu, sd, K):
    L, X = s["L"].to_numpy(), s["X"].to_numpy()
    dXp = np.maximum(np.diff(X), 0)
    ivcd = (X[:-1] + X[1:]) / 2
    ph = np.nan_to_num((s["ph_prev"].to_numpy()[:-1] - mu[0]) / sd[0])
    co = np.nan_to_num((s["pco2_prev"].to_numpy()[:-1] - mu[1]) / sd[1])
    f = F[:-1]
    A = np.column_stack([(1 - f) * dXp, (1 - f) * ivcd, -f * g(L[:-1], K) * ivcd,
                         (1 - f) * dXp * ph, (1 - f) * dXp * co])
    return A, np.diff(L)


def ajustar(S, cultivos, et, mu, sd, forma):
    bl = [matriz(S[c], m2.f_obs(S[c], et.loc[c]), mu, sd, forma) for c in cultivos]
    return m1.ajustar_ef(bl, [0, 0, -np.inf, -np.inf])


def elegir_forma(S, tr, et, mu, sd):
    """(K, floor) with the lowest TRAINING fitting error (never looks at the test cultures).
    First order competes in the same grid: if it wins, it is used.
    """
    candidatos = [LINEAL] + [(K, pz) for K in REJILLA_K for pz in REJILLA_PISO]
    errores = {f: ajustar(S, tr, et, mu, sd, f)[1] for f in candidatos}
    f = min(errores, key=errores.get)
    return f, ajustar(S, tr, et, mu, sd, f)[0]


def lam_pooling(S, cultivos, et, p, mu, sd, K):
    est_a, se2, res = [], [], []
    for c in cultivos:
        A, y = matriz(S[c], m2.f_obs(S[c], et.loc[c]), mu, sd, K)
        base, x = A[:, 1:] @ p[1:], A[:, 0]
        den = x @ x
        if den > 1e-10:
            a_i = x @ (y - base) / den
            r = y - base - a_i * x
            res.extend(r); est_a.append(a_i)
            se2.append(np.var(r) / den if len(r) > 1 else np.nan)
    return np.var(res) / max(np.nanvar(est_a) - np.nanmean(se2), 1e-6)


def alfa(s, F, p, mu, sd, lam, K, hasta=4):
    A, y = matriz(s.loc[:hasta], F[:len(s.loc[:hasta])], mu, sd, K)
    if len(y) == 0:
        return p[0]
    base = A[:, 1:] @ p[1:]
    x = A[:, 0]
    return max((x @ (y - base) + lam * p[0]) / (x @ x + lam), 0.0)


def simular(s, F, p, a, mu, sd, K, i0=0):
    A, _ = matriz(s, F, mu, sd, K)
    L, X = s["L"].to_numpy(), s["X"].to_numpy()
    sim = np.full(len(L), np.nan)
    sim[i0] = L[i0]
    for t in range(i0, len(L) - 1):
        ivcd = (X[t] + X[t + 1]) / 2
        prod = (1 - F[t]) * (a * max(X[t + 1] - X[t], 0) + p[1] * ivcd) + p[3] * A[t, 3] + p[4] * A[t, 4]
        sim[t + 1] = max(sim[t] + prod - F[t] * p[2] * g(np.array([sim[t]]), K)[0] * ivcd, 0.0)
    return sim


def mezcla_trayectorias(s, F, p, mu, sd, lam, K):
    """Average of trajectories with an abrupt change on each day tau, weighted by P(tau)."""
    d = s.index.to_numpy()
    Pc = np.concatenate([[0.0], F])
    P = np.diff(Pc)                      # P(tau = d_i)
    P = np.clip(P, 0, None)
    p_nunca = max(1 - F[-1], 0.0)
    total = np.zeros(len(d))
    for i, w in enumerate(P):
        if w < 1e-6:
            continue
        Fh = (d >= d[i]).astype(float)
        total += w * simular(s, Fh, p, alfa(s, Fh, p, mu, sd, lam, K), mu, sd, K)
    if p_nunca > 1e-6:
        F0 = np.zeros(len(d))
        total += p_nunca * simular(s, F0, p, alfa(s, F0, p, mu, sd, lam, K), mu, sd, K)
    tau_modal = d[int(np.argmax(P))] if P.max() >= p_nunca else np.nan
    return total / max(P.sum() + p_nunca, 1e-9), tau_modal


# ---------------------------------------------------------------- evaluation
def rmse(e):
    e = np.asarray(e, float)
    return float(np.sqrt(np.nanmean(e ** 2))) if np.isfinite(e).any() else np.nan


def correr(S, pp, pp_ciego, et, cols, etiqueta):
    cult = np.array(sorted(S))
    filas, ks = [], []
    for tr_i, te_i in GroupKFold(n_splits=5).split(cult, groups=cult):
        tr, te = cult[tr_i], cult[te_i]
        todo = pd.concat([S[c] for c in tr])
        mu = (todo["ph_prev"].mean(), todo["pco2_prev"].mean())
        sd = (todo["ph_prev"].std(), todo["pco2_prev"].std())
        Fp = m2.riesgo_predicho(pp_ciego, pp[pp["cult"].isin(tr)], cols, te)
        K_sat, p_sat = elegir_forma(S, tr, et, mu, sd)
        ks.append(K_sat)
        p_lin, _ = ajustar(S, tr, et, mu, sd, LINEAL)
        modelos = {"lineal": (LINEAL, p_lin), "saturable": (K_sat, p_sat)}
        lams = {k: lam_pooling(S, tr, et, pk, mu, sd, Kk) for k, (Kk, pk) in modelos.items()}
        for c in te:
            s = S[c]
            obs = s["L"].to_numpy()
            ds = et.loc[c, "dia"] if et.loc[c, "evento"] and et.loc[c, "dia"] < s.index.max() else np.nan
            post = s.index.to_numpy() > ds if np.isfinite(ds) else np.zeros(len(s), bool)
            F_pred = Fp[c].reindex(s.index).fillna(0).to_numpy() if c in Fp else np.zeros(len(s))
            F_or = m2.f_obs(s, et.loc[c])
            res = {"cult": c, "dia_shift": ds}
            for nombre, (K, p) in modelos.items():
                for fn, F in (("techo", F_or), ("pred", F_pred)):
                    sim = simular(s, F, p, alfa(s, F, p, mu, sd, lams[nombre], K), mu, sd, K)
                    res[f"{nombre}_{fn}_rmse"] = rmse(sim - obs)
                    res[f"{nombre}_{fn}_post"] = rmse((sim - obs)[post]) if post.any() else np.nan
                    res[f"{nombre}_{fn}_shift"] = m1.dia_shift_sim(s, sim)
                    if fn == "techo" and post.any():
                        # restart: from the lactate observed on the shift day
                        i_s = int(np.flatnonzero(s.index.to_numpy() == ds)[0])
                        a_ = alfa(s, F, p, mu, sd, lams[nombre], K)
                        sr = simular(s, F, p, a_, mu, sd, K, i0=i_s)
                        res[f"{nombre}_reinicio_post"] = rmse((sr - obs)[post])
                mez, tau = mezcla_trayectorias(s, F_pred, p, mu, sd, lams[nombre], K)
                res[f"{nombre}_mezcla_rmse"] = rmse(mez - obs)
                res[f"{nombre}_mezcla_post"] = rmse((mez - obs)[post]) if post.any() else np.nan
                res[f"{nombre}_mezcla_tau"] = tau
            filas.append(res)
    df = pd.DataFrame(filas).set_index("cult")
    df.columns = [f"{etiqueta}_{c}" if c != "dia_shift" else c for c in df.columns]
    return df, ks


def diagnostico_sin_modelo(S, et):
    """Specific consumption rate after the shift against lactate relative to the peak."""
    filas = []
    for c, s in S.items():
        if not et.loc[c, "evento"]:
            continue
        X, L, d = s["X"].to_numpy(), s["L"].to_numpy(), s.index.to_numpy()
        for i in range(len(d) - 1):
            ivcd = (X[i] + X[i + 1]) / 2
            if d[i] >= et.loc[c, "dia"] and ivcd > 0 and L.max() > 0:
                filas.append({"cult": c, "L_rel_pico": L[i] / L.max(), "q_consumo": -(L[i + 1] - L[i]) / ivcd})
    f = pd.DataFrame(filas)
    f["tramo"] = pd.cut(f["L_rel_pico"], [0, 0.25, 0.5, 0.75, 1.0001],
                        labels=["0-25%", "25-50%", "50-75%", "75-100%"])
    t = f.groupby("tramo", observed=True)["q_consumo"].agg(["count", "median"]).reset_index()
    rho = [spearmanr(gg["q_consumo"], gg["L_rel_pico"])[0] for _, gg in f.groupby("cult") if len(gg) >= 4]
    return t, float(np.nanmedian(rho)), len(rho), len(f), f["cult"].nunique()


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    S = m1.series(raw_l, et, m1.CORTE_VCD)

    print("=== 0. Diagnosis without a model: per-cell consumption after the shift ===")
    t0, rho, n_rho, n_pares, n_cult = diagnostico_sin_modelo(S, et)
    print(f"{n_pares} post-shift intervals in {n_cult} cultures")
    print(t0.round(4).to_string(index=False))
    print(f"Spearman within culture (q vs lactate), median of {n_rho} cultures: {rho:.2f}")
    t0.round(4).to_csv(TABLAS / "consumo_vs_lactato.csv", index=False)

    pp = est.persona_periodo(raw_l, et, adelanto=1)
    ciego = et.copy(); ciego["evento"] = False; ciego["tiempo"] = ciego["ultimo_dia"]
    pp_ciego = est.persona_periodo(raw_l, ciego, adelanto=1)
    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    m3 = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]

    t, ks = correr(S, pp, pp_ciego, et, m3, "M2")
    tc, _ = correr(S, pp, pp_ciego, et, dia, "control")
    t = t.join(tc.drop(columns="dia_shift"))
    t.to_csv(TABLAS / "modelo2_consumo_mezcla_por_cultivo.csv")
    print("\nK chosen per fold (training):", ks)

    lab = t["dia_shift"]
    def exacto(col):
        ok = lab.notna()
        return float((t.loc[ok, col] == lab[ok]).sum() / ok.sum())
    def pm1(col):
        ok = lab.notna()
        return float(((t.loc[ok, col] - lab[ok]).abs() <= 1).sum() / ok.sum())

    filas = []
    def comparar(nombre, a, b, metrica):
        d, ic = m1.ic_pareado(t[a], t[b])
        filas.append({"comparacion": nombre, "metrica": metrica, "modelo": t[a].mean(), "referencia": t[b].mean(),
                      "dif": d, "ic_bajo": ic[0], "ic_alto": ic[1]})
    comparar("A saturable vs lineal (reinicio en el shift real)", "M2_saturable_reinicio_post",
             "M2_lineal_reinicio_post", "RMSE despues del shift")
    for fn, txt in (("techo", "interruptor perfecto"), ("pred", "F predicho")):
        comparar(f"A saturable vs lineal ({txt})", f"M2_saturable_{fn}_post", f"M2_lineal_{fn}_post", "RMSE despues del shift")
        comparar(f"A saturable vs lineal ({txt})", f"M2_saturable_{fn}_rmse", f"M2_lineal_{fn}_rmse", "RMSE del perfil")
    for k in ("lineal", "saturable"):
        comparar(f"B mezcla de trayectorias vs de tasas ({k})", f"M2_{k}_mezcla_post", f"M2_{k}_pred_post", "RMSE despues del shift")
        comparar(f"B mezcla de trayectorias vs de tasas ({k})", f"M2_{k}_mezcla_rmse", f"M2_{k}_pred_rmse", "RMSE del perfil")
    comparar("control de estructura con consumo saturable (riesgo solo dia vs M2)", "control_saturable_pred_rmse",
             "M2_saturable_pred_rmse", "RMSE del perfil")
    res = pd.DataFrame(filas)
    res.round(4).to_csv(TABLAS / "modelo2_consumo_mezcla.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n" + res.round(4).to_string(index=False))

    tiempo = pd.DataFrame([
        {"metodo": "M2 lineal, mezcla de tasas", "exacto": exacto("M2_lineal_pred_shift"), "pm1": pm1("M2_lineal_pred_shift")},
        {"metodo": "M2 saturable, mezcla de tasas", "exacto": exacto("M2_saturable_pred_shift"), "pm1": pm1("M2_saturable_pred_shift")},
        {"metodo": "M2 mezcla de trayectorias (tau mas probable)", "exacto": exacto("M2_saturable_mezcla_tau"),
         "pm1": pm1("M2_saturable_mezcla_tau")},
    ])
    tiempo.round(4).to_csv(TABLAS / "modelo2_consumo_mezcla_tiempo.csv", index=False)
    print("\n" + tiempo.round(3).to_string(index=False))
    print(f"\nFirst order chosen in {sum(np.isinf(f[0]) for f in ks)} of {len(ks)} folds")

    formas = pd.DataFrame([{"fold": i + 1, "K": f[0], "piso": f[1]} for i, f in enumerate(ks)])
    formas.to_csv(TABLAS / "modelo2_consumo_formas.csv", index=False)
    print("\nForm chosen per fold (training):")
    print(formas.to_string(index=False))


if __name__ == "__main__":
    main()
