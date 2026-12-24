"""33 - The two FAITHFUL entries of the benchmark, and the correct metric weight.

WHY THIS SCRIPT

Script 31 put seven published hypotheses into the benchmark, but each as a
reduced form: "its signal inside my logistic regression". With the full articles
in hand, two of those entries can be implemented as WHAT THEIR AUTHORS DID, and
it turns out that one of the two was wrongly described.

1. BEN YAHIA et al. (2016), doi:10.1002/bit.26214. Script 31 fitted two lines to
   LACTATE AGAINST TIME. That is NOT their method. Their segmented regression is
   of the SPECIFIC RATES AGAINST THE SPECIFIC GROWTH RATE mu, with the breaks in
   mu space (they report BP1 = 0.54 +/- 0.06 /day and BP2 = -0.08 +/- 0.06 /day),
   their equation (9):

       r_k(mu) = a_1 mu + b_1 + sum_s a_{s+1} (mu - BP_s) u_s,
       u_s = 1 if mu <= BP_s, 0 if mu > BP_s

   with the constraint |BP1 - BP2| > 0.2 /day and a 95% F test to decide whether
   one more break improves the fit. Here it is reimplemented that way: the
   specific lactate rate q against mu, breaks estimated by grid with least
   squares, number of breaks by F test, and the daily risk is the probability
   that the PREDICTED q is negative. The breaks are estimated ONLY with the
   training folds.

   NOTE on mu: the VCD of this set is min-max normalized over the whole set, so
   mu' = (dVCD_n/dt)/VCD_n is NOT the real specific rate (the shift of the
   minimum does not cancel): it depends on the level and is not a monotone
   transform of it. That is
   why the published breaks of 0.54 and -0.08 /day cannot be transferred and are
   re-estimated here, which is what their own procedure requires.

2. LI et al. (2026), doi:10.1002/bit.70417. Script 31 used "day + pH + daily
   change of pH" in a logistic. Their real algorithm is a RULE, their equation
   (14): the switch is the first instant at which the derivative of the smoothed
   pH exceeds a threshold,

       t_switch = min { t : d f(pH)/dt >= 0.05 }

   because lactate consumption raises pH. Here it is reimplemented as a rule:
   first day on which the daily difference of the smoothed pH exceeds a threshold
   fitted ONLY with the training folds. They read online pH every 30 s and smooth
   it with Savitzky-Golay removing the feeding spikes; here there is one pH per
   day, so the derivative is a daily difference and their threshold of 0.05
   cannot be transferred because pH is normalized.

CAUSALITY. Both entries only see data up to the day being scored: the rates are
backward differences and pH is smoothed with the previous days. An earlier
version used np.gradient and a centred mean, which look at day t+1 and favoured
both entries (detected in a later review).

3. THE METRIC WEIGHT. Heagerty and Zheng (2005), doi:10.1111/j.0006-341X.
   2005.030814.x, define the incident/dynamic AUC as

       AUC(t) = P(M_j > M_k | T_j = t, T_k > t)

   which is exactly the within-day AUC of this work: cases are those that have
   the event THAT day, controls those that remain at risk. But they also show
   which weight makes the time average equal to the concordance index:

       w(t) = 2 f(t) S(t),   C_tau = integral AUC(t) w_tau(t) dt

   The manuscript averaged with weight = events of the day, which is proportional
   to f(t) and lacks the factor S(t). Here both are computed and compared, to
   report the correct one.

OUTPUT
   outputs/tablas/33_benchmark_fiel.csv
   outputs/tablas/33_peso_metrica.csv
   outputs/tablas/33_quiebres_ben_yahia.csv

Run:  python analysis/33_benchmark_fiel.py
      python analysis/33_benchmark_fiel.py --centred   # for comparison only: centred
      differences, which look one day ahead; writes 33_benchmark_centrado.csv

Developed by Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
s27 = import_module("27_parsimonia_y_rivales")

SEED = 0
N_BOOT = 300
DIA_MINIMO = 4
N_SPLITS = 5
N_REPS = 5
SEP_MINIMA = 0.2       # |BP1 - BP2| > 0.2, Ben Yahia's constraint
ALFA_F = 0.05          # 95% F test, as they do
CENTRADO = "--centred" in sys.argv[1:]   # look-ahead variant, for comparison only


# --------------------------------------------------------------- Ben Yahia
def ajusta_segmentada(mu, r, bps):
    """Ben Yahia's equation (9): lines joined at the given breaks.

    Returns (beta, sse, X). u_s = 1 if mu <= BP_s, which is their convention.
    """
    cols = [np.ones_like(mu), mu]
    for bp in bps:
        cols.append((mu - bp) * (mu <= bp))
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, r, rcond=None)
    sse = float(np.sum((r - X @ beta) ** 2))
    return beta, sse, X


def elige_quiebres(mu, r):
    """Number and value of the breaks: grid + F test, up to two."""
    qs = np.quantile(mu, np.linspace(0.1, 0.9, 25))
    n = len(mu)
    beta0, sse0, X0 = ajusta_segmentada(mu, r, [])
    mejor = {"bps": [], "beta": beta0, "sse": sse0, "p": X0.shape[1]}

    # one break
    cand1 = None
    for bp in qs:
        b, s, X = ajusta_segmentada(mu, r, [bp])
        if np.linalg.matrix_rank(X) < X.shape[1]:
            continue
        if cand1 is None or s < cand1["sse"]:
            cand1 = {"bps": [bp], "beta": b, "sse": s, "p": X.shape[1]}
    if cand1 is None:
        return mejor
    if not prueba_f(mejor, cand1, n):
        return mejor
    mejor = cand1

    # two breaks, with their minimum separation
    cand2 = None
    for i, bp1 in enumerate(qs):
        for bp2 in qs[i + 1:]:
            if abs(bp1 - bp2) <= SEP_MINIMA:
                continue
            b, s, X = ajusta_segmentada(mu, r, [bp1, bp2])
            if np.linalg.matrix_rank(X) < X.shape[1]:
                continue
            if cand2 is None or s < cand2["sse"]:
                cand2 = {"bps": [bp1, bp2], "beta": b, "sse": s, "p": X.shape[1]}
    if cand2 is not None and prueba_f(mejor, cand2, n):
        mejor = cand2
    return mejor


def prueba_f(reducido, completo, n):
    """95% nesting F, as in their estimation section."""
    dfn = completo["p"] - reducido["p"]
    dfd = n - completo["p"]
    if dfn <= 0 or dfd <= 0 or completo["sse"] <= 0:
        return False
    f = ((reducido["sse"] - completo["sse"]) / dfn) / (completo["sse"] / dfd)
    return bool(1 - f_dist.cdf(f, dfn, dfd) < ALFA_F)


def predice_segmentada(modelo, mu):
    _, _, X = ajusta_segmentada(mu, np.zeros_like(mu), modelo["bps"])
    return X @ modelo["beta"]


# ------------------------------------------------------------------- data
def diferencia_hacia_atras(v, d):
    """(v_t - v_{t-1}) / (d_t - d_{t-1}): uses only day t and the previous one.

    A centred difference (np.gradient) would use day t+1, which does not yet exist
    when day t is scored: it is information from the future.
    """
    if CENTRADO:
        return np.gradient(v, d)
    return np.concatenate([[np.nan], np.diff(v) / np.diff(d)])


def suaviza_hacia_atras(s):
    """Moving average of days t-2, t-1 and t (never t+1)."""
    return s.rolling(3, min_periods=1, center=CENTRADO).mean()


def arma_mu_y_q(raw_l, pp):
    """mu' and q per culture and day, aligned with the person-period format."""
    mu, q = {}, {}
    for cult, g in raw_l.sort_values("day").groupby("cult"):
        d = g["day"].to_numpy(float)
        X = g["VCD"].to_numpy(float)
        L = g["[Lactate]"].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            dX = diferencia_hacia_atras(X, d)
            m = dX / X                       # proxy of mu, see the header
            dL = diferencia_hacia_atras(L, d)
            qq = dL / X                      # specific lactate rate
        for dd, a, b in zip(d, m, qq):
            mu[(cult, int(dd))] = a
            q[(cult, int(dd))] = b
    pp = pp.copy()
    pp["mu"] = [mu.get((c, int(d)), np.nan) for c, d in zip(pp["cult"], pp["dia"])]
    pp["q"] = [q.get((c, int(d)), np.nan) for c, d in zip(pp["cult"], pp["dia"])]
    return pp


def pliegues(pp):
    y = pp["y"].to_numpy()
    grupos = pp["cult"].to_numpy()
    for rep in range(N_REPS):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(pp, y, grupos):
            yield tr, te


def fuera_de_fold_ben_yahia(pp):
    """Risk = -q predicted by the segmented fit trained ONLY on training."""
    acum = np.zeros(len(pp))
    veces = np.zeros(len(pp))
    quiebres = []
    for tr, te in pliegues(pp):
        d = pp.iloc[tr]
        m = np.isfinite(d["mu"]) & np.isfinite(d["q"])
        if m.sum() < 30:
            continue
        modelo = elige_quiebres(d.loc[m, "mu"].to_numpy(), d.loc[m, "q"].to_numpy())
        quiebres.append({"n_quiebres": len(modelo["bps"]),
                         "bp1": modelo["bps"][0] if modelo["bps"] else np.nan,
                         "bp2": modelo["bps"][1] if len(modelo["bps"]) > 1 else np.nan})
        mu_te = pp.iloc[te]["mu"].to_numpy()
        pred = np.where(np.isfinite(mu_te), predice_segmentada(modelo, np.nan_to_num(mu_te)), np.nan)
        ok = np.isfinite(pred)
        acum[te[ok]] += -pred[ok]      # more negative predicted q = more risk
        veces[te[ok]] += 1
    with np.errstate(invalid="ignore"):
        p = acum / veces
    p[veces == 0] = np.nanmedian(p)
    return p, pd.DataFrame(quiebres)


def fuera_de_fold_li(pp):
    """Li's rule: first day with daily difference of smoothed pH >= threshold.

    The threshold is chosen on training by maximizing the within-day AUC, which is
    what they do ("the threshold is an estimation based on the training runs").
    """
    pp = pp.sort_values(["cult", "dia"]).copy()
    pp["dph_s"] = (pp.groupby("cult")["ph"]
                     .transform(suaviza_hacia_atras)
                     .groupby(pp["cult"]).diff())
    rejilla = np.nanquantile(pp["dph_s"], np.linspace(0.5, 0.98, 25))
    acum = np.zeros(len(pp)); veces = np.zeros(len(pp))
    umbrales = []
    for tr, te in pliegues(pp):
        d = pp.iloc[tr]
        mejor_u, mejor_a = None, -np.inf
        for u in rejilla:
            s = (d["dph_s"].to_numpy() >= u).astype(float)
            try:
                a, _ = s27.auc_dentro_del_dia(d.reset_index(drop=True), s)
            except (ValueError, ZeroDivisionError):
                continue
            if np.isfinite(a) and a > mejor_a:
                mejor_u, mejor_a = u, a
        if mejor_u is None:
            continue
        umbrales.append(mejor_u)
        acum[te] += (pp.iloc[te]["dph_s"].to_numpy() >= mejor_u).astype(float)
        veces[te] += 1
    with np.errstate(invalid="ignore"):
        p = acum / veces
    p[veces == 0] = 0.0
    return np.nan_to_num(p), float(np.median(umbrales)) if umbrales else np.nan


# ----------------------------------------------- the Heagerty and Zheng weight
def auc_dentro_del_dia_pesado(pp, p, peso):
    """Average of AUC(t) with weight = events of the day or w(t) = 2 f(t) S(t)."""
    d = pp.assign(p=p)
    total = pp["cult"].nunique()
    # empirical f(t) and S(t) on the risk set of each day
    filas = []
    for dia, g in d.groupby("dia"):
        if g["y"].nunique() < 2:
            continue
        a = roc_auc_score(g["y"], g["p"])
        n_ev, n_riesgo = int(g["y"].sum()), len(g)
        filas.append({"dia": int(dia), "auc": a, "eventos": n_ev, "en_riesgo": n_riesgo})
    t = pd.DataFrame(filas)
    if peso == "eventos":
        w = t["eventos"].to_numpy(float)
    else:
        # f(t) = events of the day / cultures; S(t) = at risk / cultures
        f_t = t["eventos"].to_numpy(float) / total
        s_t = t["en_riesgo"].to_numpy(float) / total
        w = 2.0 * f_t * s_t
    return float(np.sum(t["auc"].to_numpy() * w) / np.sum(w)), t


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = est.persona_periodo(raw_l, et, adelanto=1).sort_values(["cult", "dia"]).reset_index(drop=True)
    pp = arma_mu_y_q(raw_l, pp)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    cols_full = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]
    p_full = c15.predicciones_fuera_de_fold(pp, cols_full)
    p_dia = c15.predicciones_fuera_de_fold(pp, dia)

    p_by, quiebres = fuera_de_fold_ben_yahia(pp)
    p_li, umbral_li = fuera_de_fold_li(pp)

    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    y = pp["y"].to_numpy()
    pp4 = pp[tarde].reset_index(drop=True)

    # versions fitted with ALL the data, to measure the stratification bias the
    # same way as in script 31
    m_all = np.isfinite(pp["mu"]) & np.isfinite(pp["q"])
    modelo_all = elige_quiebres(pp.loc[m_all, "mu"].to_numpy(), pp.loc[m_all, "q"].to_numpy())
    mu_all = np.nan_to_num(pp["mu"].to_numpy())
    p_by_all = np.where(np.isfinite(pp["mu"]), -predice_segmentada(modelo_all, mu_all), np.nan)
    p_by_all = np.nan_to_num(p_by_all, nan=float(np.nanmedian(p_by_all)))

    ppo = pp.sort_values(["cult", "dia"]).copy()
    ppo["dph_s"] = (ppo.groupby("cult")["ph"]
                      .transform(suaviza_hacia_atras)
                      .groupby(ppo["cult"]).diff())
    rej = np.nanquantile(ppo["dph_s"], np.linspace(0.5, 0.98, 25))
    mejor_u, mejor_a = rej[0], -np.inf
    for u in rej:
        try:
            a, _ = s27.auc_dentro_del_dia(ppo.reset_index(drop=True),
                                          (ppo["dph_s"].to_numpy() >= u).astype(float))
        except (ValueError, ZeroDivisionError):
            continue
        if np.isfinite(a) and a > mejor_a:
            mejor_u, mejor_a = u, a
    p_li_all = (ppo["dph_s"].to_numpy() >= mejor_u).astype(float)

    p_full_all = c15.modelo_robusto().fit(pp[cols_full], pp["y"]).predict_proba(pp[cols_full])[:, 1]
    p_dia_all = c15.modelo_robusto().fit(pp[dia], pp["y"]).predict_proba(pp[dia])[:, 1]
    todos = {"B0_calendario": p_dia_all,
             "B2f_Li2026_regla_de_pH (fiel)": p_li_all,
             "B7f_BenYahia2016_segmentada_en_mu (fiel)": p_by_all,
             "B9_este_trabajo_23var": p_full_all}

    entradas = {
        "B0_calendario": p_dia,
        "B2f_Li2026_regla_de_pH (fiel)": p_li,
        "B7f_BenYahia2016_segmentada_en_mu (fiel)": p_by,
        "B9_este_trabajo_23var": p_full,
    }
    filas = []
    for k, p in entradas.items():
        comun, _ = s27.auc_dentro_del_dia(pp4, p[tarde])
        ic = s27.ic_auc_dentro_del_dia(pp4, p[tarde])
        td, _ = s27.auc_dentro_del_dia(pp4, todos[k][tarde])
        filas.append({"entrada": k,
                      "auc_dia4mas": roc_auc_score(y[tarde], p[tarde]),
                      "auc_dentro_del_dia": comun, "ic_bajo": ic[0], "ic_alto": ic[1],
                      "auc_dentro_del_dia_todos_los_datos": td,
                      "sesgo_de_estratificacion": td - comun})
    res = pd.DataFrame(filas)

    difs = []
    for k, p in entradas.items():
        if k == "B9_este_trabajo_23var":
            continue
        _, ic = c15.bootstrap_auc(pp4, p[tarde], p_full[tarde], n=N_BOOT)
        difs.append({"comparacion": f"modelo completo - {k}",
                     "dif_auc_dia4mas": roc_auc_score(y[tarde], p_full[tarde]) - roc_auc_score(y[tarde], p[tarde]),
                     "ic_bajo": ic[0], "ic_alto": ic[1],
                     "ic_excluye_0": bool(ic[0] > 0 or ic[1] < 0)})
    res = res.merge(pd.DataFrame(difs).assign(
        entrada=lambda t: t["comparacion"].str.replace("modelo completo - ", "", regex=False)),
        on="entrada", how="left")

    pesos = []
    for k, p in (("modelo completo", p_full), ("solo el calendario", p_dia)):
        a_ev, _ = auc_dentro_del_dia_pesado(pp4, p[tarde], "eventos")
        a_hz, tabla = auc_dentro_del_dia_pesado(pp4, p[tarde], "heagerty")
        pesos.append({"modelo": k, "peso_eventos": a_ev, "peso_heagerty_zheng": a_hz,
                      "diferencia": a_hz - a_ev})
    pesos = pd.DataFrame(pesos)

    print(f"{len(pp)} rows, {pp['cult'].nunique()} cultures, {int(y.sum())} events")
    print(f"threshold of Li's rule, median of the folds: {umbral_li:.5f}\n")
    print("=== Faithful entries under the same protocol (days >= 4) ===")
    print(res.round(4).to_string(index=False))
    print("\n=== Ben Yahia breaks estimated on the training folds ===")
    print(quiebres.describe().round(4).to_string())
    print("\n=== The weight of the within-day AUC average ===")
    print(pesos.round(4).to_string(index=False))

    if CENTRADO:
        res.round(5).to_csv(TABLAS / "33_benchmark_centrado.csv", index=False)
        return
    res.round(5).to_csv(TABLAS / "33_benchmark_fiel.csv", index=False)
    pesos.round(5).to_csv(TABLAS / "33_peso_metrica.csv", index=False)
    quiebres.round(5).to_csv(TABLAS / "33_quiebres_ben_yahia.csv", index=False)
    print(f"\nWritten to {TABLAS}/33_*.csv")


if __name__ == "__main__":
    main()
