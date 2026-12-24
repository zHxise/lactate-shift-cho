"""25 - Time-to-event metrics, calibration, clinical utility and coefficients.

WHY THIS SCRIPT

Two reasonable objections to the daily risk model (scripts 12 and 15):

(a) The PER-ROW AUC is not a survival metric. It measures whether, among all
    culture-day rows, those that are "today is the last day of production" have
    more risk than the rest; it mixes rows of the same culture and says nothing
    about the ORDER of the times to event between cultures. The proper metrics
    of the problem are the discrete-time C-index (concordance between the time
    to event and predicted survival, Antolini's version for discrete times) and
    the time-dependent AUC (on each day t, separate the cultures that have
    already shifted from those that have not).
(b) The coefficients are not published. Without them nobody can reproduce a
    prediction or criticise the model; the odds-ratio table of script 15 is not
    enough because it lacks the intercept and the centring and scale values of
    the preprocessing.

In addition, an alarm model needs two things that no AUC answers: how well
calibrated the daily risk is (whether "20% risk" means it happens 20% of the
time) and whether using it yields more than the two trivial strategies ("always
alarm" and "never alarm") over a range of thresholds.

WHAT IT DOES

A. DISCRIMINATION
   - Per-row AUC (the one that already existed), on all rows and on days >= 4.
   - Discrete-time C-index: for each pair of comparable cultures (i with event
     at t_i, j still at risk after t_i), it is concordant if the predicted
     survival of i at t_i is lower than that of j.
     S_c(t) = prod_{s <= t} (1 - h_s) with the out-of-fold daily risks h.
   - Time-dependent AUC: on each day t, among the cultures still at risk at the
     start of that day, separate those that shift within the horizon (1 day, and
     also 2 days, which is the anticipation asked for) from those that remain at
     risk afterwards. The marker is the risk of day t. The classical
     "cumulative" version is not computed because after the shift the culture
     stops contributing rows and its risk is no longer updated: any F_c(t) of a
     culture that has already shifted would be frozen and the comparison would
     come out inverted by construction.
   All with the "day only" rival beside it, which is the one that matters.

B. CALIBRATION of the daily risk on days >= 4: deciles of predicted risk against
   the observed event frequency, with Wilson interval, plus the calibration
   slope and intercept (logistic regression of the label on the logit of the
   predicted risk: slope 1 and intercept 0 = perfect calibration).

C. DECISION CURVE (net benefit) on the same rows:
       NB(pt) = TP/N - (FP/N) * pt/(1 - pt)
   with pt the alarm threshold, against "always alarm" (NB = prevalence -
   (1 - prevalence) * pt/(1 - pt)) and "never alarm" (NB = 0). The threshold pt
   reads as the trade-off the operator accepts: at pt = 0.2 they are willing to
   check 4 extra cultures for each anticipated shift.

D. COEFFICIENTS of the final model refitted with ALL cultures (it is not the
   validation model: it is the one that would be published). For each variable:
   coefficient, odds ratio per interquartile range, and the centring and scale
   values of the RobustScaler plus the imputation median, which is all that is
   needed to reproduce a prediction by hand:

       z = intercept + sum_j coef_j * (x_j - centre_j) / scale_j
       h = 1 / (1 + exp(-z))

   where x_j is the value of the day (if missing, the imputation median). The
   culture-day indicators are included (d3..d11 and d12p; day 2 is the reference
   category), which are the baseline risk and which script 12 removed from its
   table. For those indicators the interquartile range is 0 and RobustScaler
   leaves the scale at 1, so their odds ratio is that of the day against day 2.
   The CIs are those of script 15 (bootstrap of cultures).

OUTPUTS
   outputs/tablas/25_metricas_evento.csv      (blocks A, B and C, long format)
   outputs/tablas/25_coeficientes_modelo.csv  (block D)
   outputs/figuras/fig6_calibracion_riesgo.png  and copy in docs/figuras/

Requires: the dataset in data/raw/ and script 11 run
(outputs/tablas/etiquetas_evento_tasa.csv).

Run:  python analysis/25_metricas_evento.py
      (takes less than 1 min; almost all of it is the bootstrap of coefficients)

Developed by Arturo Rodriguez.
"""

import shutil
import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _comun import FIGURAS, TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
fig19 = import_module("19_figuras")   # palette and rcParams of the repo figures

import matplotlib.pyplot as plt  # noqa: E402  (19_figuras already set the Agg backend)

SEED = 0
DIA_MINIMO = 4
DECILES = 10
UMBRALES_NB = np.round(np.arange(0.02, 0.62, 0.02), 2)
MIN_POR_GRUPO = 5   # minimum of cases and of controls to report an AUC


# ------------------------------------------------------------------ A
def curvas_por_cultivo(pp: pd.DataFrame, p: np.ndarray):
    """Discrete survival per culture and its time to event.

    S_c(t) = prod_{s <= t} (1 - h_s) with the out-of-fold daily risks. Returns
    {culture: Series S indexed by day} and a table with event and time (shift day,
    or last observed day if censored).
    """
    d = pp.assign(h=p).sort_values(["cult", "dia"])
    sup, info = {}, []
    for c, g in d.groupby("cult"):
        sup[c] = pd.Series(np.cumprod(1 - g["h"].to_numpy()),
                           index=g["dia"].to_numpy().astype(int))
        evento = bool(g["y"].sum() > 0)
        t = int(g.loc[g["y"] == 1, "dia"].iloc[0]) if evento else int(g["dia"].max())
        info.append({"cult": c, "evento": evento, "tiempo": t})
    return sup, pd.DataFrame(info).set_index("cult")


def _s_en(S: pd.Series, t: int) -> float:
    """Predicted survival at day t (1 before the first day with rows)."""
    previo = S[S.index <= t]
    return float(previo.iloc[-1]) if len(previo) else 1.0


def indice_c(sup: dict, info: pd.DataFrame):
    """Discrete-time C-index (Antolini) over comparable pairs of cultures."""
    cult = list(info.index)
    evento = info["evento"].to_dict()
    tiempo = info["tiempo"].to_dict()
    conc = emp = comp = 0
    for i in cult:
        if not evento[i]:
            continue
        ti = tiempo[i]
        si = _s_en(sup[i], ti)
        for j in cult:
            if j == i or tiempo[j] <= ti:
                continue  # j has to remain at risk after ti
            comp += 1
            sj = _s_en(sup[j], ti)
            if si < sj:
                conc += 1
            elif si == sj:
                emp += 1
    if comp == 0:
        return np.nan, 0
    return (conc + 0.5 * emp) / comp, comp


def auc_dependiente_del_tiempo(pp: pd.DataFrame, p: np.ndarray, horizonte: int = 1) -> pd.DataFrame:
    """Time-dependent AUC, with day t as the prediction point.

    On each day t ONLY the cultures still at risk at the start of day t are taken
    (those that have already shifted left, and therefore a classical "cumulative"
    AUC cannot be computed: after the shift the culture stops contributing rows and
    its risk is no longer updated).

      horizonte = 1  cases: the shift occurs on day t (incident/dynamic AUC; it is
                     the same figure as the "AUC within each day" of script 15,
                     recomputed here to publish it with the other time-to-event
                     metrics).
      horizonte = 2  cases: the shift occurs on day t or t+1 (anticipation of 1-2
                     days, which is what Dr. Kontoravdi asked for).
                     Controls: still at risk after t+1.

    The marker is the risk of day t (h_t), computed only with data up to t: there is
    no truncation and no use of future information.
    """
    d = pp.assign(h=p)
    por_cult = {c: g.set_index("dia") for c, g in d.groupby("cult")}
    tiempos, eventos = {}, {}
    for c, g in por_cult.items():
        eventos[c] = bool(g["y"].sum() > 0)
        tiempos[c] = int(g.index[g["y"] == 1][0]) if eventos[c] else int(g.index.max())
    filas = []
    for t in range(2, max(tiempos.values()) + 1):
        en_riesgo = [c for c in por_cult if tiempos[c] >= t and t in por_cult[c].index]
        casos = [c for c in en_riesgo if eventos[c] and tiempos[c] <= t + horizonte - 1]
        controles = [c for c in en_riesgo if tiempos[c] > t + horizonte - 1]
        if len(casos) < MIN_POR_GRUPO or len(controles) < MIN_POR_GRUPO:
            continue
        orden = casos + controles
        y = np.r_[np.ones(len(casos)), np.zeros(len(controles))]
        marcador = np.array([float(por_cult[c].loc[t, "h"]) for c in orden])
        filas.append({"dia": t, "horizonte_dias": horizonte, "en_riesgo": len(en_riesgo),
                      "casos": len(casos), "controles": len(controles),
                      "auc": roc_auc_score(y, marcador)})
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ B
def wilson(exitos: int, n: int, z: float = 1.96):
    """Wilson interval for a proportion (does not degenerate with 0 events)."""
    if n == 0:
        return (np.nan, np.nan)
    p = exitos / n
    den = 1 + z ** 2 / n
    centro = (p + z ** 2 / (2 * n)) / den
    medio = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (max(0.0, centro - medio), min(1.0, centro + medio))


def calibracion(y: np.ndarray, p: np.ndarray, grupos: int = DECILES) -> pd.DataFrame:
    """Mean predicted risk against observed frequency, by risk groups."""
    s = pd.Series(p)
    try:
        corte = pd.qcut(s.rank(method="first"), grupos, labels=False)
    except ValueError:  # too many ties or too few rows
        corte = pd.Series(np.zeros(len(s), dtype=int))
    filas = []
    for k, idx in pd.Series(corte).groupby(corte):
        i = idx.index.to_numpy()
        n, ev = len(i), int(y[i].sum())
        lo, hi = wilson(ev, n)
        filas.append({"grupo": int(k) + 1, "n": n, "eventos": ev,
                      "riesgo_predicho": float(np.mean(p[i])),
                      "observado": ev / n, "ic_bajo": lo, "ic_alto": hi})
    return pd.DataFrame(filas)


def pendiente_calibracion(y: np.ndarray, p: np.ndarray, iteraciones: int = 50):
    """Calibration slope and intercept (regression on the logit of the risk).

    It is fitted by Newton-Raphson right here, in ten lines, and NOT with
    LogisticRegression: the scikit-learn regression comes regularized by default
    (and the way to switch the penalty off changed between versions), which would
    shrink precisely the coefficient being measured. Slope 1 and intercept 0 =
    perfect calibration.
    """
    q = np.clip(p, 1e-6, 1 - 1e-6)
    X = np.column_stack([np.ones(len(q)), np.log(q / (1 - q))])
    b = np.zeros(2)
    for _ in range(iteraciones):
        eta = X @ b
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + 1e-10 * np.eye(2)
        paso = np.linalg.solve(H, X.T @ (y - mu))
        b = b + paso
        if np.max(np.abs(paso)) < 1e-8:
            break
    return float(b[1]), float(b[0])


# ------------------------------------------------------------------ C
def curva_decision(y: np.ndarray, p: np.ndarray, umbrales=UMBRALES_NB) -> pd.DataFrame:
    """Net benefit of the model against always alarming and never alarming."""
    n = len(y)
    prev = y.mean()
    filas = []
    for pt in umbrales:
        alarma = p >= pt
        tp = int(np.sum(alarma & (y == 1)))
        fp = int(np.sum(alarma & (y == 0)))
        peso = pt / (1 - pt)
        filas.append({"umbral": float(pt), "alarmas": int(alarma.sum()),
                      "verdaderos_positivos": tp, "falsos_positivos": fp,
                      "nb_modelo": tp / n - (fp / n) * peso,
                      "nb_siempre": prev - (1 - prev) * peso,
                      "nb_nunca": 0.0})
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ D
def tabla_coeficientes(pp: pd.DataFrame, cols, dia) -> pd.DataFrame:
    """Final model with all cultures: coefficients and preprocessing.

    The pipeline is that of script 15 (median imputation + RobustScaler + logistic
    regression), refitted WITHOUT splits: it is the model that would be published.
    The CIs come from the bootstrap of cultures of the same script.
    """
    full = c15.modelo_robusto().fit(pp[cols], pp["y"])
    imp, esc, lr = full.named_steps["i"], full.named_steps["s"], full.named_steps["m"]
    tipo = {}
    for c in cols:
        if c in dia:
            tipo[c] = "indicador de dia (referencia: dia 2)"
        elif c in ("temperatura", "bajo_T_hoy", "baja_T_manana"):
            tipo[c] = "receta"
        else:
            tipo[c] = "medicion del dia"
    t = pd.DataFrame({"variable": cols,
                      "tipo": [tipo[c] for c in cols],
                      "coeficiente": lr.coef_[0],
                      "or_por_iqr": np.exp(lr.coef_[0]),
                      "centro_mediana": esc.center_,
                      "escala_iqr": esc.scale_,
                      "mediana_imputacion": imp.statistics_})
    ic = c15.razones_momios(pp, cols, cols)        # CI by bootstrap of cultures
    t = t.merge(ic.rename_axis("variable").reset_index()[["variable", "ic_bajo", "ic_alto"]],
                on="variable", how="left")
    t["ic_excluye_1"] = (t["ic_bajo"] > 1) | (t["ic_alto"] < 1)
    intercepto = pd.DataFrame([{"variable": "intercepto", "tipo": "intercepto",
                                "coeficiente": float(lr.intercept_[0]),
                                "or_por_iqr": np.nan, "centro_mediana": np.nan,
                                "escala_iqr": np.nan, "mediana_imputacion": np.nan,
                                "ic_bajo": np.nan, "ic_alto": np.nan, "ic_excluye_1": False}])
    return pd.concat([t, intercepto], ignore_index=True)


# ------------------------------------------------------------------ figure
def figura(cal: pd.DataFrame, nb: pd.DataFrame, nombre="fig6_calibracion_riesgo.png") -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.8))

    a = ax[0]
    a.plot([0, cal["riesgo_predicho"].max() * 1.1], [0, cal["riesgo_predicho"].max() * 1.1],
           color=fig19.GRIS, lw=1, ls="--", label="perfect calibration")
    a.errorbar(cal["riesgo_predicho"], cal["observado"],
               yerr=[cal["observado"] - cal["ic_bajo"], cal["ic_alto"] - cal["observado"]],
               fmt="o", color=fig19.AZUL, ecolor=fig19.AZUL, elinewidth=1,
               capsize=2, ms=4, label=f"risk deciles (days >= {DIA_MINIMO})")
    a.set_xlabel("predicted daily risk")
    a.set_ylabel("observed shift frequency")
    a.set_title("Calibration of the daily risk", loc="left")
    a.legend(frameon=False, fontsize=8)

    b = ax[1]
    b.plot(nb["umbral"], nb["nb_modelo"], color=fig19.AZUL, lw=1.6, label="risk model")
    b.plot(nb["umbral"], nb["nb_siempre"], color=fig19.NARANJA, lw=1.2, label="always alarm")
    b.plot(nb["umbral"], nb["nb_nunca"], color=fig19.GRIS, lw=1.2, ls="--", label="never alarm")
    b.set_ylim(min(-0.02, nb["nb_modelo"].min() - 0.01), max(nb["nb_modelo"].max(), 0.01) * 1.25)
    b.set_xlabel("alarm threshold")
    b.set_ylabel("net benefit")
    b.set_title("Decision curve", loc="left")
    b.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    salida = FIGURAS / nombre
    fig.savefig(salida)
    plt.close(fig)
    destino = FIGURAS.parents[1] / "docs" / "figuras"
    destino.mkdir(parents=True, exist_ok=True)
    shutil.copy(salida, destino / nombre)
    return destino / nombre


def main() -> None:
    raw = cargar("Raw Data")          # warns clearly if the dataset is missing
    archivo_et = TABLAS / "etiquetas_evento_tasa.csv"
    if not archivo_et.exists():
        raise FileNotFoundError(
            f"{archivo_et} is missing.\nRun first: python analysis/11_definicion_final.py"
        )
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(archivo_et, index_col="cult")

    pp = est.persona_periodo(raw_l, et, adelanto=1)
    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    m3 = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]
    print(f"{len(pp)} rows, {pp['cult'].nunique()} cultures, {int(pp['y'].sum())} events")

    p0 = c15.predicciones_fuera_de_fold(pp, dia)
    p3 = c15.predicciones_fuera_de_fold(pp, m3)
    y = pp["y"].to_numpy()
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()

    print("\n=== A. Discrimination ===")
    sup3, info = curvas_por_cultivo(pp, p3)
    sup0, _ = curvas_por_cultivo(pp, p0)
    c3, pares = indice_c(sup3, info)
    c0, _ = indice_c(sup0, info)
    auc_fila, auc_fila4 = roc_auc_score(y, p3), roc_auc_score(y[tarde], p3[tarde])
    auc0_fila4 = roc_auc_score(y[tarde], p0[tarde])
    print(f"per-row AUC: {auc_fila:.3f} (all) | {auc_fila4:.3f} (days >= {DIA_MINIMO}); "
          f"day only {auc0_fila4:.3f}")
    print(f"discrete-time C-index: M3 {c3:.3f} | day only {c0:.3f} ({pares} comparable pairs)")
    td = pd.concat([auc_dependiente_del_tiempo(pp, p3, h) for h in (1, 2)], ignore_index=True)
    print("time-dependent AUC (cultures at risk that day, marker = risk of the day):")
    print(td.round(3).to_string(index=False))

    print("\n=== B. Calibration (days >= 4) ===")
    cal = calibracion(y[tarde], p3[tarde])
    pend, inter = pendiente_calibracion(y[tarde], p3[tarde])
    print(cal.round(3).to_string(index=False))
    print(f"calibration slope {pend:.2f} (1 = perfect), intercept {inter:+.2f} (0 = perfect)")

    print("\n=== C. Decision curve (days >= 4) ===")
    nb = curva_decision(y[tarde], p3[tarde])
    util = nb[(nb["nb_modelo"] > nb["nb_siempre"]) & (nb["nb_modelo"] > 0)]
    print(nb[nb["umbral"].isin([0.1, 0.2, 0.3, 0.4, 0.5])].round(4).to_string(index=False))
    if len(util):
        print(f"the model yields more than the two trivial strategies between thresholds "
              f"{util['umbral'].min():.2f} and {util['umbral'].max():.2f}")
    else:
        print("the model does NOT beat the two trivial strategies at any threshold tested")

    # ---- long-format output with the three blocks
    filas = [
        {"bloque": "discriminacion", "detalle": "AUC por fila, todas las filas",
         "n": len(pp), "eventos": int(y.sum()), "valor": auc_fila},
        {"bloque": "discriminacion", "detalle": f"AUC por fila, dias >= {DIA_MINIMO}",
         "n": int(tarde.sum()), "eventos": int(y[tarde].sum()), "valor": auc_fila4},
        {"bloque": "discriminacion", "detalle": f"AUC por fila, solo el dia, dias >= {DIA_MINIMO}",
         "n": int(tarde.sum()), "eventos": int(y[tarde].sum()), "valor": auc0_fila4},
        {"bloque": "discriminacion", "detalle": "indice C en tiempo discreto, M3",
         "n": pares, "eventos": int(info["evento"].sum()), "valor": c3},
        {"bloque": "discriminacion", "detalle": "indice C en tiempo discreto, solo el dia",
         "n": pares, "eventos": int(info["evento"].sum()), "valor": c0},
    ]
    for _, r in td.iterrows():
        filas.append({"bloque": "auc_dependiente_del_tiempo",
                      "detalle": f"dia {int(r['dia'])}, horizonte {int(r['horizonte_dias'])} dia(s)",
                      "n": int(r["casos"] + r["controles"]),
                      "eventos": int(r["casos"]), "valor": r["auc"]})
    for _, r in cal.iterrows():
        filas.append({"bloque": "calibracion", "detalle": f"decil {int(r['grupo'])}",
                      "n": int(r["n"]), "eventos": int(r["eventos"]),
                      "riesgo_predicho": r["riesgo_predicho"], "observado": r["observado"],
                      "ic_bajo": r["ic_bajo"], "ic_alto": r["ic_alto"]})
    filas += [{"bloque": "calibracion", "detalle": "pendiente de calibracion",
               "n": int(tarde.sum()), "eventos": int(y[tarde].sum()), "valor": pend},
              {"bloque": "calibracion", "detalle": "intercepto de calibracion",
               "n": int(tarde.sum()), "eventos": int(y[tarde].sum()), "valor": inter}]
    for _, r in nb.iterrows():
        filas.append({"bloque": "curva_decision", "detalle": f"umbral {r['umbral']:.2f}",
                      "n": int(tarde.sum()), "eventos": int(y[tarde].sum()),
                      "alarmas": int(r["alarmas"]), "nb_modelo": r["nb_modelo"],
                      "nb_siempre": r["nb_siempre"], "nb_nunca": r["nb_nunca"]})
    met = pd.DataFrame(filas)
    met.round(5).to_csv(TABLAS / "25_metricas_evento.csv", index=False)

    print("\n=== D. Coefficients of the final model (all cultures) ===")
    coef = tabla_coeficientes(pp, m3, dia)
    coef.round(5).to_csv(TABLAS / "25_coeficientes_modelo.csv", index=False)
    print(coef[["variable", "tipo", "coeficiente", "or_por_iqr", "ic_bajo", "ic_alto"]]
          .round(3).to_string(index=False))
    print("\nTo reproduce a prediction by hand: z = intercept + sum coef*(x - centre)/scale, "
          "h = 1/(1+exp(-z)); missing values are replaced by mediana_imputacion.")

    ruta = figura(cal, nb)
    print(f"\nTables in {TABLAS}: 25_metricas_evento.csv and 25_coeficientes_modelo.csv")
    print(f"Figure in {FIGURAS / 'fig6_calibracion_riesgo.png'} | copy for the README in {ruta}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
