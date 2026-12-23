"""
33 - Las dos entradas FIELES del benchmark, y el peso correcto de la metrica.

POR QUE ESTE SCRIPT

El script 31 metio siete hipotesis publicadas al benchmark, pero cada una como
una forma reducida: "su senal dentro de mi regresion logistica". Con los
articulos completos en la mano, dos de esas entradas se pueden implementar como
LO QUE SUS AUTORES HICIERON, y resulta que una de las dos estaba mal descrita.

1. BEN YAHIA et al. (2016), doi:10.1002/bit.26214. El script 31 ajustaba dos
   rectas al LACTATO CONTRA EL TIEMPO. Eso NO es su metodo. Su regresion
   segmentada va de las TASAS ESPECIFICAS CONTRA LA TASA ESPECIFICA DE
   CRECIMIENTO mu, con los quiebres en el espacio de mu (ellos reportan
   BP1 = 0.54 +/- 0.06 /dia y BP2 = 0.08 +/- 0.06 /dia), su ecuacion (9):

       r_k(mu) = a_1 mu + b_1 + sum_s a_{s+1} (mu - BP_s) u_s,
       u_s = 1 si mu <= BP_s, 0 si mu > BP_s

   con la restriccion |BP1 - BP2| > 0.2 /dia y una prueba F al 95% para
   decidir si un quiebre mas mejora el ajuste. Aqui se reimplementa asi: la
   tasa especifica de lactato q contra mu, quiebres estimados por rejilla con
   minimos cuadrados, numero de quiebres por prueba F, y el riesgo diario es la
   probabilidad de que el q PREDICHO sea negativo. Los quiebres se estiman SOLO
   con los pliegues de entrenamiento.

   OJO con mu: la VCD de este conjunto esta normalizada min-max sobre todo el
   conjunto, asi que mu' = (dVCD_n/dt)/VCD_n NO es la tasa especifica real (el
   corrimiento del minimo no se cancela). Es un proxy monotono dentro de cada
   cultivo. Por eso los quiebres publicados de 0.54 y 0.08 /dia no se pueden
   transferir y se reestiman aqui, que es lo que su propio procedimiento manda.

2. LI et al. (2026), doi:10.1002/bit.70417. El script 31 usaba "dia + pH +
   cambio diario de pH" en una logistica. Su algoritmo real es una REGLA, su
   ecuacion (14): el interruptor es el primer instante en que la derivada del
   pH suavizado supera un umbral,

       t_switch = min { t : d f(pH)/dt >= 0.05 }

   porque el consumo de lactato sube el pH. Aqui se reimplementa como regla:
   primer dia en que la diferencia diaria del pH suavizado supera un umbral
   ajustado SOLO con los pliegues de entrenamiento. Ellos leen pH en linea cada
   30 s y lo suavizan con Savitzky-Golay quitando los picos de alimentacion;
   aqui hay un pH al dia, asi que la derivada es una diferencia diaria y su
   umbral de 0.05 no se puede transferir porque el pH esta normalizado.

3. EL PESO DE LA METRICA. Heagerty y Zheng (2005), doi:10.1111/j.0006-341X.
   2005.030814.x, definen el AUC incidente/dinamico como

       AUC(t) = P(M_j > M_k | T_j = t, T_k > t)

   que es exactamente el AUC dentro del dia de este trabajo: casos los que
   tienen el evento ESE dia, controles los que siguen en riesgo. Pero ademas
   demuestran cual es el peso que hace que el promedio temporal sea el indice
   de concordancia:

       w(t) = 2 f(t) S(t),   C_tau = integral AUC(t) w_tau(t) dt

   El manuscrito promediaba con peso = eventos del dia, que es proporcional a
   f(t) y le falta el factor S(t). Aqui se calculan los dos y se comparan, para
   reportar el correcto.

SALIDA
   outputs/tablas/33_benchmark_fiel.csv
   outputs/tablas/33_peso_metrica.csv
   outputs/tablas/33_quiebres_ben_yahia.csv

Ejecutar:  python analysis/33_benchmark_fiel.py

Desarrollado por Arturo Rodriguez.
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
SEP_MINIMA = 0.2       # |BP1 - BP2| > 0.2, la restriccion de Ben Yahia
ALFA_F = 0.05          # prueba F al 95%, como ellos


# --------------------------------------------------------------- Ben Yahia
def ajusta_segmentada(mu, r, bps):
    """Ecuacion (9) de Ben Yahia: rectas unidas en los quiebres dados.

    Devuelve (beta, sse, X). u_s = 1 si mu <= BP_s, que es su convencion.
    """
    cols = [np.ones_like(mu), mu]
    for bp in bps:
        cols.append((mu - bp) * (mu <= bp))
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, r, rcond=None)
    sse = float(np.sum((r - X @ beta) ** 2))
    return beta, sse, X


def elige_quiebres(mu, r):
    """Numero y valor de los quiebres: rejilla + prueba F, hasta dos."""
    qs = np.quantile(mu, np.linspace(0.1, 0.9, 25))
    n = len(mu)
    beta0, sse0, X0 = ajusta_segmentada(mu, r, [])
    mejor = {"bps": [], "beta": beta0, "sse": sse0, "p": X0.shape[1]}

    # un quiebre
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

    # dos quiebres, con su separacion minima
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
    """F de anidamiento al 95%, como en su seccion de estimacion."""
    dfn = completo["p"] - reducido["p"]
    dfd = n - completo["p"]
    if dfn <= 0 or dfd <= 0 or completo["sse"] <= 0:
        return False
    f = ((reducido["sse"] - completo["sse"]) / dfn) / (completo["sse"] / dfd)
    return bool(1 - f_dist.cdf(f, dfn, dfd) < ALFA_F)


def predice_segmentada(modelo, mu):
    _, _, X = ajusta_segmentada(mu, np.zeros_like(mu), modelo["bps"])
    return X @ modelo["beta"]


# ------------------------------------------------------------------- datos
def arma_mu_y_q(raw_l, pp):
    """mu' y q por cultivo y dia, alineados con el formato persona-periodo."""
    mu, q = {}, {}
    for cult, g in raw_l.sort_values("day").groupby("cult"):
        d = g["day"].to_numpy(float)
        X = g["VCD"].to_numpy(float)
        L = g["[Lactate]"].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            dX = np.gradient(X, d)
            m = dX / X                       # proxy de mu, ver el encabezado
            dL = np.gradient(L, d)
            qq = dL / X                      # tasa especifica de lactato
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
    """Riesgo = -q predicho por la segmentada ajustada SOLO en entrenamiento."""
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
        acum[te[ok]] += -pred[ok]      # q predicho mas negativo = mas riesgo
        veces[te[ok]] += 1
    with np.errstate(invalid="ignore"):
        p = acum / veces
    p[veces == 0] = np.nanmedian(p)
    return p, pd.DataFrame(quiebres)


def fuera_de_fold_li(pp):
    """Regla de Li: primer dia con diferencia diaria de pH suavizado >= umbral.

    El umbral se elige en entrenamiento maximizando el AUC dentro del dia, que
    es lo que ellos hacen ("the threshold is an estimation based on the
    training runs").
    """
    pp = pp.sort_values(["cult", "dia"]).copy()
    pp["dph_s"] = (pp.groupby("cult")["ph"]
                     .transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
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


# ----------------------------------------------- el peso de Heagerty y Zheng
def auc_dentro_del_dia_pesado(pp, p, peso):
    """Promedio del AUC(t) con peso = eventos del dia o w(t) = 2 f(t) S(t)."""
    d = pp.assign(p=p)
    total = pp["cult"].nunique()
    # f(t) y S(t) empiricas sobre el conjunto en riesgo de cada dia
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
        # f(t) = eventos del dia / cultivos; S(t) = en riesgo / cultivos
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

    # versiones ajustadas con TODOS los datos, para medir el sesgo de
    # estratificacion igual que en el script 31
    m_all = np.isfinite(pp["mu"]) & np.isfinite(pp["q"])
    modelo_all = elige_quiebres(pp.loc[m_all, "mu"].to_numpy(), pp.loc[m_all, "q"].to_numpy())
    mu_all = np.nan_to_num(pp["mu"].to_numpy())
    p_by_all = np.where(np.isfinite(pp["mu"]), -predice_segmentada(modelo_all, mu_all), np.nan)
    p_by_all = np.nan_to_num(p_by_all, nan=float(np.nanmedian(p_by_all)))

    ppo = pp.sort_values(["cult", "dia"]).copy()
    ppo["dph_s"] = (ppo.groupby("cult")["ph"]
                      .transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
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

    print(f"{len(pp)} filas, {pp['cult'].nunique()} cultivos, {int(y.sum())} eventos")
    print(f"umbral de la regla de Li, mediana de los pliegues: {umbral_li:.5f}\n")
    print("=== Entradas fieles bajo el mismo protocolo (dias >= 4) ===")
    print(res.round(4).to_string(index=False))
    print("\n=== Quiebres de Ben Yahia estimados en los pliegues de entrenamiento ===")
    print(quiebres.describe().round(4).to_string())
    print("\n=== El peso del promedio del AUC dentro del dia ===")
    print(pesos.round(4).to_string(index=False))

    res.round(5).to_csv(TABLAS / "33_benchmark_fiel.csv", index=False)
    pesos.round(5).to_csv(TABLAS / "33_peso_metrica.csv", index=False)
    quiebres.round(5).to_csv(TABLAS / "33_quiebres_ben_yahia.csv", index=False)
    print(f"\nEscrito en {TABLAS}/33_*.csv")


if __name__ == "__main__":
    main()
