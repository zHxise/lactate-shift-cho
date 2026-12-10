"""Referencias en AZ segun PROTOCOLO_referencias_az.md. Una sola corrida.

    python validacion_externa/referencias_az.py

Desarrollado por Arturo Rodriguez.
"""

from __future__ import annotations

import json
import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ / "analysis"))
warnings.filterwarnings("ignore")
SEED = 0
UMBRALES = (0.3, 0.5)


def con_lactato(pp, raw_l):
    """lac_rel y dlac_rel por cultivo y dia, solo con datos hasta el dia t."""
    filas = []
    for cult, g in raw_l.sort_values("day").groupby("cult"):
        g = g.set_index("day")
        dias = np.arange(1, int(g.index.max()) + 1)
        L = g["[Lactate]"].reindex(dias).ffill()
        mx = L.cummax().replace(0, np.nan)
        filas.append(pd.DataFrame({"cult": cult, "dia": dias, "lac_rel": (L / mx).to_numpy(),
                                   "dlac_rel": (L.diff() / mx).to_numpy()}))
    return pp.merge(pd.concat(filas), on=["cult", "dia"], how="left")


def hgb():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=0)


def oof(pp, cols, fabrica, n_rep=5):
    """Igual que c15.predicciones_fuera_de_fold pero con la fabrica de modelo que se pida."""
    acum = np.zeros(len(pp))
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(pp, pp["y"], pp["cult"]):
            acum[te] += fabrica().fit(pp.iloc[tr][cols], pp.iloc[tr]["y"]).predict_proba(pp.iloc[te][cols])[:, 1]
    return acum / n_rep


def grupo_fuera(pp, cols, fabrica):
    p = np.full(len(pp), np.nan)
    for g, n in pp.groupby("grupo")["cult"].nunique().items():
        if n < 15:
            continue
        te = (pp["grupo"] == g).to_numpy()
        p[te] = fabrica().fit(pp.loc[~te, cols], pp.loc[~te, "y"]).predict_proba(pp.loc[te, cols])[:, 1]
    return p


def calibracion(y, p):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=2000).fit(z, y)
    return float(m.coef_[0][0]), float(m.intercept_[0])


def alarmas(pp, p, umbral):
    ev = {"exacto": 0, "1_dia_antes": 0, "2_o_mas_antes": 0, "sin_alarma": 0}
    falsas, n_cens = 0, 0
    for _, g in pp.assign(p=p).groupby("cult"):
        disp = g.loc[g["p"] >= umbral, "dia"]
        if g["y"].sum() == 0:
            n_cens += 1
            falsas += int(not disp.empty)
            continue
        real = int(g.loc[g["y"] == 1, "dia"].iloc[0])
        if disp.empty:
            ev["sin_alarma"] += 1
        else:
            d = real - int(disp.min())
            ev["exacto" if d <= 0 else "1_dia_antes" if d == 1 else "2_o_mas_antes"] += 1
    return {**ev, "censurados_con_alarma": falsas, "censurados": n_cens}


def main() -> None:
    from _comun import TABLAS, cargar

    c15 = import_module("15_correcciones_auditoria")
    est = import_module("12_estado_celular")
    c22 = import_module("22_preguntas_kontoravdi")
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = con_lactato(est.persona_periodo(raw_l, et, adelanto=1), raw_l).reset_index(drop=True)
    LAC = ["lac_rel", "dlac_rel"]
    y = pp["y"].to_numpy()
    print(f"{len(pp)} filas, {pp['cult'].nunique()} cultivos, {int(y.sum())} eventos; "
          f"lactato faltante: {int(pp[LAC].isna().sum().sum())}")

    modelos = {"R0 solo dia": (c22.DIA, c15.modelo_robusto), "R1 M3": (c22.M3, c15.modelo_robusto),
               "R3 operador (dia+lactato)": (c22.DIA + LAC, c15.modelo_robusto),
               "R4 M3 + lactato": (c22.M3 + LAC, c15.modelo_robusto),
               "R5 caja negra (M3 + dia)": (c22.M3 + ["dia"], hgb)}
    P, PG = {}, {}
    for nom, (cols, fab) in modelos.items():
        P[nom] = oof(pp, cols, fab)
        PG[nom] = grupo_fuera(pp, cols, fab)
        print("listo", nom)
    P["R2 operador (regla sin parametros)"] = (-pp["dlac_rel"]).fillna((-pp["dlac_rel"]).median()).to_numpy()
    PG["R2 operador (regla sin parametros)"] = P["R2 operador (regla sin parametros)"].copy()
    ok = ~np.isnan(PG["R1 M3"])
    PG["R2 operador (regla sin parametros)"] = np.where(ok, PG["R2 operador (regla sin parametros)"], np.nan)

    ref = "R1 M3"
    filas, cal, alarm = [], [], []
    for nom, p in P.items():
        ic, _ = c15.bootstrap_auc(pp, P["R0 solo dia"], p)
        fila = {"modelo": nom, "auc": roc_auc_score(y, p), "auc_ic_bajo": ic[0], "auc_ic_alto": ic[1],
                "auc_grupo_volumen_fuera": roc_auc_score(y[ok], PG[nom][ok])}
        if not nom.startswith("R2"):
            fila["brier"] = brier_score_loss(y, p)
            fila["calib_pendiente"], fila["calib_intercepto"] = calibracion(y, p)
            dec = pd.DataFrame({"p": p, "y": y})
            dec["decil"] = pd.qcut(dec["p"], 10, labels=False, duplicates="drop")
            for d, g in dec.groupby("decil"):
                cal.append({"modelo": nom, "decil": int(d), "n": len(g), "p_media": g["p"].mean(), "tasa_eventos": g["y"].mean()})
            for u in UMBRALES:
                alarm.append({"modelo": nom, "umbral": u, **alarmas(pp, p, u)})
        filas.append(fila)
    tabla = pd.DataFrame(filas)

    contrastes = []
    for a, b in [("R3 operador (dia+lactato)", ref), ("R5 caja negra (M3 + dia)", ref), (ref, "R0 solo dia"),
                 ("R4 M3 + lactato", ref), ("R2 operador (regla sin parametros)", ref)]:
        _, ic_d = c15.bootstrap_auc(pp, P[b], P[a])
        contrastes.append({"contraste": f"{a} − {b}", "dif_auc": roc_auc_score(y, P[a]) - roc_auc_score(y, P[b]),
                           "ic_bajo": ic_d[0], "ic_alto": ic_d[1]})
    contr = pd.DataFrame(contrastes)

    tabla.round(3).to_csv(AQUI / "referencias_az.csv", index=False)
    contr.round(3).to_csv(AQUI / "referencias_az_contrastes.csv", index=False)
    pd.DataFrame(cal).round(3).to_csv(AQUI / "referencias_az_calibracion.csv", index=False)
    pd.DataFrame(alarm).to_csv(AQUI / "referencias_az_alarmas.csv", index=False)
    pd.concat([pp[["cult", "dia", "y", "grupo"]], pd.DataFrame(P)], axis=1).round(5).to_csv(
        AQUI / "predicciones_referencias_az.csv", index=False)
    print(tabla.round(3).to_string(index=False))
    print(contr.round(3).to_string(index=False))
    print(pd.DataFrame(alarm).to_string(index=False))


if __name__ == "__main__":
    main()
