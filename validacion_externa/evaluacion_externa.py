"""Evaluacion externa segun PROTOCOLO_externa_v2.md (paso 4).

    python validacion_externa/evaluacion_externa.py --ramm        # analisis principal y secundario 1 en Ramm
    python validacion_externa/evaluacion_externa.py --az-diseno   # secundario 2: filas vs cultivo vs grupo en AZ

Fija de antemano, para no decidir despues de ver cifras:
- Primario: AUC(dia + vcd) - AUC(solo dia) sobre todos los cultivo-dias elegibles de Ramm
  (filas hasta el shift o hasta el ultimo dia si esta censurado), IC 95% por percentiles de
  10 000 remuestreos por EXPERIMENTO (semilla 0; se descartan los remuestreos con una sola
  clase y se cuenta cuantos). Exito: limite inferior > 0. Concluyente: >= 6 experimentos con
  evento y >= 10 eventos.
- Dia predicho (descriptivo): con los riesgos diarios h_d del modelo sobre TODOS los dias
  2..n del cultivo (sin mirar la etiqueta), la distribucion implicada del dia del shift es
  P(d) = h_d * prod_{k<d}(1 - h_k); el dia predicho es el argmax de P. Se compara con la
  etiqueta (exacto y +-1) y con la constante = mediana de los dias de shift de AZ.
- Detector congelado (src/lactateshift/detect.py, parametros del protocolo anterior) sobre la
  rejilla diaria de lactato: concordancia con la etiqueta (ambos sin shift cuenta como acierto).
- Brier de ambos modelos y desglose batch / fed-batch (descriptivos, sin criterio de exito).
- Secundario 2: mismo modelo (completo M3 del script 22, y los dos reducidos) con tres
  esquemas de validacion en AZ: filas al azar (5 repeticiones), agrupado por cultivo
  (script 15) y dejando fuera un grupo de volumen (>= 15 cultivos). Diferencia de AUC con
  IC por bootstrap de cultivos (1 000 remuestreos).

Desarrollado por Arturo Rodriguez.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from importlib import import_module
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ / "analysis"))
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(AQUI))
warnings.filterwarnings("ignore")

import etiqueta_externa as ee  # noqa: E402
import modelo_transferible as mt  # noqa: E402
from lactateshift import detect_shift  # noqa: E402

N_BOOT = 10_000
SEED = 0
HASH_DETECTOR = "19e46eaec3035c219dd934018b9bc60d5e60ca1bd2bd73e2d93145cbfd089e13"


def vcd_diaria(t, v, n):
    """VCD al final de cada dia: ultimo valor medido con t <= 24 d horas (sin mirar adelante)."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    ok = np.isfinite(t) & np.isfinite(v)
    t, v = t[ok], v[ok]
    o = np.argsort(t)
    t, v = t[o], v[o]
    out = []
    for d in range(1, n + 1):
        k = np.where(t <= 24.0 * d)[0]
        out.append(v[k[-1]] if len(k) else np.nan)
    return pd.Series(out, index=np.arange(1, n + 1))


def predecir(modelos, filas):
    return {n: modelos["modelos"][n].predict_proba(filas[modelos["columnas"][n]])[:, 1] for n in mt.MODELOS}


def boot_por_grupo(y, pa, pb, grupo, n=N_BOOT, seed=SEED):
    """Remuestrea grupos completos; devuelve el IC de AUC(b) - AUC(a) y cuantos remuestreos se descartaron."""
    rng = np.random.default_rng(seed)
    g = np.asarray(grupo)
    ids = pd.unique(g)
    idx = {k: np.where(g == k)[0] for k in ids}
    difs, descartados = [], 0
    for _ in range(n):
        f = np.concatenate([idx[k] for k in rng.choice(ids, len(ids), replace=True)])
        if y[f].min() == y[f].max():
            descartados += 1
            continue
        difs.append(roc_auc_score(y[f], pb[f]) - roc_auc_score(y[f], pa[f]))
    return np.percentile(difs, [2.5, 97.5]), descartados


def ramm() -> None:
    h = mt.hash_archivo(mt.RUTA_MODELO)
    esperado = mt.RUTA_HASH.read_text().split()[0]
    assert h == esperado, f"el modelo cambio: {h} != {esperado}"
    modelos = joblib.load(mt.RUTA_MODELO)
    hd = hashlib.sha256((RAIZ / "src" / "lactateshift" / "detect.py").read_bytes()).hexdigest()
    cultivos = ee.cargar_ramm()
    et = ee.etiquetas_ramm()
    et.to_csv(AQUI / "etiquetas_ramm.csv", index=False)

    filas_ev, filas_todo, detector = [], [], []
    for _, r in et[et["elegible"]].iterrows():
        c = cultivos[r["cult"]]
        n = int(r["dias_rejilla"])
        v = vcd_diaria(c["cel"]["t"], c["cel"]["vcd"], n)
        filas_ev += mt.filas_cultivo(r["cult"], v, bool(r["evento"]), r["dia"], n, r["experimento"])
        filas_todo += mt.filas_cultivo(r["cult"], v, False, np.nan, n, r["experimento"])
        L = ee.rejilla_diaria(c["med"]["t"], c["med"]["lactato"], n)
        res = detect_shift(np.arange(1, n + 1), L, smooth_window=3, n_consecutive=2,
                           drop_threshold=0.30, refine_peak=True)
        detector.append({"cult": r["cult"], "etiqueta": r["dia"] if r["evento"] else np.nan,
                         "detector": res.day if res.occurred else np.nan})
    pp = pd.DataFrame(filas_ev)
    pr = predecir(modelos, pp)
    pp["p_solo_dia"], pp["p_dia_vcd"] = pr["solo_dia"], pr["dia_vcd"]
    pp.to_csv(AQUI / "predicciones_ramm.csv", index=False)
    y = pp["y"].to_numpy()
    ev_exp = pp.loc[pp["y"] == 1, "grupo"].nunique()
    n_ev = int(y.sum())

    auc_a, auc_b = roc_auc_score(y, pp["p_solo_dia"]), roc_auc_score(y, pp["p_dia_vcd"])
    ic, desc = boot_por_grupo(y, pp["p_solo_dia"].to_numpy(), pp["p_dia_vcd"].to_numpy(), pp["grupo"])
    concluyente = ev_exp >= 6 and n_ev >= 10
    veredicto = ("no concluyente" if not concluyente else "exito" if ic[0] > 0 else "fracaso")

    # desglose por regimen
    reg = et.set_index("cult")["regimen"]
    pp["regimen"] = pp["cult"].map(reg)
    por_reg = {}
    for k, g in pp.groupby("regimen"):
        yy = g["y"].to_numpy()
        if yy.min() == yy.max():
            por_reg[k] = {"cultivos": int(g["cult"].nunique()), "eventos": int(yy.sum()), "auc": None}
            continue
        ic_r, _ = boot_por_grupo(yy, g["p_solo_dia"].to_numpy(), g["p_dia_vcd"].to_numpy(), g["grupo"])
        por_reg[k] = {"cultivos": int(g["cult"].nunique()), "eventos": int(yy.sum()),
                      "auc_solo_dia": roc_auc_score(yy, g["p_solo_dia"]), "auc_dia_vcd": roc_auc_score(yy, g["p_dia_vcd"]),
                      "mejora": roc_auc_score(yy, g["p_dia_vcd"]) - roc_auc_score(yy, g["p_solo_dia"]),
                      "mejora_ic95": [float(ic_r[0]), float(ic_r[1])]}

    # dia predicho (distribucion implicada del dia del shift)
    full = pd.DataFrame(filas_todo)
    pf = predecir(modelos, full)
    full["h_a"], full["h_b"] = pf["solo_dia"], pf["dia_vcd"]
    azet = pd.read_csv(import_module("_comun").TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    constante = float(azet.loc[azet["evento"] & ~azet["excluir"], "dia"].median())
    dp = []
    for cult, g in full.groupby("cult"):
        row = et.set_index("cult").loc[cult]
        if not row["evento"]:
            continue
        fila = {"cult": cult, "real": row["dia"], "constante": constante}
        for nom in ("h_a", "h_b"):
            h_ = g[nom].to_numpy()
            P = h_ * np.concatenate([[1], np.cumprod(1 - h_)[:-1]])
            fila["pred_" + nom] = float(g["dia"].to_numpy()[np.argmax(P)])
        dp.append(fila)
    dp = pd.DataFrame(dp)
    dp.to_csv(AQUI / "dia_predicho_ramm.csv", index=False)
    resumen_dia = {k: {"exacto": int((dp[k] == dp["real"]).sum()), "mas_menos_1": int(((dp[k] - dp["real"]).abs() <= 1).sum()),
                       "n": int(len(dp))} for k in ("pred_h_a", "pred_h_b", "constante")} if len(dp) else {}

    # detector congelado
    det = pd.DataFrame(detector)
    det.to_csv(AQUI / "detector_ramm.csv", index=False)
    ambos_no = det["etiqueta"].isna() & det["detector"].isna()
    ambos = det["etiqueta"].notna() & det["detector"].notna()
    d_ok = (det.loc[ambos, "etiqueta"] - det.loc[ambos, "detector"]).abs()
    det_res = {"cultivos": int(len(det)), "ambos_sin_shift": int(ambos_no.sum()), "ambos_con_shift": int(ambos.sum()),
               "exacto": int((d_ok == 0).sum()), "mas_menos_1": int((d_ok <= 1).sum()),
               "solo_etiqueta": int((det["etiqueta"].notna() & det["detector"].isna()).sum()),
               "solo_detector": int((det["etiqueta"].isna() & det["detector"].notna()).sum()),
               "hash_detector_coincide": hd == HASH_DETECTOR}

    resumen = {"hash_modelo": h, "elegibles": int(et["elegible"].sum()),
               "excluidos": et.loc[~et["elegible"], ["cult", "motivo_exclusion"]].values.tolist(),
               "filas": int(len(pp)), "cultivos": int(pp["cult"].nunique()), "experimentos": int(pp["grupo"].nunique()),
               "eventos": n_ev, "experimentos_con_evento": int(ev_exp),
               "auc_solo_dia": auc_a, "auc_dia_vcd": auc_b, "mejora": auc_b - auc_a,
               "mejora_ic95": [float(ic[0]), float(ic[1])], "remuestreos_descartados": desc,
               "brier_solo_dia": float(brier_score_loss(y, pp["p_solo_dia"])),
               "brier_dia_vcd": float(brier_score_loss(y, pp["p_dia_vcd"])),
               "veredicto_primario": veredicto, "por_regimen": por_reg,
               "dia_predicho": resumen_dia, "constante_az": constante, "detector_congelado": det_res}
    (AQUI / "resultado_ramm.json").write_text(json.dumps(resumen, indent=1, default=float), encoding="utf-8")
    print(json.dumps(resumen, indent=1, default=float))


def az_diseno() -> None:
    from _comun import TABLAS, cargar

    c15 = import_module("15_correcciones_auditoria")
    est = import_module("12_estado_celular")
    c22 = import_module("22_preguntas_kontoravdi")
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp_full = est.persona_periodo(raw_l, et, adelanto=1)
    pp_red = mt.filas_az()
    modelos = {"completo (M3)": (pp_full, c22.M3), "dia + VCD relativa": (pp_red, mt.MODELOS["dia_vcd"]),
               "solo dia": (pp_full, c22.DIA)}
    filas = []
    for nombre, (pp, cols) in modelos.items():
        y = pp["y"].to_numpy()
        # filas al azar, 5 repeticiones promediadas
        p_fil = np.zeros(len(pp))
        for rep in range(5):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + rep).split(pp, pp["y"]):
                m = c15.modelo_robusto().fit(pp.iloc[tr][cols], pp.iloc[tr]["y"])
                p_fil[te] += m.predict_proba(pp.iloc[te][cols])[:, 1]
        p_fil /= 5
        p_cul = c15.predicciones_fuera_de_fold(pp, cols)
        # grupo de volumen fuera
        p_vol = np.full(len(pp), np.nan)
        n_g = pp.groupby("grupo")["cult"].nunique()
        for g_, n in n_g.items():
            if n < 15:
                continue
            te = (pp["grupo"] == g_).to_numpy()
            p_vol[te] = c15.modelo_robusto().fit(pp.loc[~te, cols], pp.loc[~te, "y"]).predict_proba(pp.loc[te, cols])[:, 1]
        ok = ~np.isnan(p_vol)
        ic_fc, _ = boot_por_grupo(y, p_cul, p_fil, pp["cult"], n=1000)
        ic_vc, _ = boot_por_grupo(y[ok], p_cul[ok], p_vol[ok], pp["cult"].to_numpy()[ok], n=1000)
        filas.append({"modelo": nombre, "auc_filas": roc_auc_score(y, p_fil), "auc_cultivo": roc_auc_score(y, p_cul),
                      "filas_menos_cultivo": roc_auc_score(y, p_fil) - roc_auc_score(y, p_cul),
                      "ic_bajo": ic_fc[0], "ic_alto": ic_fc[1],
                      "auc_cultivo_mismas_filas_que_grupo": roc_auc_score(y[ok], p_cul[ok]),
                      "auc_grupo_fuera": roc_auc_score(y[ok], p_vol[ok]),
                      "grupo_menos_cultivo": roc_auc_score(y[ok], p_vol[ok]) - roc_auc_score(y[ok], p_cul[ok]),
                      "ic_bajo_g": ic_vc[0], "ic_alto_g": ic_vc[1]})
    out = pd.DataFrame(filas).round(3)
    out.to_csv(AQUI / "disenio_validacion_az.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ramm", action="store_true")
    ap.add_argument("--az-diseno", action="store_true")
    a = ap.parse_args()
    if a.ramm:
        ramm()
    if a.az_diseno:
        az_diseno()
