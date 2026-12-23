"""
40 - Que ventana usan de verdad las Tablas 6 y 7, y cuanto importa.

POR QUE ESTE SCRIPT

La revision objeto que la ventana de la cinetica mira el futuro, porque
terminaria cuando la VCD cae por debajo del 85% del maximo de la serie
COMPLETA. El script 36 dio eso por cierto y lo comparo contra una version
prospectiva. Pero m1.series (script 17) corta con s["X"].cummax(), que es el
maximo visto HASTA ese dia. Aqui se comprueba en los datos:

A. En que dia termina la ventana de cada cultivo segun m1.series, segun el
   maximo hasta hoy y segun el maximo de la serie completa.
B. Las Tablas 6 y 7 con las dos ventanas, reajustando todo dentro de los mismos
   pliegues. Las medias se dan sobre todos los cultivos de cada ventana y
   sobre los que tienen valor en las dos, porque cambiar la ventana cambia
   que cultivos tienen origenes de pronostico.

C. La Tabla 6 con los origenes que un operador si tendria. Aunque el corte se
   declara con el pasado, la Tabla 6 solo puntua un origen t si t+2 cae dentro
   de la ventana, y eso se sabe despues. Aqui se puntuan todos los dias t >= 4
   en que la ventana sigue abierta, aunque se cierre en t+1. Los modelos se
   ajustan igual que antes; solo cambian los dias que se evaluan.

Analisis POST HOC de verificacion: no cambia el modelo ni la etiqueta.

SALIDA
   outputs/tablas/40_fin_de_ventana.csv
   outputs/tablas/40_tablas_por_ventana.csv
   outputs/tablas/40_origenes_en_linea.csv

Requiere: el dataset en data/raw/ y los scripts 02, 03, 09, 10 y 11 corridos.
Ejecutar:  python analysis/40_ventana_cinetica.py   (unos 2 min)

Desarrollado por Arturo Rodriguez.
"""

import warnings
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from _comun import TABLAS, cargar

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
m1 = import_module("17_modelo1_crecimiento")
m2 = import_module("18_modelo2_dos_estados")
s24 = import_module("24_referencias_pronostico")

CORTE = m1.CORTE_VCD


def fin_hasta_hoy(x):
    """Primer dia por debajo del 85% del maximo visto hasta ese dia."""
    b = x.index[x < CORTE * x.cummax()]
    return int(b.min()) if len(b) else int(x.index.max())


def fin_serie_completa(x):
    """Primer dia despues del pico por debajo del 85% del maximo de TODA la serie."""
    b = x.index[(x < CORTE * x.max()) & (x.index > x.idxmax())]
    return int(b.min()) if len(b) else int(x.index.max())


def pronostico(S_tr, S_ev, pp, pp_ciego, et, m3, dia):
    """Pronostico a 2 dias de m2.correr, con series de ajuste y de evaluacion separadas.

    Con S_ev = S_tr tiene que dar la Tabla 6 publicada; main lo comprueba.
    """
    cult, filas, d = np.array(sorted(S_tr)), [], m2.D
    for tr_i, te_i in GroupKFold(n_splits=5).split(cult, groups=cult):
        tr, te = cult[tr_i], cult[te_i]
        todo = pd.concat([S_tr[c] for c in tr])
        mu = (todo["ph_prev"].mean(), todo["pco2_prev"].mean())
        sd = (todo["ph_prev"].std(), todo["pco2_prev"].std())
        p = m2.ajustar2(S_tr, tr, et, mu, sd, True)
        lam = m2.lambda_pooling2(S_tr, tr, et, p, mu, sd, True)
        p1 = m1.ajustar(S_tr, tr, d, mu, sd)[0]
        lam1 = m1.lambda_pooling(S_tr, tr, p1, d, mu, sd)
        inc2 = pd.concat([S_tr[c]["L"].diff(2).shift(-2) for c in tr], axis=1).mean(axis=1)
        pp_tr = pp[pp["cult"].isin(tr)]
        riesgo = {"M2": m2.riesgo_predicho(pp_ciego, pp_tr, m3, te, congelar=True),
                  "M2_solo_dia": m2.riesgo_predicho(pp_ciego, pp_tr, dia, te, congelar=True)}
        for c in te:
            s = S_ev[c]
            obs, X = s["L"].to_numpy(), s["X"].to_numpy()
            a1 = m1.alfa_condicionada(s, p1, d, mu, sd, lam1)
            FF = {}
            for k, (Fp, Fz) in riesgo.items():
                F, Z = (f[c].reindex(s.index).fillna(0).to_numpy() for f in (Fp, Fz))
                FF[k] = (F, Z, m2.alfa_cond2(s, F, p, mu, sd, lam, True))
            for i in range(1, len(obs) - 2):
                if s.index[i] < 4:
                    continue
                pend, Xe = X[i] - X[i - 1], X.copy()
                Xe[i + 1], Xe[i + 2] = max(X[i] + pend, 0), max(X[i] + 2 * pend, 0)
                se = s.copy(); se["X"] = Xe
                f = {"cult": c, "dia": int(s.index[i]), "persistencia": obs[i], "pendiente local": obs[i] + 2 * (obs[i] - obs[i - 1]),
                     "incremento medio": obs[i] + inc2.reindex([s.index[i]]).to_numpy()[0],
                     "M1": m1.simular(se.iloc[i:i + 3], p1, a1, d, mu, sd)[2]}
                for k, (F, Z, a) in FF.items():
                    Fi = F.copy(); Fi[i + 1] = Z[i + 1]
                    f[k] = m2.simular2(se, Fi, p, a, mu, sd, True, i0=i, n=2)[i + 2]
                    if k == "M2":
                        f["M2 VCD observada"] = m2.simular2(s, Fi, p, a, mu, sd, True, i0=i, n=2)[i + 2]
                filas.append({k: (v if k in ("cult", "dia") else (v - obs[i + 2]) ** 2) for k, v in f.items()})
    e = pd.DataFrame(filas)
    return np.sqrt(e.groupby("cult")[[c for c in e if c not in ("cult", "dia")]].mean()), len(e)


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    completas = m1.series(raw_l, et, None)
    publicada = m1.series(raw_l, et, CORTE)

    # ---------------------------------------------------------------- A
    medido = {c: set(g.dropna(subset=["VCD", "[Lactate]"])["day"].astype(int)) for c, g in raw_l.groupby("cult")}
    fin = pd.DataFrame([{"cult": c, "fin_publicada": int(publicada[c].index.max()),
                         "fin_maximo_hasta_hoy": fin_hasta_hoy(s["X"]),
                         "fin_maximo_de_la_serie": fin_serie_completa(s["X"]),
                         "dia_final_medido": int(publicada[c].index.max()) in medido[c]}
                        for c, s in completas.items()]).set_index("cult")
    fin.to_csv(TABLAS / "40_fin_de_ventana.csv")
    n = len(fin)
    print(f"=== A. Donde termina la ventana ({n} cultivos) ===")
    print(f"  publicada = maximo hasta hoy:      {(fin.fin_publicada == fin.fin_maximo_hasta_hoy).sum()} de {n}")
    print(f"  publicada = maximo de la serie:    {(fin.fin_publicada == fin.fin_maximo_de_la_serie).sum()} de {n}")
    print(f"  el dia final es una medicion:      {fin.dia_final_medido.sum()} de {n}")
    print(fin[fin.fin_publicada != fin.fin_maximo_de_la_serie].to_string())

    # ---------------------------------------------------------------- B
    ventanas = {"maximo hasta hoy (publicada)": publicada,
                "maximo de la serie completa": {c: s.loc[:fin.loc[c, "fin_maximo_de_la_serie"]]
                                                for c, s in completas.items()}}
    pp = est.persona_periodo(raw_l, et, adelanto=1)
    ciego = et.copy(); ciego["evento"] = False; ciego["tiempo"] = ciego["ultimo_dia"]
    pp_ciego = est.persona_periodo(raw_l, ciego, adelanto=1)
    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    m3 = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]

    detalle = {}
    for v, S in ventanas.items():
        detalle[v] = (m1.evaluar(S, et, m2.D)[0].join(m2.correr(S, pp, pp_ciego, et, m3, True, "M2"))
                      .join(m2.correr(S, pp, pp_ciego, et, dia, True, "solodia"))
                      .join(s24.referencias_simples(S)))
    # (tabla, metodo, columna, columna de referencia)
    comparaciones = [
        (6, "persistencia", "pron2_persistencia", "M2_pron2_base"),
        (6, "pendiente local", "pron2_pendiente_local", "M2_pron2_base"),
        (6, "incremento medio", "M2_pron2_base", None),
        (6, "M1", "M2_pron2_M1", "M2_pron2_base"),
        (6, "M2 congelado", "M2_pron2_M2", "M2_pron2_base"),
        (6, "M2 solo dia", "solodia_pron2_M2", "M2_pron2_base"),
        (6, "M2 VCD observada", "M2_pron2_M2_vcd_obs", "M2_pron2_base"),
        (7, "perfil promedio", "rmse_perfil_promedio", "rmse_condicionado"),
        (7, "M1", "rmse_condicionado", None),
        (7, "M2 solo dia", "solodia_rmse_pred", "rmse_condicionado"),
        (7, "M2", "M2_rmse_pred", "rmse_condicionado"),
        (7, "M2 shift real", "M2_rmse_oraculo", "rmse_condicionado")]
    a, b = detalle.values()
    comunes = a.index[a["M2_pron2_base"].notna() & b["M2_pron2_base"].notna()]
    filas = []
    for v, t in detalle.items():
        for grupo, d in (("todos", t), ("comunes a las dos ventanas", t.loc[comunes])):
            for tabla, metodo, col, ref in comparaciones:
                dif, ic = m1.ic_pareado(d[col], d[ref]) if ref else (np.nan, (np.nan, np.nan))
                filas.append({"ventana": v, "grupo": grupo, "tabla": tabla, "metodo": metodo,
                              "cultivos": int(d[col].notna().sum()), "rmse": d[col].mean(),
                              "dif_vs_referencia": dif, "ic_bajo": ic[0], "ic_alto": ic[1]})
    res = pd.DataFrame(filas)
    res.round(5).to_csv(TABLAS / "40_tablas_por_ventana.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n=== B. Tablas 6 y 7 con cada ventana ===")
    print(res.round(4).to_string(index=False))

    # ---------------------------------------------------------------- C
    # hasta fin+1: el ultimo origen es fin-1, el ultimo dia con la ventana abierta
    en_linea = {c: s.loc[:fin.loc[c, "fin_publicada"] + 1] for c, s in completas.items()}
    filas = []
    for v, S_ev in (("t+2 dentro de la ventana (Tabla 6)", publicada), ("ventana abierta en t", en_linea)):
        r, n_or = pronostico(publicada, S_ev, pp, pp_ciego, et, m3, dia)
        for k in r:
            for ref in ("incremento medio", "M2"):
                dif, ic = m1.ic_pareado(r[k], r[ref]) if k != ref else (np.nan, (np.nan, np.nan))
                filas.append({"origenes_evaluados": v, "n_origenes": n_or, "cultivos": len(r), "metodo": k,
                              "rmse": r[k].mean(), "contra": ref, "dif": dif, "ic_bajo": ic[0], "ic_alto": ic[1]})
    linea = pd.DataFrame(filas)
    linea.round(5).to_csv(TABLAS / "40_origenes_en_linea.csv", index=False)
    m = linea[(linea.metodo == "M2") & (linea.contra == "incremento medio")].iloc[0]
    assert abs(m["rmse"] - a["M2_pron2_M2"].mean()) < 1e-9, "el control no reproduce la Tabla 6"
    print("\n=== C. Tabla 6 con todos los origenes en que la ventana sigue abierta ===")
    print(linea.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
