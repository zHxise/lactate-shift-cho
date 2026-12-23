"""
42 - Los signos de alfa y beta: que parte viene de los datos y que parte del limite.

POR QUE ESTE SCRIPT

El revisor mecanistico de la ronda 8 senalo que la seccion 3.8 concluye que la
produccion antes del shift es casi toda proporcional al crecimiento porque beta
sale 0, pero ese ajuste PROHIBE beta < 0. En cinetico_parametros.csv, sin ese
limite, beta sale negativa en 60 de 100 cultivos y alfa en 9.

Dos cosas que hay que separar:
- Ese CSV es del script 14, que es otro modelo: sin pH ni pCO2, con el cambio de
  VCD con signo y sobre la serie completa. No es la ecuacion (3).
- La objecion de fondo no depende de eso. Aqui se quita el limite en la propia
  ecuacion (3), con los mismos datos y la misma ventana.

A. Ecuacion (3) con los limites publicados, soltando solo beta, y soltando alfa y
   beta (k sigue >= 0, como en el script 14), con IC por bootstrap de cultivos.
   alfa es la produccion por crecimiento con pH y pCO2 en su media, asi que una
   alfa negativa sola no prueba un signo imposible: tambien se cuenta el
   coeficiente completo, alfa + ap pH' + ac pCO2', promediado antes del shift.
B. La misma produccion cultivo por cultivo, solo con los intervalos anteriores al
   shift y con ap y ac fijos en el valor comun. Cuantas alfas y betas negativas
   hay, y cuantas se distinguen de cero con esos pocos puntos.
C. Si el limite cambia las Tablas 6 y 7.

Analisis POST HOC de verificacion. El modelo publicado no cambia.

SALIDA
   outputs/tablas/42_signos_ajuste_comun.csv
   outputs/tablas/42_signos_por_cultivo.csv
   outputs/tablas/42_limite_en_tablas_6_y_7.csv

Ejecutar:  python analysis/42_signos_cinetica.py

Desarrollado por Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import lsq_linear

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
m1 = import_module("17_modelo1_crecimiento")
m2 = import_module("18_modelo2_dos_estados")

SEED = 0
N_BOOT = 300
PARAMETROS = ["alfa", "beta", "k", "ap", "ac"]


def efectos_fijos(bloques, alfa_libre, beta_libre):
    """Como m1.ajustar_ef, pero permite soltar los limites de alfa y de beta.

    Devuelve los parametros (alfa media primero) y las alfas de cada cultivo.
    """
    bl = []
    for A, y in bloques:
        ok = np.isfinite(A).all(axis=1) & np.isfinite(y)
        if ok.sum():
            bl.append((A[ok], y[ok]))
    n = len(bl)
    filas = []
    for j, (A, y) in enumerate(bl):
        Z = np.zeros((len(y), n))
        Z[:, j] = A[:, 0]
        filas.append(np.hstack([Z, A[:, 1:]]))
    X, Y = np.vstack(filas), np.concatenate([y for _, y in bl])
    a0, b0 = (-np.inf if x else 0 for x in (alfa_libre, beta_libre))
    r = lsq_linear(X, Y, bounds=([a0] * n + [b0, 0, -np.inf, -np.inf], np.inf))
    con = np.array([np.any(A[:, 0] > 0) for A, _ in bl])
    return np.concatenate([[r.x[:n][con].mean()], r.x[n:]]), r.x[:n]


AJUSTES = {"con limites (publicado)": (False, False), "beta sin limite": (False, True),
           "alfa y beta sin limite": (True, True)}


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    S = m1.series(raw_l, et, m1.CORTE_VCD)
    cult = sorted(S)
    todo = pd.concat([S[c] for c in cult])
    mu = (todo["ph_prev"].mean(), todo["pco2_prev"].mean())
    sd = (todo["ph_prev"].std(), todo["pco2_prev"].std())
    B = {c: m2.matriz2(S[c], m2.f_obs(S[c], et.loc[c]), mu, sd, True) for c in cult}

    # ---------------------------------------------------------------- A
    filas, puntual = [], {}
    for nombre, libre in AJUSTES.items():
        p, alfas = efectos_fijos([B[c] for c in cult], *libre)
        puntual[nombre] = p
        # coeficiente completo del crecimiento, promediado con peso dX+ antes del shift
        completo = np.array([a_i + (p[3] * M[:, 3].sum() + p[4] * M[:, 4].sum()) / M[:, 0].sum()
                             if M[:, 0].sum() > 0 else np.nan for a_i, (M, _) in zip(alfas, B.values())])
        rng = np.random.default_rng(SEED)
        bs = np.array([efectos_fijos([B[c] for c in rng.choice(cult, len(cult), replace=True)], *libre)[0]
                       for _ in range(N_BOOT)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        for i, k in enumerate(PARAMETROS):
            filas.append({"ajuste": nombre, "parametro": k, "valor": p[i], "ic_bajo": lo[i], "ic_alto": hi[i],
                          "replicas_negativas": (bs[:, i] < 0).mean(), "cultivos": int(np.isfinite(completo).sum()),
                          "alfas_en_cero_o_menos": int((alfas[np.isfinite(completo)] < 1e-6).sum()),
                          "coeficiente_completo_negativo": int((completo < 0).sum())})
    ref = m2.ajustar2(S, cult, et, mu, sd, True)
    assert np.allclose(ref, puntual["con limites (publicado)"], atol=1e-4), "el control no reproduce el script 18"
    A = pd.DataFrame(filas)
    A.round(5).to_csv(TABLAS / "42_signos_ajuste_comun.csv", index=False)
    print("=== A. Ecuacion (3) con y sin limites ===")
    print(A.round(4).to_string(index=False))

    # ---------------------------------------------------------------- B
    ap, ac = puntual["alfa y beta sin limite"][3:5]
    filas = []
    for c in cult:
        M, y = B[c]
        pre = (m2.f_obs(S[c], et.loc[c])[:-1] == 0) & np.isfinite(M).all(axis=1) & np.isfinite(y)
        X, z = M[pre][:, :2], y[pre] - M[pre][:, 3] * ap - M[pre][:, 4] * ac
        gl = len(z) - 2
        if gl < 1 or np.linalg.matrix_rank(X) < 2:
            continue
        b = np.linalg.lstsq(X, z, rcond=None)[0]
        ee = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * ((z - X @ b) ** 2).sum() / gl)
        t = stats.t.ppf(0.975, gl)
        filas.append({"cult": c, "intervalos": len(z), "alfa": b[0], "beta": b[1],
                      "alfa_ic_bajo": b[0] - t * ee[0], "alfa_ic_alto": b[0] + t * ee[0],
                      "beta_ic_bajo": b[1] - t * ee[1], "beta_ic_alto": b[1] + t * ee[1]})
    C = pd.DataFrame(filas)
    C.round(5).to_csv(TABLAS / "42_signos_por_cultivo.csv", index=False)
    print(f"\n=== B. Por cultivo, antes del shift ({len(C)} cultivos, mediana de {C.intervalos.median():.0f} intervalos) ===")
    for k in ("alfa", "beta"):
        print(f"{k}: mediana {C[k].median():.3f}, negativa en {(C[k] < 0).sum()}, "
              f"IC95 entero bajo 0 en {(C[k + '_ic_alto'] < 0).sum()}, entero sobre 0 en {(C[k + '_ic_bajo'] > 0).sum()}")

    # ---------------------------------------------------------------- C
    pp = est.persona_periodo(raw_l, et, adelanto=1)
    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    m3 = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]
    # personas-periodo hasta el ultimo dia, sin usar cuando fue el shift (como en el script 40)
    et_ciego = et.copy(); et_ciego["evento"] = False; et_ciego["tiempo"] = et_ciego["ultimo_dia"]
    ciego = est.persona_periodo(raw_l, et_ciego, adelanto=1)
    original, res = m1.ajustar_ef, {}
    for nombre, libre in AJUSTES.items():
        if any(libre):
            # se sueltan los limites del ajuste; la alfa de un cultivo NUEVO sigue acotada en 0
            # (m2.alfa_cond2). El modelo 1 no interviene en estas columnas.
            m1.ajustar_ef = lambda bloques, lo, libre=libre: (efectos_fijos(bloques, *libre)[0], np.nan)
        res[nombre] = m2.correr(S, pp, ciego, et, m3, True, "M2")
    m1.ajustar_ef = original
    a = res["con limites (publicado)"]
    filas = []
    for nombre, b in list(res.items())[1:]:
        for tabla, col in (("Tabla 7, perfil", "M2_rmse_pred"), ("Tabla 6, pronostico a 2 dias", "M2_pron2_M2")):
            d, ic = m1.ic_pareado(b[col], a[col])
            filas.append({"ajuste": nombre, "tabla": tabla, "rmse_publicado": a[col].mean(), "rmse": b[col].mean(),
                          "dif": d, "ic_bajo": ic[0], "ic_alto": ic[1]})
        d, ic = m1.ic_pareado(b["M2_pron2_M2"], b["M2_pron2_base"])
        filas.append({"ajuste": nombre, "tabla": "Tabla 6, contra la referencia simple", "rmse_publicado": np.nan,
                      "rmse": b["M2_pron2_M2"].mean(), "dif": d, "ic_bajo": ic[0], "ic_alto": ic[1]})
    D = pd.DataFrame(filas)
    D.round(5).to_csv(TABLAS / "42_limite_en_tablas_6_y_7.csv", index=False)
    print("\n=== C. Efecto del limite en las Tablas 6 y 7 ===")
    print(D.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
