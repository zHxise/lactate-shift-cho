"""42 - The signs of alfa and beta: what part comes from the data and what part from
     the constraint.

WHY THIS SCRIPT

Section 3.8 concludes that production before the shift is almost all proportional
to growth because beta comes out 0, but that fit FORBIDS beta < 0, and there is
room for an objection there. In cinetico_parametros.csv, without that
constraint, beta comes out negative in 60 of 100 cultures and alfa in 9.

Two things to separate:
- That CSV is from script 14, which is another model: without pH or pCO2, with
  the signed change of VCD and on the full series. It is not equation (3).
- The underlying objection does not depend on that. Here the constraint is
  removed in equation (3) itself, with the same data and the same window.

A. Equation (3) with the published constraints, releasing only beta, and
   releasing alfa and beta (k stays >= 0, as in script 14), with CI by bootstrap
   of cultures. alfa is growth-linked production with pH and pCO2 at their mean,
   so a negative alfa alone does not prove an impossible sign: the full
   coefficient, alfa + ap pH' + ac pCO2', averaged before the shift, is also
   counted.
B. The same production culture by culture, only with the intervals before the
   shift and with ap and ac fixed at the common value. How many negative alfas
   and betas there are, and how many can be told apart from zero with those few
   points.
C. Whether the constraint changes Tables 6 and 7.

POST HOC verification analysis. The published model does not change.

OUTPUT
   outputs/tablas/42_signos_ajuste_comun.csv
   outputs/tablas/42_signos_por_cultivo.csv
   outputs/tablas/42_limite_en_tablas_6_y_7.csv

Run:  python analysis/42_signos_cinetica.py

Developed by Arturo Rodriguez.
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
    """Like m1.ajustar_ef, but allows releasing the constraints of alfa and beta.

    Returns the parameters (mean alfa first) and the alfas of each culture.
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
        # full growth coefficient, averaged with weight dX+ before the shift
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
    assert np.allclose(ref, puntual["con limites (publicado)"], atol=1e-4), "the control does not reproduce script 18"
    A = pd.DataFrame(filas)
    A.round(5).to_csv(TABLAS / "42_signos_ajuste_comun.csv", index=False)
    print("=== A. Equation (3) with and without constraints ===")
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
    print(f"\n=== B. By culture, before the shift ({len(C)} cultures, median of {C.intervalos.median():.0f} intervals) ===")
    for k in ("alfa", "beta"):
        print(f"{k}: median {C[k].median():.3f}, negative in {(C[k] < 0).sum()}, "
              f"whole 95% CI below 0 in {(C[k + '_ic_alto'] < 0).sum()}, whole above 0 in {(C[k + '_ic_bajo'] > 0).sum()}")

    # ---------------------------------------------------------------- C
    pp = est.persona_periodo(raw_l, et, adelanto=1)
    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    m3 = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]
    # person-periods up to the last day, without using when the shift was (as in script 40)
    et_ciego = et.copy(); et_ciego["evento"] = False; et_ciego["tiempo"] = et_ciego["ultimo_dia"]
    ciego = est.persona_periodo(raw_l, et_ciego, adelanto=1)
    original, res = m1.ajustar_ef, {}
    for nombre, libre in AJUSTES.items():
        if any(libre):
            # the constraints of the fit are released; the alfa of a NEW culture stays bounded at 0
            # (m2.alfa_cond2). Model 1 does not take part in these columns.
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
    print("\n=== C. Effect of the constraint on Tables 6 and 7 ===")
    print(D.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
