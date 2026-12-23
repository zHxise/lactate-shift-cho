"""
30 - Rivales de la pregunta operativa, e intervalos en cada punto de operacion.

POR QUE ESTE SCRIPT

El script 28 mostro que al final del dia 4 el riesgo ordena los cultivos que
seguiran produciendo lactato el dia 7 (AUC 0.828) y que el calendario no los
ordena en absoluto. La revision contesto, con razon, que el calendario no es el
rival que importa: el operador ya tiene gratis la trayectoria de lactato hasta
el dia 4 y la mira. Comparar contra el azar es comparar contra nada.

Este script anade los rivales que el operador si tiene, todos decididos al
final del dia 4 y evaluados sobre los mismos 89 cultivos elegibles:

  R1  Lactato de hoy          : el nivel del dia 4. "El que va alto seguira alto."
  R2  Pendiente del lactato   : L(4) - L(3). "El que todavia sube seguira."
  R3  Trayectoria completa    : logistica sobre L(2..4) y sus dos diferencias,
                                con la misma validacion agrupada por cultivo.
  R4  VCD del dia 4           : una sola variable, la mas fuerte del modelo.
  R5  VCD + lactato del dia 4 : dos variables.

Todos los rivales que ajustan parametros usan StratifiedGroupKFold por cultivo,
5 x 5, igual que el modelo. Los que no ajustan nada (R1, R2) se usan tal cual.

Ademas:

  - Intervalo de Wilson en el VPP, la sensibilidad y la especificidad de cada
    punto de operacion, que el script 28 no daba. Sin intervalo, un VPP de 0.67
    sobre 27 lotes no dice nada.
  - Prueba exacta de Fisher del VPP contra la prevalencia.
  - El punto de operacion que maximiza el VPP, en vez de fijar el 30% a mano.
  - Diferencias de AUC contra cada rival con IC por bootstrap de cultivos.

POST HOC, pedido en revision (ronda 6).

SALIDAS
   outputs/tablas/30_rivales_operativos.csv
   outputs/tablas/30_puntos_de_operacion.csv

Ejecutar:  python analysis/30_rivales_operativos.py

Desarrollado por Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")

SEED = 0
N_BOOT = 300
DIA_DECISION = 4
DIA_OBJETIVO = 7
FRACCIONES = np.round(np.arange(0.05, 1.0, 0.05), 2)


def wilson(exitos: int, n: int, z: float = 1.959964) -> tuple:
    """IC de Wilson para una proporcion. Con n chico es mucho mejor que el normal."""
    if n == 0:
        return (np.nan, np.nan)
    p = exitos / n
    d = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / d
    medio = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centro - medio), min(1.0, centro + medio))


def puntaje_modelo(pp: pd.DataFrame, cols: list) -> dict:
    """P(no gira antes del dia objetivo) con el modelo completo y mediciones congeladas."""
    acum, veces = {}, {}
    for rep in range(5):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(pp, pp["y"], pp["cult"]):
            m = c15.modelo_robusto().fit(pp.iloc[tr][cols], pp.iloc[tr]["y"])
            for cult, g in pp.iloc[te].groupby("cult"):
                g = g.set_index("dia")
                if DIA_DECISION not in g.index or g.loc[DIA_DECISION, "y"] == 1:
                    continue
                base = g.loc[DIA_DECISION]
                sint = []
                for d in range(DIA_DECISION + 1, DIA_OBJETIVO):
                    f = base.copy()
                    for k in range(3, 12):
                        f[f"d{k}"] = int(d == k)
                    f["d12p"] = int(d >= 12)
                    sint.append(f[cols])
                h = m.predict_proba(pd.DataFrame(sint))[:, 1]
                p = float(np.prod(1.0 - h))
                acum[cult] = acum.get(cult, 0.0) + p
                veces[cult] = veces.get(cult, 0) + 1
    return {c: acum[c] / veces[c] for c in acum}


def oof_logistica(X: pd.DataFrame, y: np.ndarray, grupos: np.ndarray) -> np.ndarray:
    """Prediccion fuera de fold de una logistica, agrupada por cultivo, 5 x 5."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import RobustScaler
    acum = np.zeros(len(y))
    veces = np.zeros(len(y))
    for rep in range(5):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(X, y, grupos):
            m = make_pipeline(SimpleImputer(strategy="median"), RobustScaler(),
                              LogisticRegression(C=1.0, max_iter=2000))
            m.fit(X.iloc[tr], y[tr])
            acum[te] += m.predict_proba(X.iloc[te])[:, 1]
            veces[te] += 1
    return acum / veces


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = est.persona_periodo(raw_l, et, adelanto=1)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    cols = dia + receta + list(est.MEDICIONES.values()) + ["dvcd"]

    p_mod = puntaje_modelo(pp, cols)
    cultivos = sorted(p_mod)

    # desenlace: sigue produciendo el dia 7
    y = np.array([int((not et.loc[c, "evento"]) or et.loc[c, "dia"] >= DIA_OBJETIVO)
                  for c in cultivos])
    n, k = len(y), int(y.sum())
    prev = k / n
    print(f"{n} cultivos elegibles al final del dia {DIA_DECISION}; "
          f"{k} ({prev:.0%}) seguian produciendo el dia {DIA_OBJETIVO}.\n")

    # --- lactato y VCD crudos del dia 4, que es lo que el operador tiene ----
    lac = raw_l.pivot_table(index="cult", columns="day", values="[Lactate]", aggfunc="mean")
    vcd = raw_l.pivot_table(index="cult", columns="day", values="VCD", aggfunc="mean")
    L = lac.reindex(cultivos)
    V = vcd.reindex(cultivos)

    traj = pd.DataFrame({
        "L2": L[2].values, "L3": L[3].values, "L4": L[4].values,
        "dL3": (L[3] - L[2]).values, "dL4": (L[4] - L[3]).values,
    }, index=cultivos)
    g = np.arange(n)   # un cultivo por fila: agrupar por fila es agrupar por cultivo

    puntajes = {
        "modelo_completo": np.array([p_mod[c] for c in cultivos]),
        "R1_lactato_hoy": L[4].values,
        "R2_pendiente_lactato": (L[4] - L[3]).values,
        "R3_trayectoria_lactato": oof_logistica(traj, y, g),
        "R4_vcd_dia4": -V[4].values,          # mas VCD -> gira antes -> menor puntaje
        "R5_vcd_y_lactato": oof_logistica(
            pd.DataFrame({"vcd4": V[4].values, "lac4": L[4].values,
                          "dvcd4": (V[4] - V[3]).values}, index=cultivos), y, g),
        "R0_solo_el_dia": np.zeros(n),        # constante: no ordena nada
    }

    rng = np.random.default_rng(SEED)
    idx = [rng.choice(n, n, replace=True) for _ in range(N_BOOT)]

    def auc_de(v):
        ok = ~np.isnan(v)
        return roc_auc_score(y[ok], v[ok]) if len(set(y[ok])) == 2 else np.nan

    base = puntajes["modelo_completo"]
    filas = []
    for nom, v in puntajes.items():
        a = 0.5 if nom == "R0_solo_el_dia" else auc_de(v)
        if nom == "modelo_completo" or nom == "R0_solo_el_dia":
            dif = np.nan if nom == "modelo_completo" else np.nan
            lo = hi = np.nan
        else:
            d = []
            for i in idx:
                ok = ~np.isnan(v[i])
                if len(set(y[i][ok])) < 2:
                    continue
                d.append(roc_auc_score(y[i][ok], base[i][ok]) - roc_auc_score(y[i][ok], v[i][ok]))
            dif = roc_auc_score(y[~np.isnan(v)], base[~np.isnan(v)]) - a
            lo, hi = np.percentile(d, [2.5, 97.5])
        ab = []
        if nom != "R0_solo_el_dia":
            for i in idx:
                ok = ~np.isnan(v[i])
                if len(set(y[i][ok])) == 2:
                    ab.append(roc_auc_score(y[i][ok], v[i][ok]))
        ic = np.percentile(ab, [2.5, 97.5]) if ab else (np.nan, np.nan)
        filas.append({"puntaje": nom, "auc": a, "auc_ic_bajo": ic[0], "auc_ic_alto": ic[1],
                      "dif_vs_modelo": dif, "dif_ic_bajo": lo, "dif_ic_alto": hi,
                      "dif_ic_excluye_0": bool(lo > 0) if not np.isnan(lo) else False})
    riv = pd.DataFrame(filas)
    print(riv.round(4).to_string(index=False), "\n")
    riv.round(5).to_csv(TABLAS / "30_rivales_operativos.csv", index=False)

    # --- puntos de operacion del modelo, con intervalos ---------------------
    filas = []
    for frac in FRACCIONES:
        u = float(np.quantile(base, 1 - frac))
        marca = base >= u
        vp = int((marca & (y == 1)).sum()); fp = int((marca & (y == 0)).sum())
        fn = int((~marca & (y == 1)).sum()); vn = int((~marca & (y == 0)).sum())
        vpp_lo, vpp_hi = wilson(vp, vp + fp)
        se_lo, se_hi = wilson(vp, k)
        sp_lo, sp_hi = wilson(vn, n - k)
        p_fisher = fisher_exact([[vp, fp], [fn, vn]], alternative="greater")[1]
        filas.append({"fraccion_marcada": frac, "umbral": round(u, 4),
                      "marcados": int(marca.sum()), "vp": vp, "fp": fp, "fn": fn, "vn": vn,
                      "vpp": vp / (vp + fp) if vp + fp else np.nan,
                      "vpp_ic_bajo": vpp_lo, "vpp_ic_alto": vpp_hi,
                      "sensibilidad": vp / k, "sens_ic_bajo": se_lo, "sens_ic_alto": se_hi,
                      "especificidad": vn / (n - k), "esp_ic_bajo": sp_lo, "esp_ic_alto": sp_hi,
                      "vpp_al_azar": prev, "p_fisher_vpp_vs_azar": p_fisher,
                      "lotes_ganados_vs_azar": vp - (vp + fp) * prev})
    po = pd.DataFrame(filas)
    print(po[["fraccion_marcada", "marcados", "vpp", "vpp_ic_bajo", "vpp_ic_alto",
              "sensibilidad", "p_fisher_vpp_vs_azar", "lotes_ganados_vs_azar"]].round(3).to_string(index=False))
    po.round(5).to_csv(TABLAS / "30_puntos_de_operacion.csv", index=False)

    mejor = po.loc[po.vpp.idxmax()]
    print(f"\nVPP maximo: {mejor.vpp:.3f} marcando el {mejor.fraccion_marcada:.0%} "
          f"({int(mejor.marcados)} lotes), contra {prev:.3f} al azar.")
    r30 = po[po.fraccion_marcada == 0.30].iloc[0]
    print(f"Marcando el 30%: VPP {r30.vpp:.3f} (IC Wilson {r30.vpp_ic_bajo:.3f} a "
          f"{r30.vpp_ic_alto:.3f}), p exacta {r30.p_fisher_vpp_vs_azar:.4f}, "
          f"{r30.lotes_ganados_vs_azar:.1f} lotes ganados sobre marcar al azar.")
    rango = po[(po.fraccion_marcada >= 0.05) & (po.fraccion_marcada <= 0.65)]
    print(f"VPP entre el 5% y el 65% marcado: {rango.vpp.min():.2f} a {rango.vpp.max():.2f} "
          f"(plano = ordenamiento debil en la cola).")
    print("\nAnalisis POST HOC pedido en la ronda 6 de revision.")


if __name__ == "__main__":
    main()
