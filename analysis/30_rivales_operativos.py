"""30 - Rivals of the operational question, and intervals at each operating point.

WHY THIS SCRIPT

Script 28 showed that at the end of day 4 the risk ranks the cultures that will
still produce lactate on day 7 (AUC 0.828) and that the calendar does not rank
them at all. The review answered, rightly, that the calendar is not the rival
that matters: the operator already has the lactate trajectory up to day 4 for
free and looks at it. Comparing against chance is comparing against nothing.

This script adds the rivals the operator does have, all decided at the end of day
4 and evaluated on the same 89 eligible cultures:

  R1  Today's lactate          : the day-4 level. "The one that is high stays high."
  R2  Lactate slope            : L(4) - L(3). "The one still rising will continue."
  R3  Full trajectory          : logistic on L(2..4) and its two differences,
                                 with the same validation grouped by culture.
  R4  Day-4 VCD                : a single variable, the strongest of the model.
  R5  Day-4 VCD + lactate      : two variables.

All rivals that fit parameters use StratifiedGroupKFold by culture, 5 x 5, like
the model. Those that fit nothing (R1, R2) are used as they are.

In addition:

  - Wilson interval for the PPV, sensitivity and specificity of each operating
    point, which script 28 did not give. Without an interval, a PPV of 0.67 over
    27 batches says nothing.
  - Fisher exact test of the PPV against the prevalence.
  - The operating point that maximizes PPV, instead of fixing 30% by hand.
  - AUC differences against each rival with CI by bootstrap of cultures.

POST HOC, added when reviewing the work.

OUTPUTS
   outputs/tablas/30_rivales_operativos.csv
   outputs/tablas/30_puntos_de_operacion.csv

NOTE. The figures quoted in this header are those that motivated the script,
computed with scikit-learn 1.7.2. The current ones (1.9.1) are in the output
tables and in the README.

Run:  python analysis/30_rivales_operativos.py

Developed by Arturo Rodriguez.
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
    """Wilson CI for a proportion. With small n it is much better than the normal one."""
    if n == 0:
        return (np.nan, np.nan)
    p = exitos / n
    d = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / d
    medio = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centro - medio), min(1.0, centro + medio))


def puntaje_modelo(pp: pd.DataFrame, cols: list) -> dict:
    """P(no shift before the target day) with the full model and frozen measurements."""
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
    """Out-of-fold prediction of a logistic, grouped by culture, 5 x 5."""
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

    # outcome: still producing on day 7
    y = np.array([int((not et.loc[c, "evento"]) or et.loc[c, "dia"] >= DIA_OBJETIVO)
                  for c in cultivos])
    n, k = len(y), int(y.sum())
    prev = k / n
    print(f"{n} eligible cultures at the end of day {DIA_DECISION}; "
          f"{k} ({prev:.0%}) were still producing on day {DIA_OBJETIVO}.\n")

    # --- raw day-4 lactate and VCD, which is what the operator has -------------
    lac = raw_l.pivot_table(index="cult", columns="day", values="[Lactate]", aggfunc="mean")
    vcd = raw_l.pivot_table(index="cult", columns="day", values="VCD", aggfunc="mean")
    L = lac.reindex(cultivos)
    V = vcd.reindex(cultivos)

    traj = pd.DataFrame({
        "L2": L[2].values, "L3": L[3].values, "L4": L[4].values,
        "dL3": (L[3] - L[2]).values, "dL4": (L[4] - L[3]).values,
    }, index=cultivos)
    g = np.arange(n)   # one culture per row: grouping by row is grouping by culture

    puntajes = {
        "modelo_completo": np.array([p_mod[c] for c in cultivos]),
        "R1_lactato_hoy": L[4].values,
        "R2_pendiente_lactato": (L[4] - L[3]).values,
        "R3_trayectoria_lactato": oof_logistica(traj, y, g),
        "R4_vcd_dia4": -V[4].values,          # more VCD -> shifts earlier -> lower score
        "R5_vcd_y_lactato": oof_logistica(
            pd.DataFrame({"vcd4": V[4].values, "lac4": L[4].values,
                          "dvcd4": (V[4] - V[3]).values}, index=cultivos), y, g),
        "R0_solo_el_dia": np.zeros(n),        # constant: ranks nothing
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
            # The difference is PAIRED: the model is re-scored on the same rows on which
            # the rival is defined, so it is not the subtraction of the two AUC columns
            # when the rival has missing values.
            n_rival = int((~np.isnan(v)).sum())
            auc_base_sub = float(roc_auc_score(y[~np.isnan(v)], base[~np.isnan(v)]))
        ab = []
        if nom != "R0_solo_el_dia":
            for i in idx:
                ok = ~np.isnan(v[i])
                if len(set(y[i][ok])) == 2:
                    ab.append(roc_auc_score(y[i][ok], v[i][ok]))
        ic = np.percentile(ab, [2.5, 97.5]) if ab else (np.nan, np.nan)
        if nom in ("modelo_completo", "R0_solo_el_dia"):
            n_rival, auc_base_sub = int((~np.isnan(v)).sum()), np.nan
        filas.append({"puntaje": nom, "auc": a, "auc_ic_bajo": ic[0], "auc_ic_alto": ic[1],
                      "n_cultivos": n_rival, "auc_modelo_en_esas_filas": auc_base_sub,
                      "dif_vs_modelo": dif, "dif_ic_bajo": lo, "dif_ic_alto": hi,
                      "dif_ic_excluye_0": bool(lo > 0) if not np.isnan(lo) else False})
    riv = pd.DataFrame(filas)
    print(riv.round(4).to_string(index=False), "\n")
    riv.round(5).to_csv(TABLAS / "30_rivales_operativos.csv", index=False)

    # --- operating points of the model, with intervals -----------------------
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
    print(f"\nMaximum PPV: {mejor.vpp:.3f} flagging {mejor.fraccion_marcada:.0%} "
          f"({int(mejor.marcados)} batches), against {prev:.3f} at random.")
    r30 = po[po.fraccion_marcada == 0.30].iloc[0]
    print(f"Flagging 30%: PPV {r30.vpp:.3f} (Wilson CI {r30.vpp_ic_bajo:.3f} to "
          f"{r30.vpp_ic_alto:.3f}), exact p {r30.p_fisher_vpp_vs_azar:.4f}, "
          f"{r30.lotes_ganados_vs_azar:.1f} batches gained over flagging at random.")
    rango = po[(po.fraccion_marcada >= 0.05) & (po.fraccion_marcada <= 0.65)]
    print(f"PPV between 5% and 65% flagged: {rango.vpp.min():.2f} to {rango.vpp.max():.2f} "
          f"(flat = weak ranking in the tail).")
    print("\nPOST HOC analysis added when reviewing the work.")


if __name__ == "__main__":
    main()
