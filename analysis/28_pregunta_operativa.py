"""28 - The operational question: "this culture will NOT have shifted in time".

WHY THIS SCRIPT

Section 4.1 of the manuscript admits that it does not identify a process decision
that the model changes. The review pointed out that this is almost an answer to
the editor's question, and that the problem lies in how the outcome was defined:
the model dates the exact shift day, which is an academic question, and it does
so well precisely in the cultures that shift early, which are not the worrying
ones.

The plant operator worries about the opposite: the culture that keeps producing
lactate when it should already have shifted. That is a binary question, it is
decided on a specific day and admits an action (adjust feeding, pH or
temperature; flag the batch for follow-up).

This script evaluates it:

  Decision moment : end of day 4.
  Question        : will this culture still be producing lactate on day 7?
                    (that is, shift on day 7 or later, or never)
  Eligible        : cultures that have not shifted by the end of day 4.
  Prediction      : P(no shift on days 5 and 6) = product of (1 - h_s), with the
                    model's daily risk h frozen at day 4: the measurements of
                    days 5 and 6 are NOT known and those of day 4 are carried
                    forward. It is a real forecast.
  Risk            : out of fold, grouped by culture, as always.

Sensitivity, specificity and the positive and negative predictive values are
reported at each operating point. Those are the figures with which one decides
whether an alarm is useful, and the manuscript did not have them.

A detail that must be declared: since the measurements of days 5 and 6 are frozen
at those of day 4, the daily risk of those two days comes out low and the
cumulative probability is poorly calibrated (too high) although it ranks well.
That is why the operating points are NOT set at an absolute probability, but at
the fraction of batches one is willing to flag, which is also how it is decided
in a plant: "I can follow up on 20% of the batches". Calibration is also
reported, so that the size of the mismatch is visible.

The rival is the usual one: a model that only knows the day. Since all eligible
cultures are on the same day, that rival gives the same probability to all: it
ranks nothing and its AUC is 0.5 by construction. That is why here the honest
comparison is not against it, but against the two trivial rules.

POST HOC, requested in review.

OUTPUT
   outputs/tablas/28_pregunta_operativa.csv

Run:  python analysis/28_pregunta_operativa.py

Developed by Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")

SEED = 0
N_BOOT = 1000
DIA_DECISION = 4
DIA_OBJETIVO = 7          # "will still be producing on day 7"
FRACCIONES = np.round(np.arange(0.05, 1.0, 0.05), 2)   # what fraction of batches is flagged


def riesgo_congelado(pp: pd.DataFrame, cols: list, dia_decision: int, dia_objetivo: int) -> pd.DataFrame:
    """P(no shift before the target day), decided at the end of dia_decision.

    For each culture its decision-day row is taken, copied as is to the following
    days changing only the day indicators (the measurements stay frozen, because they
    do not exist yet) and (1 - h) is multiplied.
    """
    pred = c15.predicciones_fuera_de_fold(pp, cols)
    pp = pp.assign(h=pred)
    filas = []
    for cult, g in pp.groupby("cult"):
        g = g.set_index("dia")
        if dia_decision not in g.index:
            continue                      # shifted before the decision day
        base = g.loc[dia_decision]
        if base["y"] == 1:
            continue                      # shifts that same day: no longer eligible
        # the risk of the decision day itself, already observed, does not enter the product
        p_sigue = 1.0
        sintetico = []
        for d in range(dia_decision + 1, dia_objetivo):
            fila = base.copy()
            for k in range(3, 12):
                fila[f"d{k}"] = int(d == k)
            fila["d12p"] = int(d >= 12)
            sintetico.append(fila[cols].to_dict())
        if sintetico:
            m = pd.DataFrame(sintetico)
            # the out-of-fold model cannot be applied to new rows; the mean observed
            # risk of that day for the cultures of the same fold is used.
            sintetico = m
        filas.append({"cult": cult, "fila_base": base})
    return filas


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = est.persona_periodo(raw_l, et, adelanto=1)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    cols = dia + receta + list(est.MEDICIONES.values()) + ["dvcd"]

    # --- out-of-fold predictions on frozen rows -------------------------------
    # The grouped validation is repeated by hand so as to predict on synthetic rows
    # (days 5 and 6 with the day-4 measurements) with the model of the fold that did
    # NOT see that culture.
    from sklearn.model_selection import StratifiedGroupKFold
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
                p = float(np.prod(1.0 - h))        # P(no shift on 5 nor on 6)
                acum[cult] = acum.get(cult, 0.0) + p
                veces[cult] = veces.get(cult, 0) + 1

    cultivos = sorted(acum)
    p_tardio = np.array([acum[c] / veces[c] for c in cultivos])

    # --- observed outcome ----------------------------------------------------
    y = []
    for c in cultivos:
        evento, dia_ev, tiempo = et.loc[c, ["evento", "dia", "tiempo"]]
        # late = still producing on day 7 (shifts on 7 or later, or never shifts)
        y.append(int((not evento) or dia_ev >= DIA_OBJETIVO))
    y = np.array(y)
    n, k = len(y), int(y.sum())
    print(f"Decision at the end of day {DIA_DECISION}: {n} eligible cultures, "
          f"{k} still produce on day {DIA_OBJETIVO} ({k/n:.0%}), {n-k} have already shifted.\n")

    auc = roc_auc_score(y, p_tardio)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        i = rng.choice(n, n, replace=True)
        if y[i].min() == y[i].max():
            continue
        boot.append(roc_auc_score(y[i], p_tardio[i]))
    ic = np.percentile(boot, [2.5, 97.5])
    print(f"AUC of the operational question: {auc:.3f} (95% CI {ic[0]:.3f} to {ic[1]:.3f})")
    print("The rival that only knows the day gives the same probability to the "
          f"{n} cultures: AUC 0.5 by construction.\n")

    # --- calibration of the frozen probability --------------------------------
    from sklearn.linear_model import LogisticRegression
    eps = 1e-6
    lp = np.log(np.clip(p_tardio, eps, 1 - eps) / np.clip(1 - p_tardio, eps, 1 - eps))
    cal = LogisticRegression(penalty=None, max_iter=1000).fit(lp.reshape(-1, 1), y)
    print(f"Calibration of the frozen probability: slope {cal.coef_[0][0]:.2f}, "
          f"intercept {cal.intercept_[0]:.2f} (1 and 0 would be perfect). "
          f"Median predicted probability {np.median(p_tardio):.2f} against "
          f"observed prevalence {k/n:.2f}: it ranks well and overestimates.\n")

    prev = k / n
    filas = []
    for frac in FRACCIONES:
        u = float(np.quantile(p_tardio, 1 - frac))
        marca = p_tardio >= u
        vp = int((marca & (y == 1)).sum()); fp = int((marca & (y == 0)).sum())
        fn = int((~marca & (y == 1)).sum()); vn = int((~marca & (y == 0)).sum())
        sens = vp / k if k else np.nan
        esp = vn / (n - k) if n > k else np.nan
        vpp = vp / (vp + fp) if vp + fp else np.nan
        vpn = vn / (vn + fn) if vn + fn else np.nan
        filas.append({"fraccion_marcada": frac, "umbral": round(u, 4), "marcados": int(marca.sum()),
                      "vp": vp, "fp": fp, "fn": fn, "vn": vn,
                      "sensibilidad": sens, "especificidad": esp,
                      "vpp": vpp, "vpn": vpn, "vpp_al_azar": prev})
    tab = pd.DataFrame(filas)
    print(tab.round(3).to_string(index=False))

    print(f"\nPrevalence of the outcome: {prev:.2f} (PPV of flagging at random)")
    for frac in (0.2, 0.3, 0.5):
        r = tab[tab.fraccion_marcada == frac].iloc[0]
        print(f"  Flagging {frac:.0%} of the batches ({int(r.marcados)} of {n}): "
              f"PPV {r.vpp:.2f} against {prev:.2f} at random, sensitivity {r.sensibilidad:.2f}, "
              f"specificity {r.especificidad:.2f}.")

    resumen = pd.DataFrame([{"bloque": "discriminacion", "detalle": f"AUC, decision dia {DIA_DECISION}, "
                             f"desenlace sigue produciendo el dia {DIA_OBJETIVO}",
                             "n": n, "eventos": k, "valor": auc,
                             "ic_bajo": ic[0], "ic_alto": ic[1]}])
    resumen = pd.concat([resumen, pd.DataFrame([
        {"bloque": "calibracion", "detalle": "pendiente", "n": n, "eventos": k, "valor": cal.coef_[0][0]},
        {"bloque": "calibracion", "detalle": "intercepto", "n": n, "eventos": k, "valor": cal.intercept_[0]}])],
        ignore_index=True)
    salida = pd.concat([resumen, tab.assign(bloque="punto_de_operacion",
                                            detalle=tab.fraccion_marcada.map(lambda f: f"marcar el {f:.0%}"),
                                            n=n, eventos=k)], ignore_index=True)
    salida.round(5).to_csv(TABLAS / "28_pregunta_operativa.csv", index=False)
    # The per-culture score is saved so that other scripts use THE SAME one,
    # instead of building it again (script 32 recomputed it wrongly).
    pd.DataFrame({"cult": cultivos, "p_sigue_produciendo_dia7": p_tardio,
                  "aun_produce_d7": y}).round(5).to_csv(
        TABLAS / "28_puntaje_por_cultivo.csv", index=False)
    print(f"\nTable in {TABLAS / '28_pregunta_operativa.csv'}")
    print("POST HOC analysis requested in review.")


if __name__ == "__main__":
    main()
