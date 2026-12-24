"""16 - Tests before the mechanistic model: shift reversibility and glutamine.

A. REVERSIBILITY (diagnosis of structure 3 of the model proposal)
   Structure 3 assumes a switch with "memory": once the culture starts consuming
   lactate, it stays there (hysteresis). If many cultures PRODUCE lactate again
   in a sustained way after the shift, that idea loses support. The same logic
   that defines the shift is used, reversed: re-production = specific rate q > 0
   for 2 consecutive intervals after the shift AND lactate rises from its
   post-shift minimum by at least 15% of the culture's own AMPLITUDE (maximum -
   minimum of the smoothed series), confirmed in the raw values.
   Correction from the review: the earlier version asked for a rise of 15%
   RELATIVE to the minimum. With min-max data that minimum is almost zero (median
   0.010), so 15% of it is noise (~0.0015) and also depends on the unknown offset
   of the normalization. The culture's amplitude does not depend on that offset.
   The earlier rule and the 0% one (no filter) are kept as sensitivity, together
   with how many days after the shift it happens, and whether the culture was
   still growing or already declining (late re-production in decline is another
   phenomenon, not the same switch going back).

B. GLUTAMINE AS A DEPLETION EVENT
   The literature (Zagari 2013, Hong 2018) says that what coincides with the
   shift is glutamine DEPLETION, not its level. Before modelling, how glutamine
   behaves in this dataset is described (if it almost never runs out, there is no
   event to detect). Then:
   - event = glutamine (forward filled only) falls to percentile q or below;
     q = 5, 10, 20. The threshold is computed ONLY with the training rows of each
     fold (computing it on the whole dataset would be information leakage);
   - the event is added to the daily risk model (M3 of script 15, data with QC)
     and the out-of-fold AUC improvement is measured with CI by culture;
   - temporal coincidence: how many cultures have their first depletion day
     within ±1 day of the shift, against chance (permutation), as was done with
     temperature.

Run:  python analysis/16_reversibilidad_glutamina.py

Developed by Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactateshift import regularize, smooth  # noqa: E402

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
tasa = import_module("10_tasa_especifica")
SEED = 0
PERCENTILES = (5, 10, 20)


# ---------------------------------------------------------------- A
def reproduccion(dias, lac, vcd, dia_shift, subida_min, base="amplitud"):
    """First day (after the shift) of sustained re-production, or NaN.

    base="amplitud": the rise is measured as a fraction of (max - min) of the
                     culture and must also be seen in the raw values (main rule).
    base="minimo":   earlier rule, rise relative to the minimum (sensitivity).
    """
    d_ini, q = tasa.tasas(dias, lac, vcd, 0.0)
    _, L = regularize(dias, lac)
    Ls = smooth(L, tasa.SUAVIZADO)
    amplitud = np.nanmax(Ls) - np.nanmin(Ls)
    i0 = int(np.searchsorted(d_ini, dia_shift)) + 1  # first interval already in consumption
    for i in range(i0, len(q) - 1):
        if q[i] > 0 and q[i + 1] > 0:
            minimo = np.nanmin(Ls[i0:i + 1])
            if base == "minimo":
                if minimo <= 0 and subida_min > 0:
                    continue
                if (np.nanmax(Ls[i + 1:i + 3]) - minimo) / max(minimo, 1e-9) >= subida_min:
                    return float(d_ini[i])
            else:
                umbral = subida_min * amplitud
                suave = np.nanmax(Ls[i + 1:i + 3]) - minimo
                # on raw data: the maximum of the next 2 days against the raw minimum since the shift
                crudo = np.nanmax(L[i + 1:i + 3]) - np.nanmin(L[i0:i + 1])
                if suave >= umbral and crudo >= umbral:
                    return float(d_ini[i])
    return np.nan


def parte_a(raw, et):
    filas = []
    for cult, g in raw.sort_values("day").groupby("cult"):
        if cult not in et.index or et.loc[cult, "excluir"] or not et.loc[cult, "evento"]:
            continue
        g = g.dropna(subset=["[Lactate]", "VCD"])
        dias, lac, vcd = g["day"].to_numpy(), g["[Lactate]"].to_numpy(), g["VCD"].to_numpy()
        ds = et.loc[cult, "dia"]
        fila = {"cult": cult, "dia_shift": ds, "dias_observados_despues": dias.max() - ds}
        fila["reproduce_15"] = reproduccion(dias, lac, vcd, ds, 0.15)               # main
        fila["reproduce_15_rel_min"] = reproduccion(dias, lac, vcd, ds, 0.15, "minimo")  # earlier rule
        fila["reproduce_0"] = reproduccion(dias, lac, vcd, ds, 0.0, "minimo")       # no filter
        dr = fila["reproduce_15"]
        if np.isfinite(dr):
            # growth at that moment: VCD on the re-production day vs its previous maximum
            v = g.set_index("day")["VCD"]
            fila["vcd_relativa_al_max"] = v.loc[:dr].iloc[-1] / v.loc[:dr].max()
        filas.append(fila)
    return pd.DataFrame(filas).set_index("cult")


# ---------------------------------------------------------------- B
def evento_glutamina(pp, umbral):
    return (pp["glutamina"] <= umbral).astype(int)  # NaN -> 0 (not observed as depleted)


def oof_con_evento(pp, cols_base, pct, n_rep=5, con_evento=True):
    acum = np.zeros(len(pp))
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(pp, pp["y"], pp["cult"]):
            ptr, pte = pp.iloc[tr].copy(), pp.iloc[te].copy()
            cols = list(cols_base)
            if con_evento:
                umbral = np.nanpercentile(ptr["glutamina"], pct)  # training only
                ptr["gln_agotada"] = evento_glutamina(ptr, umbral)
                pte["gln_agotada"] = evento_glutamina(pte, umbral)
                cols.append("gln_agotada")
            m = c15.modelo_robusto().fit(ptr[cols], ptr["y"])
            acum[te] += m.predict_proba(pte[cols])[:, 1]
    return acum / n_rep


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")

    # ------------------------------------------------------------ A
    print("=== A. Reversibility of the shift ===")
    a = parte_a(raw, et)
    n = len(a)
    r15, r0 = a["reproduce_15"].notna(), a["reproduce_0"].notna()
    rrel = a["reproduce_15_rel_min"].notna()
    print(f"cultures with shift: {n}")
    print(f"produce lactate again (>=2 intervals, rise >=15% of the amplitude, confirmed in raw data): "
          f"{int(r15.sum())} ({r15.mean():.0%})")
    print(f"  sensitivity: earlier rule (15% of the minimum) {int(rrel.sum())}; no filter {int(r0.sum())}")
    largo = a["dias_observados_despues"] >= 8
    print(f"  with >= 8 days of follow-up after the shift: {int(r15[largo].sum())} of {int(largo.sum())} "
          f"({r15[largo].mean():.0%})")
    dif = (a.loc[r15, "reproduce_15"] - a.loc[r15, "dia_shift"])
    print("days between the shift and re-production:", dif.value_counts().sort_index().to_dict())
    print("VCD at that moment / its previous maximum (1 = still at the maximum; <1 = already declining): "
          f"median {a.loc[r15, 'vcd_relativa_al_max'].median():.2f}")
    print("days observed after the shift, with / without re-production (median):",
          a.loc[r15, "dias_observados_despues"].median(), "/", a.loc[~r15, "dias_observados_despues"].median())
    a.to_csv(TABLAS / "reversibilidad_shift.csv")

    # ------------------------------------------------------------ B
    print("\n=== B. Glutamine ===")
    q = raw["[Glutamine]"]
    print(f"missing: {q.isna().mean():.0%} of rows")
    print("median by day (rises with time => not the typical depletion pattern):")
    print(raw.groupby("day")["[Glutamine]"].median().round(3).loc[1:12].to_dict())
    pp = est.persona_periodo(raw_l, et, adelanto=1)
    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    m3 = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]
    m3_sin_gln = [c for c in m3 if c != "glutamina"]

    p_base = oof_con_evento(pp, m3, None, con_evento=False)
    auc_base = roc_auc_score(pp["y"], p_base)
    print(f"\nAUC M3 (glutamine level): {auc_base:.3f}")
    filas = []
    for pct in PERCENTILES:
        for nombre, cols in (("M3 + evento", m3), ("M3 sin nivel + evento", m3_sin_gln)):
            p = oof_con_evento(pp, cols, pct)
            ic_auc, ic_dif = c15.bootstrap_auc(pp, p_base, p)
            auc = roc_auc_score(pp["y"], p)
            filas.append({"percentil": pct, "modelo": nombre, "auc": auc, "dif_vs_M3": auc - auc_base,
                          "dif_ic_bajo": ic_dif[0], "dif_ic_alto": ic_dif[1]})
            print(f"  p{pct:<3d} {nombre:24s} AUC {auc:.3f}  difference {auc - auc_base:+.3f} "
                  f"(CI {ic_dif[0]:+.3f} to {ic_dif[1]:+.3f})")
    pd.DataFrame(filas).round(4).to_csv(TABLAS / "glutamina_evento_auc.csv", index=False)

    # temporal coincidence: first depletion day (p10 of the whole dataset; descriptive)
    umbral = np.nanpercentile(pp["glutamina"], 10)
    ev = et[(~et["excluir"]) & et["evento"]]
    primero = {}
    for cult, g in raw.sort_values("day").groupby("cult"):
        if cult in ev.index:
            s = g.set_index("day")["[Glutamine]"].ffill()
            d = s[s <= umbral]
            if not d.empty:
                primero[cult] = d.index.min()
    pr = pd.Series(primero)
    j = ev.loc[pr.index, "dia"]
    obs = np.mean(np.abs(j - pr) <= 1)
    rng = np.random.default_rng(SEED)
    nulo = np.array([np.mean(np.abs(j.to_numpy() - rng.permutation(pr.to_numpy())) <= 1) for _ in range(5000)])
    print(f"\ncultures that ever reach the glutamine p10: {len(pr)} of {len(ev)}")
    print(f"first depletion within ±1 day of the shift: {obs:.0%}; chance {nulo.mean():.0%}; "
          f"p = {(np.sum(nulo >= obs) + 1) / 5001:.3f}")
    print("depletion day minus shift day:", (pr - j).value_counts().sort_index().to_dict())
    pd.DataFrame({"primer_agotamiento": pr, "dia_shift": j}).to_csv(TABLAS / "glutamina_agotamiento_vs_shift.csv")


if __name__ == "__main__":
    main()
