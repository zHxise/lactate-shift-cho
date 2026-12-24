"""32 - The missing consequence: the shift day against the final titre.

WHY THIS SCRIPT

The process objection that remained open: the outcome the model predicts is the
sign of a rate in normalized units, without a demonstrated consequence on
anything a plant cares about. Seen from the industrial bioprocess: the antibody
titre is in the SAME file, so the test is feasible and nobody did it.

This script does it. Three questions, all of association and none causal:

1. Shift day and final titre: are they associated? Global Spearman and WITHIN
   each volume group, because the group goes together with the product and the
   project and a global correlation may be pure Simpson.
2. Does the operational outcome of script 28 (at the end of day 4, will it still
   produce lactate on day 7?) separate cultures with different final titre?
3. Does the model score on day 4 carry information about the final titre, beyond
   the culture day? If the answer is yes, the day-4 alarm stops being an alarm on
   a normalized rate and becomes an alarm on the batch.

Lactate accumulation (maximum of the culture) against titre is also reported,
which is the link the literature assumes and which can be measured here.

LIMITS THAT ARE NOT HIDDEN
   Titre is min-max normalized over the whole set, like the rest, so comparisons
   BETWEEN products have no physical meaning. That is why everything is also
   reported within group. The volume group goes together with product, project
   and temperature change: what is measured here is association within a
   platform, not an effect.

OUTPUT
   outputs/tablas/32_consecuencia_titulo.csv
   outputs/tablas/32_titulo_por_grupo.csv

Run:  python analysis/32_consecuencia_titulo.py

Developed by Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")

SEED = 0
N_BOOT = 2000


def ic_spearman(x, y, n=N_BOOT):
    """Spearman CI resampling whole cultures (here, one row = one culture)."""
    rng = np.random.default_rng(SEED)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[m], np.asarray(y)[m]
    if len(x) < 6:
        return np.nan, np.nan, len(x)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) < 3 or len(np.unique(y[i])) < 3:
            continue
        vals.append(spearmanr(x[i], y[i]).statistic)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(x)


def ic_diferencia_medianas(a, b, n=N_BOOT):
    """CI of the difference of medians between two groups of cultures."""
    rng = np.random.default_rng(SEED)
    a, b = np.asarray(a)[np.isfinite(a)], np.asarray(b)[np.isfinite(b)]
    vals = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")

    # per culture: final titre, maximum lactate, volume group, day-3 VCD
    por_cult = []
    for cult, g in raw_l.sort_values("day").groupby("cult"):
        if cult not in et.index or et.loc[cult, "excluir"]:
            continue
        mab = g["[mAb]"].dropna()
        vcd3 = g.loc[g["day"] == 3, "VCD"]
        por_cult.append({
            "cult": cult,
            "titulo_final": float(mab.iloc[-1]) if len(mab) else np.nan,
            "dia_titulo_final": int(g.loc[mab.index[-1], "day"]) if len(mab) else -1,
            "lactato_max": float(g["[Lactate]"].max()),
            "grupo": float(g["Culture Volume"].max()),
            "vcd_dia3": float(vcd3.iloc[0]) if len(vcd3) else np.nan,
            "dias_cultivo": int(g["day"].max()),
            "dia_shift": float(et.loc[cult, "dia"]) if bool(et.loc[cult, "evento"]) else np.nan,
        })
    cu = pd.DataFrame(por_cult).set_index("cult")
    print(f"{len(cu)} cultures; {cu['titulo_final'].notna().sum()} with titre; "
          f"{cu['dia_shift'].notna().sum()} with shift day\n")

    # Day-4 score: that of script 28 is READ (P of still producing on day 7, with
    # the day-4 measurements frozen, out of fold, 89 eligible). Before, it was rebuilt
    # here and came out wrong: the loop changed the day indicators but read again the
    # already computed day-4 probability, that is 1-(1-h4)^2, which is the risk of
    # SHIFTING and over 101 cultures.
    p28 = pd.read_csv(TABLAS / "28_puntaje_por_cultivo.csv", index_col="cult")
    cu["puntaje_dia4"] = p28["p_sigue_produciendo_dia7"]

    # outcome: at the end of day 4 it had not shifted and on day 7 it was still producing
    sin_girar_d4 = cu.index[(cu["dia_shift"].isna()) | (cu["dia_shift"] > 4)]
    cu["aun_produce_d7"] = np.nan
    for cult in sin_girar_d4:
        ds = cu.loc[cult, "dia_shift"]
        cu.loc[cult, "aun_produce_d7"] = 1.0 if (np.isnan(ds) or ds >= 7) else 0.0

    filas = []

    def anota(nombre, x, y, detalle=""):
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 6:
            return
        r = spearmanr(np.asarray(x)[m], np.asarray(y)[m])
        lo, hi, n = ic_spearman(x, y)
        filas.append({"analisis": nombre, "detalle": detalle, "n": n,
                      "spearman": r.statistic, "p": r.pvalue,
                      "ic_bajo": lo, "ic_alto": hi,
                      "ic_excluye_0": bool(lo > 0 or hi < 0)})

    anota("dia_shift vs titulo_final", cu["dia_shift"], cu["titulo_final"], "todos los cultivos")
    anota("lactato_max vs titulo_final", cu["lactato_max"], cu["titulo_final"], "todos los cultivos")
    anota("dia_shift vs lactato_max", cu["dia_shift"], cu["lactato_max"], "todos los cultivos")
    anota("puntaje_dia4 vs titulo_final", cu["puntaje_dia4"], cu["titulo_final"],
          "89 cultivos elegibles del script 28")
    anota("vcd_dia3 vs titulo_final", cu["vcd_dia3"], cu["titulo_final"], "control positivo conocido")
    anota("dias_cultivo vs titulo_final", cu["dias_cultivo"], cu["titulo_final"], "control: duracion")

    # within each volume group
    porg = []
    for gval, g in cu.groupby("grupo"):
        if len(g) < 8:
            continue
        for nombre, xa, ya in (("dia_shift vs titulo_final", "dia_shift", "titulo_final"),
                               ("lactato_max vs titulo_final", "lactato_max", "titulo_final"),
                               ("puntaje_dia4 vs titulo_final", "puntaje_dia4", "titulo_final")):
            x, y = g[xa].to_numpy(), g[ya].to_numpy()
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 8:
                continue
            r = spearmanr(x[m], y[m])
            lo, hi, n = ic_spearman(x, y)
            porg.append({"grupo": gval, "cultivos": len(g), "analisis": nombre, "n": n,
                         "spearman": r.statistic, "p": r.pvalue, "ic_bajo": lo, "ic_alto": hi,
                         "ic_excluye_0": bool(lo > 0 or hi < 0)})
    porg = pd.DataFrame(porg)

    # does the operational outcome separate titres?
    sub = cu.dropna(subset=["aun_produce_d7", "titulo_final"])
    a = sub.loc[sub["aun_produce_d7"] == 1, "titulo_final"].to_numpy()
    b = sub.loc[sub["aun_produce_d7"] == 0, "titulo_final"].to_numpy()
    if len(a) >= 5 and len(b) >= 5:
        u = mannwhitneyu(a, b)
        lo, hi = ic_diferencia_medianas(a, b)
        filas.append({"analisis": "titulo_final por desenlace del dia 7",
                      "detalle": f"aun produce (n={len(a)}) menos ya giro (n={len(b)}); "
                                 f"medianas {np.median(a):.4f} y {np.median(b):.4f}",
                      "n": len(sub), "spearman": float(np.median(a) - np.median(b)),
                      "p": float(u.pvalue), "ic_bajo": lo, "ic_alto": hi,
                      "ic_excluye_0": bool(lo > 0 or hi < 0)})

    # partial correlation: shift day against titre, discounting culture duration and
    # volume group. Duration is the obvious confounder (a longer culture accumulates
    # more titre AND shifts later) and the group goes together with the product.
    sub2 = cu.dropna(subset=["dia_shift", "titulo_final", "dias_cultivo"]).copy()
    G = pd.get_dummies(sub2["grupo"].astype(str), drop_first=True).astype(float)
    Z = np.column_stack([np.ones(len(sub2)), sub2["dias_cultivo"].to_numpy(), G.to_numpy()])

    def residual(v):
        beta, *_ = np.linalg.lstsq(Z, v, rcond=None)
        return v - Z @ beta

    rx = residual(sub2["dia_shift"].to_numpy())
    ry = residual(sub2["titulo_final"].to_numpy())
    rp = spearmanr(rx, ry)
    lo, hi, n = ic_spearman(rx, ry)
    filas.append({"analisis": "dia_shift vs titulo_final, parcial",
                  "detalle": "descontando duracion del cultivo y grupo de volumen",
                  "n": n, "spearman": rp.statistic, "p": rp.pvalue,
                  "ic_bajo": lo, "ic_alto": hi,
                  "ic_excluye_0": bool(lo > 0 or hi < 0)})

    rz = residual(sub2["dias_cultivo"].to_numpy() * 0 + sub2["dias_cultivo"].to_numpy())
    # the same discount for the day-4 score
    sub3 = cu.dropna(subset=["puntaje_dia4", "titulo_final", "dias_cultivo"]).copy()
    G3 = pd.get_dummies(sub3["grupo"].astype(str), drop_first=True).astype(float)
    Z3 = np.column_stack([np.ones(len(sub3)), sub3["dias_cultivo"].to_numpy(), G3.to_numpy()])

    def residual3(v):
        beta, *_ = np.linalg.lstsq(Z3, v, rcond=None)
        return v - Z3 @ beta

    r3 = spearmanr(residual3(sub3["puntaje_dia4"].to_numpy()),
                   residual3(sub3["titulo_final"].to_numpy()))
    lo3, hi3, n3 = ic_spearman(residual3(sub3["puntaje_dia4"].to_numpy()),
                               residual3(sub3["titulo_final"].to_numpy()))
    filas.append({"analisis": "puntaje_dia4 vs titulo_final, parcial",
                  "detalle": "descontando duracion del cultivo y grupo de volumen",
                  "n": n3, "spearman": r3.statistic, "p": r3.pvalue,
                  "ic_bajo": lo3, "ic_alto": hi3,
                  "ic_excluye_0": bool(lo3 > 0 or hi3 < 0)})

    res = pd.DataFrame(filas)
    print("=== Associations with the final titre (Spearman; the outcome row is a difference of medians) ===")
    print(res.round(4).to_string(index=False))
    print("\n=== Within each volume group ===")
    print(porg.round(4).to_string(index=False) if len(porg) else "(no group with enough n)")

    res.round(5).to_csv(TABLAS / "32_consecuencia_titulo.csv", index=False)
    porg.round(5).to_csv(TABLAS / "32_titulo_por_grupo.csv", index=False)
    print(f"\nWritten to {TABLAS}/32_consecuencia_titulo.csv and 32_titulo_por_grupo.csv")


if __name__ == "__main__":
    main()
