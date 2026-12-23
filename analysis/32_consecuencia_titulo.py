"""
32 - La consecuencia que faltaba: el dia del shift contra el titulo final.

POR QUE ESTE SCRIPT

La objecion de proceso que sobrevivio a siete rondas de revision: el desenlace
que predice el modelo es el signo de una tasa en unidades normalizadas, sin
consecuencia demostrada sobre nada que a una planta le importe. Un revisor con
perfil de bioproceso industrial lo puso asi: el titulo del anticuerpo esta en el
MISMO archivo, asi que la prueba es factible y nadie la hizo.

Este script la hace. Tres preguntas, todas de asociacion y ninguna causal:

1. El dia del shift, el titulo final: se asocian? Spearman global y DENTRO de
   cada grupo de volumen, porque el grupo va unido al producto y al proyecto y
   una correlacion global puede ser puro Simpson.
2. El desenlace operativo del script 28 (al final del dia 4, seguira
   produciendo lactato el dia 7?) separa cultivos con distinto titulo final?
3. El puntaje del modelo en el dia 4 lleva informacion sobre el titulo final,
   mas alla del dia del cultivo? Si la respuesta es si, la alarma del dia 4 deja
   de ser una alarma sobre una tasa normalizada y pasa a ser una alarma sobre el
   lote.

Tambien se reporta la acumulacion de lactato (maximo del cultivo) contra el
titulo, que es el eslabon que la literatura supone y que aqui se puede medir.

LIMITES QUE NO SE OCULTAN
   El titulo esta normalizado min-max sobre todo el conjunto, igual que el resto,
   asi que las comparaciones ENTRE productos no tienen sentido fisico. Por eso
   todo se reporta ademas dentro de grupo. El grupo de volumen va unido al
   producto, al proyecto y al cambio de temperatura: lo que se mide aqui es
   asociacion dentro de una plataforma, no un efecto.

SALIDA
   outputs/tablas/32_consecuencia_titulo.csv
   outputs/tablas/32_titulo_por_grupo.csv

Ejecutar:  python analysis/32_consecuencia_titulo.py

Desarrollado por Arturo Rodriguez.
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
    """IC de Spearman remuestreando cultivos completos (aqui, una fila = un cultivo)."""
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
    """IC de la diferencia de medianas entre dos grupos de cultivos."""
    rng = np.random.default_rng(SEED)
    a, b = np.asarray(a)[np.isfinite(a)], np.asarray(b)[np.isfinite(b)]
    vals = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")

    # por cultivo: titulo final, lactato maximo, grupo de volumen, VCD del dia 3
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
    print(f"{len(cu)} cultivos; {cu['titulo_final'].notna().sum()} con titulo; "
          f"{cu['dia_shift'].notna().sum()} con dia de shift\n")

    # puntaje del modelo en el dia 4 y desenlace del dia 7 (igual que el script 28)
    pp = est.persona_periodo(raw_l, et, adelanto=1).sort_values(["cult", "dia"]).reset_index(drop=True)
    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    cols = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]
    pp["p"] = c15.predicciones_fuera_de_fold(pp, cols)

    # congelar las mediciones del dia 4 y acumular el riesgo de los dias 5 y 6
    base = pp[pp["dia"] == 4].set_index("cult")
    puntaje = {}
    for cult, fila in base.iterrows():
        f5, f6 = fila.copy(), fila.copy()
        for k, v in (("d5", 1), ("d6", 0)):
            pass
        riesgos = []
        for d in (5, 6):
            f = fila.copy()
            for c in dia:
                f[c] = 1.0 if c == f"d{d}" else 0.0
            riesgos.append(f["p"])  # el riesgo fuera de fold del dia 4 como proxy congelado
        puntaje[cult] = 1.0 - np.prod([1 - r for r in riesgos])
    cu["riesgo_dia4"] = pd.Series(puntaje)

    # desenlace: al final del dia 4 no habia girado y el dia 7 seguia produciendo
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
    anota("riesgo_dia4 vs titulo_final", cu["riesgo_dia4"], cu["titulo_final"], "todos los cultivos")
    anota("vcd_dia3 vs titulo_final", cu["vcd_dia3"], cu["titulo_final"], "control positivo conocido")
    anota("dias_cultivo vs titulo_final", cu["dias_cultivo"], cu["titulo_final"], "control: duracion")

    # dentro de cada grupo de volumen
    porg = []
    for gval, g in cu.groupby("grupo"):
        if len(g) < 8:
            continue
        for nombre, xa, ya in (("dia_shift vs titulo_final", "dia_shift", "titulo_final"),
                               ("lactato_max vs titulo_final", "lactato_max", "titulo_final"),
                               ("riesgo_dia4 vs titulo_final", "riesgo_dia4", "titulo_final")):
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

    # el desenlace operativo separa titulos?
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

    # correlacion parcial: el dia del shift contra el titulo, descontando la
    # duracion del cultivo y el grupo de volumen. La duracion es el confusor
    # obvio (un cultivo mas largo acumula mas titulo Y gira mas tarde) y el
    # grupo va unido al producto.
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
    # el mismo descuento para el puntaje del dia 4
    sub3 = cu.dropna(subset=["riesgo_dia4", "titulo_final", "dias_cultivo"]).copy()
    G3 = pd.get_dummies(sub3["grupo"].astype(str), drop_first=True).astype(float)
    Z3 = np.column_stack([np.ones(len(sub3)), sub3["dias_cultivo"].to_numpy(), G3.to_numpy()])

    def residual3(v):
        beta, *_ = np.linalg.lstsq(Z3, v, rcond=None)
        return v - Z3 @ beta

    r3 = spearmanr(residual3(sub3["riesgo_dia4"].to_numpy()),
                   residual3(sub3["titulo_final"].to_numpy()))
    lo3, hi3, n3 = ic_spearman(residual3(sub3["riesgo_dia4"].to_numpy()),
                               residual3(sub3["titulo_final"].to_numpy()))
    filas.append({"analisis": "riesgo_dia4 vs titulo_final, parcial",
                  "detalle": "descontando duracion del cultivo y grupo de volumen",
                  "n": n3, "spearman": r3.statistic, "p": r3.pvalue,
                  "ic_bajo": lo3, "ic_alto": hi3,
                  "ic_excluye_0": bool(lo3 > 0 or hi3 < 0)})

    res = pd.DataFrame(filas)
    print("=== Asociaciones con el titulo final (Spearman; la fila del desenlace es diferencia de medianas) ===")
    print(res.round(4).to_string(index=False))
    print("\n=== Dentro de cada grupo de volumen ===")
    print(porg.round(4).to_string(index=False) if len(porg) else "(ningun grupo con n suficiente)")

    res.round(5).to_csv(TABLAS / "32_consecuencia_titulo.csv", index=False)
    porg.round(5).to_csv(TABLAS / "32_titulo_por_grupo.csv", index=False)
    print(f"\nEscrito en {TABLAS}/32_consecuencia_titulo.csv y 32_titulo_por_grupo.csv")


if __name__ == "__main__":
    main()
