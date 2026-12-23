"""
26 - El rival que conoce la receta de temperatura (la amenaza de Zalai).

POR QUE ESTE SCRIPT

La seccion 3.5 del manuscrito declara una amenaza y no la evalua. Zalai et al.
(2015) mostraron que el momento del shift se puede mover eligiendo cuando se
hacen los cambios de pH y de temperatura. Si en esta plataforma la receta fija
en buena medida el momento, entonces el rival correcto del modelo de riesgo no
es "el dia del cultivo" sino "el dia del cultivo mas los dias que faltan para
el cambio programado de temperatura". El propio manuscrito lo llama "the most
serious threat to the interpretation of the model".

Este script lo evalua con el mismo protocolo del script 15, de modo que la
comparacion es la misma que la del resultado principal:

  R0  dia solo                      (el rival publicado)
  R1  dia + receta de temperatura   (el rival de Zalai, nuevo aqui)
  M3  modelo completo               (dia + receta + mediciones del dia)

La variable de la receta es la distancia en dias al cambio programado:
dias_al_cambio = dia_del_cambio - dia (positiva antes del cambio, 0 el dia del
cambio, negativa despues), mas un indicador de si el cultivo tiene cambio. Para
los cultivos sin cambio la distancia se pone en un valor centinela y el
indicador la apaga. Se entra como categorias (<=-3, -2, -1, 0, +1, +2, >=+3)
para no imponer forma funcional, igual que se hace con el dia del cultivo.

Esto es un analisis POST HOC pedido en revision: no estaba en ningun protocolo
previo. Se reporta como tal.

LECTURA

- Si M3 sigue ganandole a R1 por un margen con IC que excluye 0, la amenaza de
  Zalai queda acotada: las mediciones del cultivo aportan por encima de la
  receta, y no solo por encima del calendario.
- Si R1 alcanza a M3, entonces lo que el modelo "descubre" es en buena parte la
  receta, y hay que decirlo en el abstract.
- La comparacion R1 contra R0 dice cuanto de la informacion del modelo esta ya
  en la receta.

SALIDA
   outputs/tablas/26_rival_receta.csv

Requiere: el dataset, etiquetas_evento_tasa.csv (script 11) y
receta_temperatura.csv (script 09).

Ejecutar:  python analysis/26_rival_receta.py

Desarrollado por Arturo Rodriguez.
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
N_BOOT = 300
DIA_MINIMO = 4
# categorias de la distancia al cambio programado de temperatura
BINS = [("tm3", lambda d: d <= -3), ("tm2", lambda d: d == -2), ("tm1", lambda d: d == -1),
        ("t0", lambda d: d == 0), ("tp1", lambda d: d == 1), ("tp2", lambda d: d == 2),
        ("tp3", lambda d: d >= 3)]


def variables_receta(pp: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
    """Distancia en dias al cambio programado de temperatura, como categorias.

    dias_al_cambio = dia_del_cambio - dia del cultivo. Positiva antes del
    cambio. Los cultivos sin cambio (o sin dato de temperatura) tienen todas
    las categorias en 0 y el indicador 'tiene_cambio' en 0, asi que el modelo
    les asigna el riesgo basal del dia.
    """
    pp = pp.copy()
    dia_cambio = rec["tshift_day"].reindex(pp["cult"]).to_numpy()
    tiene = ~np.isnan(dia_cambio)
    d = dia_cambio - pp["dia"].to_numpy()
    pp["tiene_cambio"] = tiene.astype(int)
    for nombre, regla in BINS:
        pp[nombre] = np.where(tiene, regla(np.nan_to_num(d, nan=99)), False).astype(int)
    return pp


def evaluar(pp: pd.DataFrame, cols: dict) -> pd.DataFrame:
    """AUC fuera de fold de cada conjunto de variables, en todas las filas y en dias >= 4."""
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    y = pp["y"].to_numpy()
    pred = {k: c15.predicciones_fuera_de_fold(pp, v) for k, v in cols.items()}
    pp4 = pp[tarde].reset_index(drop=True)
    filas = []
    for k, p in pred.items():
        filas.append({"modelo": k, "n_variables": len(cols[k]),
                      "auc_todas": roc_auc_score(y, p),
                      "auc_dia4mas": roc_auc_score(y[tarde], p[tarde])})
    res = pd.DataFrame(filas).set_index("modelo")

    # diferencias pareadas con IC por bootstrap de cultivos, en dias >= 4
    comparaciones = [("R1_receta", "R0_dia"), ("M3_completo", "R0_dia"), ("M3_completo", "R1_receta")]
    difs = []
    for a, b in comparaciones:
        _, ic = c15.bootstrap_auc(pp4, pred[b][tarde], pred[a][tarde], n=N_BOOT)
        difs.append({"comparacion": f"{a} - {b}",
                     "dif_auc_dia4mas": res.loc[a, "auc_dia4mas"] - res.loc[b, "auc_dia4mas"],
                     "ic_bajo": ic[0], "ic_alto": ic[1],
                     "ic_excluye_0": bool(ic[0] > 0 or ic[1] < 0)})
    return res.reset_index(), pd.DataFrame(difs)


def main() -> None:
    raw = cargar("Raw Data")
    for archivo in ("etiquetas_evento_tasa.csv", "receta_temperatura.csv"):
        if not (TABLAS / archivo).exists():
            raise FileNotFoundError(
                f"No esta {TABLAS / archivo}.\n"
                "Corre antes: python analysis/09_receta_temperatura.py y 11_definicion_final.py")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    rec = pd.read_csv(TABLAS / "receta_temperatura.csv", index_col="cult")

    pp = est.persona_periodo(raw_l, et, adelanto=1)
    pp = variables_receta(pp, rec)
    con_cambio = int(pp.groupby("cult")["tiene_cambio"].max().sum())
    print(f"{len(pp)} filas, {pp['cult'].nunique()} cultivos, {int(pp['y'].sum())} eventos; "
          f"{con_cambio} cultivos con cambio de temperatura programado")

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta_T = ["tiene_cambio"] + [n for n, _ in BINS]
    mediciones = list(est.MEDICIONES.values()) + ["dvcd"]
    cols = {
        "R0_dia": dia,
        "R1_receta": dia + receta_T,
        "M3_completo": dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + mediciones,
        "M3_mas_receta": dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + mediciones + receta_T,
    }
    res, difs = evaluar(pp, cols)
    print("\n=== AUC fuera de fold (5 particiones agrupadas por cultivo x 5 repeticiones) ===")
    print(res.round(4).to_string(index=False))
    print(f"\n=== Diferencias en dias >= {DIA_MINIMO} (IC 95% por bootstrap de cultivos) ===")
    print(difs.round(4).to_string(index=False))

    salida = res.merge(difs.assign(modelo=difs["comparacion"].str.split(" - ").str[0]),
                       on="modelo", how="outer")
    salida.round(5).to_csv(TABLAS / "26_rival_receta.csv", index=False)

    d_m3_r1 = difs.set_index("comparacion").loc["M3_completo - R1_receta"]
    print("\nLectura:")
    if d_m3_r1["ic_excluye_0"] and d_m3_r1["dif_auc_dia4mas"] > 0:
        print("  El modelo completo le gana al rival que conoce la receta: las mediciones del")
        print("  cultivo aportan por encima del calendario Y de la receta de temperatura.")
    else:
        print("  El rival que conoce la receta ALCANZA al modelo completo: buena parte de lo que")
        print("  el modelo detecta ya esta en la receta. Hay que decirlo en el resumen.")
    print(f"\nTabla en {TABLAS / '26_rival_receta.csv'}")
    print("Analisis POST HOC pedido en revision; no estaba en ningun protocolo previo.")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
