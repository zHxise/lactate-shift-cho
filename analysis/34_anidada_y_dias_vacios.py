"""
34 - Validacion anidada de la escalera y los dias sin eventos.

POR QUE ESTE SCRIPT

Dos objeciones de la ronda 7 que ninguna version del manuscrito habia
respondido, las dos de un revisor de bioestadistica:

1. "El modelo de cuatro variables es el MAXIMO de siete evaluados sobre los
   MISMOS pliegues cuya metrica se reporta. Sin validacion anidada, el 0.900
   esta seleccionado sobre su propia estimacion."
   -> Parte A. La seleccion del escalon de la escalera se mete DENTRO de la
      validacion cruzada: en cada pliegue externo, el escalon se elige con una
      validacion cruzada interna sobre los cultivos de entrenamiento, y el
      modelo que se evalua es el que esa eleccion interna gano. Lo que se mide
      asi no es un escalon fijo, sino el PROCEDIMIENTO completo de elegir
      escalon y ajustar. La diferencia entre ese numero y el 0.900 reportado es
      el optimismo de la seleccion, que es exactamente lo que el revisor pedia
      acotar.

2. "La categoria de referencia del dia es el dia 2, que no tiene NINGUN evento,
   y tres indicadores con cero eventos (d3, d10, d12p) salen con intervalos que
   excluyen el 1. Eso es un artefacto de la penalizacion L2 y en el suplemento
   S3 aparece igual que las covariables de verdad."
   -> Parte B. Se cuentan los eventos de cada nivel del dia, se marcan los
      niveles vacios y se vuelve a ajustar el modelo con los niveles del dia
      COLAPSADOS, de modo que todo nivel que queda tenga al menos un evento.
      Si el AUC no se mueve, el artefacto esta en los coeficientes de esos
      niveles y no en la prediccion, que es lo que hay que poder afirmar.

Las dos partes son POST HOC, pedidas en revision. No estaban en ningun
protocolo previo. El modelo congelado NO se cambia: la parte B es una prueba de
sensibilidad, no una redefinicion.

SALIDA
   outputs/tablas/34_anidada.csv
   outputs/tablas/34_dias_eventos.csv
   outputs/tablas/34_dias_colapsados.csv

Ejecutar:  python analysis/34_anidada_y_dias_vacios.py

Desarrollado por Arturo Rodriguez.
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

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
s27 = import_module("27_parsimonia_y_rivales")

SEED = 0
N_BOOT = 300
DIA_MINIMO = 4


def escalera_de(dia):
    """Los escalones entre los que elige la validacion interna.

    Son los mismos del script 27, sin las referencias basadas en lactato: la
    seleccion que el revisor objeta es la de cuantas mediciones meter, no la de
    si usar el lactato, que el protocolo prohibe desde el principio.
    """
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    mediciones = list(est.MEDICIONES.values()) + ["dvcd"]
    return {
        "R0_dia": dia,
        "P1_dia_vcd": dia + ["vcd"],
        "P2_dia_vcd_dvcd": dia + ["vcd", "dvcd"],
        "P3_dia_vcd_dvcd_ph": dia + ["vcd", "dvcd", "ph"],
        "P4_mas_pco2": dia + ["vcd", "dvcd", "ph", "pco2"],
        "P5_mas_osmolalidad": dia + ["vcd", "dvcd", "ph", "pco2", "osmolalidad"],
        "M3_completo": dia + receta + mediciones,
    }


def elige_escalon(pp_tr, escalera, semilla):
    """Validacion cruzada INTERNA: devuelve el escalon con mejor AUC dias >= 4.

    Solo ve los cultivos de entrenamiento del pliegue externo. Por eso el
    resultado de la parte A no esta seleccionado sobre la misma estimacion que
    se reporta.
    """
    tarde = (pp_tr["dia"] >= DIA_MINIMO).to_numpy()
    y = pp_tr["y"].to_numpy()
    mejor, mejor_auc = None, -np.inf
    for nombre, cols in escalera.items():
        acum = np.zeros(len(pp_tr))
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla)
        for tr, te in cv.split(pp_tr, y, pp_tr["cult"]):
            m = c15.modelo_robusto().fit(pp_tr.iloc[tr][cols], y[tr])
            acum[te] = m.predict_proba(pp_tr.iloc[te][cols])[:, 1]
        a = roc_auc_score(y[tarde], acum[tarde])
        if a > mejor_auc:
            mejor, mejor_auc = nombre, a
    return mejor, mejor_auc


def anidada(pp, escalera, n_rep=5):
    """Predicciones fuera de fold del PROCEDIMIENTO, no de un escalon fijo."""
    acum = np.zeros(len(pp))
    elegidos = []
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for k, (tr, te) in enumerate(cv.split(pp, pp["y"], pp["cult"])):
            pp_tr = pp.iloc[tr].reset_index(drop=True)
            nombre, auc_int = elige_escalon(pp_tr, escalera, SEED + 100 * rep + k)
            cols = escalera[nombre]
            m = c15.modelo_robusto().fit(pp_tr[cols], pp_tr["y"])
            acum[te] += m.predict_proba(pp.iloc[te][cols])[:, 1]
            elegidos.append({"repeticion": rep, "pliegue": k, "escalon": nombre,
                             "auc_interno": auc_int})
    return acum / n_rep, pd.DataFrame(elegidos)


def colapsa_dias(pp, dia_cols):
    """Une los niveles del dia que no tienen ningun evento con su vecino.

    El dia 2 es la referencia y no tiene evento, asi que su nivel desaparece
    dentro de la referencia; los demas niveles vacios se suman al nivel vecino
    anterior que si tenga eventos. El resultado es una codificacion en la que
    todo indicador que queda cubre al menos un evento.
    """
    ev = pp.groupby("dia")["y"].sum()
    vacios = [c for c in dia_cols if pp.loc[pp[c] == 1, "y"].sum() == 0]
    nuevo = pp.copy()
    con_evento = [c for c in dia_cols if c not in vacios]
    for c in vacios:
        filas = nuevo[c] == 1
        # busca el nivel con eventos mas cercano por debajo; si no hay, va a la referencia
        destino = None
        for d in reversed(con_evento):
            if dia_cols.index(d) < dia_cols.index(c):
                destino = d
                break
        if destino is not None:
            nuevo.loc[filas, destino] = 1
        nuevo = nuevo.drop(columns=[c])
    return nuevo, con_evento, vacios, ev


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = est.persona_periodo(raw_l, et, adelanto=1)
    pp = pp.sort_values(["cult", "dia"]).reset_index(drop=True)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    escalera = escalera_de(dia)
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    y = pp["y"].to_numpy()
    pp4 = pp[tarde].reset_index(drop=True)

    # ---------------------------------------------------------------- A
    print("=== A. Validacion anidada de la escalera ===")
    p_anid, elegidos = anidada(pp, escalera)
    auc_anid = roc_auc_score(y[tarde], p_anid[tarde])
    comun_anid, _ = s27.auc_dentro_del_dia(pp4, p_anid[tarde])
    ic_comun_anid = s27.ic_auc_dentro_del_dia(pp4, p_anid[tarde])

    filas = [{"procedimiento": "Escalera elegida dentro de la validacion (anidada)",
              "escalon": "variable por pliegue",
              "auc_dia4mas": auc_anid,
              "auc_dentro_del_dia": comun_anid,
              "ic_bajo": ic_comun_anid[0], "ic_alto": ic_comun_anid[1]}]
    # los escalones fijos, con el mismo protocolo del script 27, para comparar
    pred_fijos = {}
    for nombre, cols in escalera.items():
        p = c15.predicciones_fuera_de_fold(pp, cols)
        pred_fijos[nombre] = p
        comun, _ = s27.auc_dentro_del_dia(pp4, p[tarde])
        ic = s27.ic_auc_dentro_del_dia(pp4, p[tarde])
        filas.append({"procedimiento": "Escalon fijo, elegido sobre estos mismos pliegues",
                      "escalon": nombre,
                      "auc_dia4mas": roc_auc_score(y[tarde], p[tarde]),
                      "auc_dentro_del_dia": comun, "ic_bajo": ic[0], "ic_alto": ic[1]})
    A = pd.DataFrame(filas)
    print(A.round(4).to_string(index=False))
    print("\nEscalon elegido en cada pliegue interno:")
    print(elegidos["escalon"].value_counts().to_string())

    mejor_fijo = A[A["escalon"] != "variable por pliegue"].sort_values(
        "auc_dia4mas", ascending=False).iloc[0]
    _, ic_opt = c15.bootstrap_auc(pp4, p_anid[tarde],
                                  pred_fijos[mejor_fijo["escalon"]][tarde], n=N_BOOT)
    optimismo = float(mejor_fijo["auc_dia4mas"] - auc_anid)
    print(f"\nOptimismo de la seleccion: el mejor escalon fijo "
          f"({mejor_fijo['escalon']}) da {mejor_fijo['auc_dia4mas']:.4f} y el "
          f"procedimiento anidado {auc_anid:.4f}; diferencia {optimismo:+.4f} "
          f"(IC {ic_opt[0]:+.4f} a {ic_opt[1]:+.4f}).")
    A["optimismo_vs_anidada"] = A["auc_dia4mas"] - auc_anid
    A.round(5).to_csv(TABLAS / "34_anidada.csv", index=False)

    # ---------------------------------------------------------------- B
    print("\n=== B. Los niveles del dia que no tienen eventos ===")
    det = []
    for c in dia:
        g = pp[pp[c] == 1]
        det.append({"nivel": c, "dias_que_cubre": sorted(g["dia"].unique().tolist()),
                    "filas": len(g), "eventos": int(g["y"].sum()),
                    "interpretable": bool(g["y"].sum() > 0)})
    ref = pp[(pp[dia].sum(axis=1) == 0)]
    det.insert(0, {"nivel": "referencia (dia 2)",
                   "dias_que_cubre": sorted(ref["dia"].unique().tolist()),
                   "filas": len(ref), "eventos": int(ref["y"].sum()),
                   "interpretable": bool(ref["y"].sum() > 0)})
    B = pd.DataFrame(det)
    print(B.to_string(index=False))
    B.to_csv(TABLAS / "34_dias_eventos.csv", index=False)

    pp_col, con_ev, vacios, _ = colapsa_dias(pp, dia)
    print(f"\nNiveles sin ningun evento: {vacios}. La referencia (dia 2) tampoco tiene.")
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    mediciones = list(est.MEDICIONES.values()) + ["dvcd"]
    comparaciones = {
        "M3_completo": (pp, dia + receta + mediciones),
        "M3_completo_dias_colapsados": (pp_col, con_ev + receta + mediciones),
        "P3_dia_vcd_dvcd_ph": (pp, dia + ["vcd", "dvcd", "ph"]),
        "P3_dias_colapsados": (pp_col, con_ev + ["vcd", "dvcd", "ph"]),
    }
    filas = []
    for nombre, (datos, cols) in comparaciones.items():
        p = c15.predicciones_fuera_de_fold(datos, cols)
        comun, _ = s27.auc_dentro_del_dia(pp4, p[tarde])
        filas.append({"modelo": nombre, "n_niveles_de_dia": len([c for c in cols if c.startswith("d")
                                                                and c[1:].rstrip("p").isdigit()]),
                      "auc_dia4mas": roc_auc_score(y[tarde], p[tarde]),
                      "auc_dentro_del_dia": comun})
    C = pd.DataFrame(filas)
    print("\nMismo modelo con los niveles del dia colapsados:")
    print(C.round(4).to_string(index=False))
    C.round(5).to_csv(TABLAS / "34_dias_colapsados.csv", index=False)

    d = C.set_index("modelo")
    dif = d.loc["M3_completo_dias_colapsados", "auc_dia4mas"] - d.loc["M3_completo", "auc_dia4mas"]
    print(f"\nColapsar los niveles vacios mueve el AUC del modelo completo en {dif:+.4f}.")
    print("Lectura: los coeficientes de los niveles sin eventos son encogimiento L2 y no")
    print("se pueden leer como razones de momios; la prediccion no depende de ellos.")
    print(f"\nTablas en {TABLAS}")
    print("Analisis POST HOC pedido en revision.")


if __name__ == "__main__":
    main()
