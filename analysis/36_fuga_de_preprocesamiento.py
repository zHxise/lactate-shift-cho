"""
36 - Cuanto cambia mover el preprocesamiento dentro de los pliegues.

POR QUE ESTE SCRIPT

Un revisor de la ronda 8 puso la objecion mas incomoda de todas, porque apunta
a la tesis misma del trabajo:

  "El preprocesamiento se ajusta sobre todo el conjunto. Min-max en la fuente,
   escalado por rango intercuartilico sobre el conjunto completo, enmascarado de
   gases sobre el conjunto completo, y la ventana cinetica definida por el
   maximo de VCD de la serie entera de cada cultivo. Un articulo cuya tesis es
   que las comparaciones de este campo se inflan por como se valida no puede
   dejar tres pasos de preprocesamiento fuera de los pliegues."

Hay que separar lo que es cierto de lo que no, y medirlo en vez de discutirlo.

LO QUE RESULTA SER FALSO
   El escalado por rango intercuartilico y la imputacion por mediana NO estan
   fuera de los pliegues. Viven dentro de modelo_robusto(), que es un Pipeline
   de scikit-learn, y ese Pipeline se ajusta con pp.iloc[tr] en cada pliegue
   (script 15, predicciones_fuera_de_fold). Es decir, ya se estimaban solo con
   los cultivos de entrenamiento. La parte A lo comprueba contra una version
   deliberadamente transductiva, que es la que el revisor creia que estaba.

LO QUE RESULTA SER CIERTO
   1. El enmascarado de gases calcula las cercas de 3 IQR del pH con TODO el
      conjunto. No usa la etiqueta, pero usa filas de prueba. La parte B lo mete
      dentro del pliegue: las cercas se estiman solo con los cultivos de
      entrenamiento y se aplican a los de prueba.
   2. La ventana cinetica termina el primer dia en que la VCD cae por debajo del
      85% del maximo visto HASTA HOY (script 17, CORTE_VCD = 0.85, cummax). La
      revision supuso que usaba el maximo de la serie completa y no es asi. La
      parte C compara las dos definiciones; el script 40 lo comprueba contra las
      Tablas 6 y 7.
   3. La normalizacion min-max de la fuente se calculo sobre los 106 cultivos y
      no tiene arreglo posible: el dataset llega asi. Se declara y punto.

SALIDA
   outputs/tablas/36_fuga_preprocesamiento.csv

Ejecutar:  python analysis/36_fuga_de_preprocesamiento.py

Desarrollado por Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
s27 = import_module("27_parsimonia_y_rivales")

SEED = 0
DIA_MINIMO = 4
GASES = ["pH", "pCO2", "pO2"]
CEROS = ["pCO2", "pO2"]


def qc_gases_con_cercas(raw, q1, q3):
    """El mismo control de calidad, pero con cercas dadas desde fuera.

    Asi se puede estimar las cercas con los cultivos de entrenamiento y
    aplicarlas a los de prueba, que es lo que pedia el revisor.
    """
    raw = raw.copy()
    iqr = q3 - q1
    malas = (raw["pH"] < q1 - 3 * iqr) | (raw["pH"] > q3 + 3 * iqr)
    raw.loc[malas, GASES] = np.nan
    for g in CEROS:
        raw.loc[raw[g] == 0, g] = np.nan
    return raw, int(malas.sum())


def predicciones_transductivas(pp, cols, n_rep=5):
    """Lo que el revisor creia que hacia el protocolo: escalar e imputar con TODO.

    Se ajustan el imputador y el escalador una sola vez, con el conjunto entero,
    y solo la regresion se reajusta dentro de cada pliegue. Sirve para medir
    cuanto habria inflado la cifra esa fuga, si existiera.
    """
    imp = SimpleImputer(strategy="median").fit(pp[cols])
    esc = RobustScaler().fit(imp.transform(pp[cols]))
    X = esc.transform(imp.transform(pp[cols]))
    acum = np.zeros(len(pp))
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(pp, pp["y"], pp["cult"]):
            m = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], pp.iloc[tr]["y"])
            acum[te] += m.predict_proba(X[te])[:, 1]
    return acum / n_rep


def predicciones_qc_dentro_del_pliegue(raw, et, cols, n_rep=5):
    """Las cercas del control de gases, estimadas solo con el entrenamiento.

    El control de calidad cambia los datos de entrada, asi que hay que rehacer
    la tabla persona-periodo dentro de cada pliegue. Se hace por cultivo: los de
    entrenamiento fijan las cercas, los de prueba se enmascaran con ellas.
    """
    cultivos = sorted(raw["cult"].unique())
    # tabla de referencia solo para conocer las filas y los grupos
    base, _ = c15.qc_gases(raw)
    pp_ref = est.persona_periodo(base, et, adelanto=1).sort_values(
        ["cult", "dia"]).reset_index(drop=True)
    acum = np.zeros(len(pp_ref))
    cercas = []
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(pp_ref, pp_ref["y"], pp_ref["cult"]):
            cult_tr = set(pp_ref.iloc[tr]["cult"])
            q1, q3 = raw.loc[raw["cult"].isin(cult_tr), "pH"].quantile([0.25, 0.75])
            cercas.append((float(q1), float(q3)))
            raw_f, n_mal = qc_gases_con_cercas(raw, q1, q3)
            pp_f = est.persona_periodo(raw_f, et, adelanto=1).sort_values(
                ["cult", "dia"]).reset_index(drop=True)
            # las filas son las mismas: el QC solo pone faltantes, no quita dias
            m = c15.modelo_robusto().fit(pp_f.iloc[tr][cols], pp_f.iloc[tr]["y"])
            acum[te] += m.predict_proba(pp_f.iloc[te][cols])[:, 1]
    return acum / n_rep, pp_ref, cercas


def main() -> None:
    raw = cargar("Raw Data")
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    raw_l, _ = c15.qc_gases(raw)
    pp = est.persona_periodo(raw_l, et, adelanto=1).sort_values(
        ["cult", "dia"]).reset_index(drop=True)
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    y = pp["y"].to_numpy()
    pp4 = pp[tarde].reset_index(drop=True)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    cols = dia + receta + list(est.MEDICIONES.values()) + ["dvcd"]

    filas = []

    # --------------------------------------------------------------- A
    print("=== A. El escalado y la imputacion ya estaban dentro del pliegue ===")
    p_prot = c15.predicciones_fuera_de_fold(pp, cols)
    a_prot = roc_auc_score(y[tarde], p_prot[tarde])
    c_prot, _ = s27.auc_dentro_del_dia(pp4, p_prot[tarde])
    p_trans = predicciones_transductivas(pp, cols)
    a_trans = roc_auc_score(y[tarde], p_trans[tarde])
    c_trans, _ = s27.auc_dentro_del_dia(pp4, p_trans[tarde])
    print(f"  Protocolo tal como esta (Pipeline dentro del pliegue): "
          f"AUC dia>=4 {a_prot:.4f}, dentro del dia {c_prot:.4f}")
    print(f"  Version transductiva (escalar e imputar con todo):     "
          f"AUC dia>=4 {a_trans:.4f}, dentro del dia {c_trans:.4f}")
    print(f"  Diferencia: {a_trans - a_prot:+.4f} en AUC dia>=4, "
          f"{c_trans - c_prot:+.4f} dentro del dia.")
    filas += [
        {"paso": "Escalado e imputacion", "version": "dentro del pliegue (la del protocolo)",
         "auc_dia4mas": a_prot, "auc_dentro_del_dia": c_prot},
        {"paso": "Escalado e imputacion", "version": "transductiva (lo que objetaba la revision)",
         "auc_dia4mas": a_trans, "auc_dentro_del_dia": c_trans},
    ]

    # --------------------------------------------------------------- B
    print("\n=== B. El control de calidad de gases, dentro del pliegue ===")
    p_qc, pp_ref, cercas = predicciones_qc_dentro_del_pliegue(raw, et, cols)
    a_qc = roc_auc_score(y[tarde], p_qc[tarde])
    c_qc, _ = s27.auc_dentro_del_dia(pp4, p_qc[tarde])
    q1s = [c[0] for c in cercas]
    q3s = [c[1] for c in cercas]
    print(f"  Cercas del pH por pliegue: Q1 de {min(q1s):.4f} a {max(q1s):.4f}, "
          f"Q3 de {min(q3s):.4f} a {max(q3s):.4f} en {len(cercas)} pliegues.")
    print(f"  Con las cercas estimadas solo con el entrenamiento: "
          f"AUC dia>=4 {a_qc:.4f}, dentro del dia {c_qc:.4f}")
    print(f"  Diferencia contra el protocolo: {a_qc - a_prot:+.4f} en AUC dia>=4, "
          f"{c_qc - c_prot:+.4f} dentro del dia.")
    filas.append({"paso": "Control de calidad de gases", "version": "cercas dentro del pliegue",
                  "auc_dia4mas": a_qc, "auc_dentro_del_dia": c_qc})

    # --------------------------------------------------------------- C
    print("\n=== C. La ventana cinetica, prospectiva ===")
    # OJO (corregido con el script 40): el script 17 ya corta con el maximo visto
    # HASTA HOY (cummax), que es la version prospectiva de abajo. La retrospectiva
    # es la que la revision supuso, no la que usan las Tablas 6 y 7.
    vcd = raw.sort_values(["cult", "day"]).groupby("cult")
    comp = []
    for c, g in vcd:
        x = g["VCD"].to_numpy(dtype=float)
        dias = g["day"].to_numpy()
        # Retrospectiva: el maximo es el de la serie completa y la ventana termina
        # el primer dia DESPUES del pico en que la VCD baja del 85% de ese maximo.
        i_pico = int(np.nanargmax(x))
        tras = np.arange(i_pico + 1, len(x))
        baja_retro = tras[x[tras] < 0.85 * np.nanmax(x)]
        fin_retro = int(dias[baja_retro[0]]) if len(baja_retro) else int(dias[-1])
        # Prospectiva: el maximo es el visto HASTA HOY y el pico tambien se declara
        # sobre la marcha, que es lo unico disponible en linea.
        max_hasta_hoy = np.fmax.accumulate(x)
        fin_prosp = int(dias[-1])
        for j in range(1, len(x)):
            if x[j] < 0.85 * max_hasta_hoy[j - 1]:
                fin_prosp = int(dias[j])
                break
        comp.append({"cult": c, "fin_retrospectivo": fin_retro, "fin_prospectivo": fin_prosp})
    C = pd.DataFrame(comp)
    C["diferencia"] = C["fin_prospectivo"] - C["fin_retrospectivo"]
    iguales = int((C["diferencia"] == 0).sum())
    print(f"  La ventana prospectiva y la retrospectiva terminan el mismo dia en "
          f"{iguales} de {len(C)} cultivos.")
    print(f"  Diferencia: mediana {C['diferencia'].median():.1f} dias, "
          f"minimo {C['diferencia'].min()}, maximo {C['diferencia'].max()}.")
    print(f"  Coinciden en {iguales} cultivos y la prospectiva corta antes en "
          f"{int((C['diferencia'] < 0).sum())}, despues en {int((C['diferencia'] > 0).sum())}.")
    print("  Donde difieren es porque la prospectiva declara el pico sobre la marcha:")
    print("  una bajada temprana seguida de recuperacion le cierra la ventana antes.")
    C.to_csv(TABLAS / "36_ventana_prospectiva.csv", index=False)
    filas.append({"paso": "Ventana cinetica", "version": f"prospectiva igual a retrospectiva en {iguales} de {len(C)} cultivos",
                  "auc_dia4mas": np.nan, "auc_dentro_del_dia": np.nan})

    res = pd.DataFrame(filas)
    res.round(5).to_csv(TABLAS / "36_fuga_preprocesamiento.csv", index=False)
    print(f"\n{res.round(4).to_string(index=False)}")
    print(f"\nTablas en {TABLAS}")
    print("Analisis POST HOC pedido en revision.")


if __name__ == "__main__":
    main()
