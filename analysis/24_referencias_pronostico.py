"""
24 - Referencias honestas para el pronostico verdadero a 2 dias.

POR QUE ESTE SCRIPT

El resultado que mas pesa en el manuscrito es el pronostico verdadero a 2 dias
del modelo 2 (script 18): desde los dias >= 4, sin conocer la VCD futura, el
modelo 2 erra menos que "el lactato de hoy mas el incremento medio de los
cultivos de entrenamiento". Un revisor puede responder dos cosas, y las dos
son justas:

(a) Esa referencia es un hombre de paja. El incremento medio de entrenamiento
    es un promedio de poblacion aplicado a un cultivo concreto: mete un sesgo
    constante y es facil de ganar. Las referencias que de verdad usaria un
    operador son mas simples todavia y mas duras: suponer que el lactato NO
    cambia en dos dias (persistencia pura), o prolongar en linea recta la
    pendiente de los dos ultimos puntos medidos.
(b) Falta el control negativo. El script 18 ya tiene el control "el
    interruptor se alimenta con un riesgo que solo conoce el dia del cultivo"
    para el PERFIL y para la reconstruccion explicativa, pero no lo publica
    para el pronostico verdadero a 2 dias. Si el modelo 2 ganara igual con ese
    interruptor ciego, la ventaja no vendria de las mediciones del cultivo
    sino de la forma de dos estados y del calendario.

Este script responde las dos cosas sobre EXACTAMENTE las mismas filas y la
misma validacion del script 18: la misma ventana (VCD >= 85% del maximo), los
mismos 5 folds agrupados por cultivo, los mismos origenes de pronostico (cada
dia t con t >= 4 que tenga un dia anterior y dos posteriores dentro de la
ventana) y el mismo bootstrap pareado de cultivos.

QUE SE COMPARA (todo en RMSE del lactato a 2 dias, unidades normalizadas)

  referencias sin modelo
    1. persistencia pura:        L(t+2) = L(t)
    2. pendiente local:          L(t+2) = L(t) + 2*(L(t) - L(t-1))
    3. incremento medio de entrenamiento (la del script 18, para comparar)
  modelos
    4. modelo 1 sin interruptor, VCD extrapolada
    5. modelo 2 dos estados, interruptor congelado, VCD extrapolada
    6. modelo 2 con el interruptor alimentado por un riesgo que SOLO conoce el
       dia del cultivo  <- CONTROL NEGATIVO que faltaba
    7. modelo 2 con la VCD observada (referencia explicativa, no pronostico)

Las referencias 1 y 2 no necesitan entrenamiento, asi que se calculan
directamente sobre las mismas series y los mismos origenes; no dependen del
fold y por eso no hay fuga posible. Las columnas de los modelos salen de
m2.correr, la misma funcion que usa el script 18, llamada dos veces: con el
conjunto de variables M3 del modelo de riesgo y con solo los indicadores del
dia (control negativo).

Todas las diferencias se reportan contra dos puntos de referencia (la mejor de
las referencias simples y el modelo 2) con IC al 95% por bootstrap pareado de
cultivos (m1.ic_pareado, 2000 replicas, semilla 0).

SALIDA
   outputs/tablas/24_referencias_pronostico.csv
   (una fila por metodo; tambien se guarda el detalle por cultivo en
    outputs/tablas/24_referencias_por_cultivo.csv para rehacer los IC)

Requiere: el dataset en data/raw/ y el script 11 corrido
(outputs/tablas/etiquetas_evento_tasa.csv).

Ejecutar:  python analysis/24_referencias_pronostico.py
           (tarda menos de 1 min: dos pasadas de la cinetica del script 18)

Desarrollado por Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
m1 = import_module("17_modelo1_crecimiento")
m2 = import_module("18_modelo2_dos_estados")

SEED = 0
DIA_MINIMO = 4  # mismo origen minimo que el script 18


def referencias_simples(S: dict) -> pd.DataFrame:
    """Persistencia pura y pendiente local, en los mismos origenes del script 18.

    El bucle de origenes es el mismo: i de 1 a len(obs)-3 y solo los dias del
    indice >= DIA_MINIMO. Asi el RMSE es comparable fila a fila con las
    columnas pron2 que devuelve m2.correr.
    """
    filas = []
    for c in sorted(S):
        s = S[c]
        obs = s["L"].to_numpy()
        e_persistencia, e_pendiente, origenes = [], [], []
        for i in range(1, len(obs) - 2):
            if s.index[i] < DIA_MINIMO:
                continue
            origenes.append(int(s.index[i]))
            e_persistencia.append(obs[i] - obs[i + 2])
            pendiente = obs[i] - obs[i - 1]          # dos ultimos puntos medidos
            e_pendiente.append(obs[i] + 2 * pendiente - obs[i + 2])
        rm = lambda e: float(np.sqrt(np.nanmean(np.square(e)))) if len(e) else np.nan
        filas.append({"cult": c, "origenes": len(origenes),
                      "pron2_persistencia": rm(e_persistencia),
                      "pron2_pendiente_local": rm(e_pendiente)})
    return pd.DataFrame(filas).set_index("cult")


def main() -> None:
    raw = cargar("Raw Data")          # avisa claro si falta el dataset
    archivo_et = TABLAS / "etiquetas_evento_tasa.csv"
    if not archivo_et.exists():
        raise FileNotFoundError(
            f"No esta {archivo_et}.\nCorre antes: python analysis/11_definicion_final.py"
        )
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(archivo_et, index_col="cult")

    S = m1.series(raw_l, et, m1.CORTE_VCD)       # misma ventana del script 18
    pp = est.persona_periodo(raw_l, et, adelanto=1)
    ciego = et.copy()
    ciego["evento"] = False
    ciego["tiempo"] = ciego["ultimo_dia"]
    pp_ciego = est.persona_periodo(raw_l, ciego, adelanto=1)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    m3 = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]

    print("=== Pronostico verdadero a 2 dias, origenes >= dia 4 (misma validacion del script 18) ===")
    print("modelo 2 con el riesgo completo (M3)...")
    t_m2 = m2.correr(S, pp, pp_ciego, et, m3, True, "M2")
    print("control negativo: riesgo que solo conoce el dia del cultivo...")
    t_dia = m2.correr(S, pp, pp_ciego, et, dia, True, "solodia")
    simples = referencias_simples(S)

    t = simples.join(t_m2).join(t_dia)
    t.round(6).to_csv(TABLAS / "24_referencias_por_cultivo.csv")
    print(f"\ncultivos: {len(t)} | origenes de pronostico: {int(t['origenes'].sum())} "
          f"(mediana {t['origenes'].median():.0f} por cultivo)")

    metodos = [
        ("persistencia pura (el lactato no cambia)", "pron2_persistencia", "referencia"),
        ("pendiente local de los dos ultimos puntos", "pron2_pendiente_local", "referencia"),
        ("lactato de hoy + incremento medio de entrenamiento", "M2_pron2_base", "referencia"),
        ("M1 sin interruptor, VCD extrapolada", "M2_pron2_M1", "modelo"),
        ("M2 dos estados, interruptor congelado, VCD extrapolada", "M2_pron2_M2", "modelo"),
        ("M2 con riesgo que solo conoce el dia (control negativo)", "solodia_pron2_M2", "control"),
        ("M2 con VCD observada (referencia explicativa, no pronostico)", "M2_pron2_M2_vcd_obs", "explicativo"),
    ]

    # La referencia simple mas dura es la que menos erra de las tres sin modelo.
    simples_cols = [c for _, c, tipo in metodos if tipo == "referencia"]
    mejor_simple = t[simples_cols].mean().idxmin()
    nombre_mejor = next(n for n, c, _ in metodos if c == mejor_simple)
    print(f"referencia simple mas dura: {nombre_mejor} (RMSE {t[mejor_simple].mean():.4f})")

    filas = []
    for nombre, col, tipo in metodos:
        d_s, ic_s = m1.ic_pareado(t[col], t[mejor_simple])
        d_m, ic_m = m1.ic_pareado(t[col], t["M2_pron2_M2"])
        filas.append({"metodo": nombre, "tipo": tipo, "columna": col,
                      "cultivos": int(t[col].notna().sum()),
                      "rmse_2dias": t[col].mean(),
                      "dif_vs_mejor_referencia": d_s,
                      "ic_bajo": ic_s[0], "ic_alto": ic_s[1],
                      "dif_vs_M2": d_m, "ic_M2_bajo": ic_m[0], "ic_M2_alto": ic_m[1]})
    res = pd.DataFrame(filas)
    res.insert(4, "mejor_referencia", nombre_mejor)
    res.round(4).to_csv(TABLAS / "24_referencias_pronostico.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n" + res.drop(columns=["columna", "mejor_referencia"]).round(4).to_string(index=False))
    print("\nNegativo en dif_vs_mejor_referencia = el metodo erra menos que la referencia simple "
          "mas dura. IC 95% por bootstrap pareado de cultivos.")
    fila_m2 = res[res["columna"] == "M2_pron2_M2"].iloc[0]
    fila_ctrl = res[res["columna"] == "solodia_pron2_M2"].iloc[0]
    print(f"\nM2 le gana a la referencia mas dura: {fila_m2['ic_alto'] < 0} "
          f"({fila_m2['dif_vs_mejor_referencia']:+.4f} [{fila_m2['ic_bajo']:+.4f}, {fila_m2['ic_alto']:+.4f}])")
    print(f"Control negativo (riesgo solo con el dia) frente a M2: "
          f"{fila_ctrl['dif_vs_M2']:+.4f} [{fila_ctrl['ic_M2_bajo']:+.4f}, {fila_ctrl['ic_M2_alto']:+.4f}] "
          "-> si es positivo y su IC excluye 0, las mediciones del cultivo son las que aportan.")
    print(f"\nTablas en {TABLAS}: 24_referencias_pronostico.csv y 24_referencias_por_cultivo.csv")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
