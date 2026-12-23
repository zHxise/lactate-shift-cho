"""
23 - Sensibilidad de las dos decisiones que se tomaron mirando los datos.

POR QUE ESTE SCRIPT

Dos numeros del analisis se fijaron con criterio propio y no con una regla
externa, y un revisor puede decir con razon que se eligieron viendo los datos:

1. El 15% de caida minima del lactato que exige la definicion del shift
   (script 11, constante CAIDA_MIN). El argumento del script es que 15% es
   unas 3 veces el error analitico tipico de una medicion de lactato, pero
   nadie ha publicado que pasa con 10%, 20%, 25% o 30%.
2. La ventana de la cinetica, que termina cuando la VCD cae por debajo del
   85% de su maximo (script 17, constante CORTE_VCD). El script 17 ya reporta
   la sensibilidad del PERFIL con 75% y con el cultivo completo, pero no la
   del pronostico verdadero a 2 dias, que es el resultado que se usa como
   argumento principal.

Este script contesta las dos objeciones con curvas de sensibilidad completas.
No reescribe nada: reusa tal cual las funciones de los scripts 11 (etiqueta),
12 y 15 (modelo de riesgo y sus metricas), 17 (cinetica sin interruptor) y 18
(cinetica con interruptor). El umbral de caida se cambia poniendo otro valor
en la constante del modulo 11 antes de llamar a su detector, y se restaura al
salir: el archivo del script 11 no se toca.

A. UMBRAL DE LA DEFINICION DEL SHIFT (10, 15, 20, 25 y 30%)
   Para cada umbral:
   - cuantos cultivos tienen shift, cuantos quedan censurados y cuantos se
     excluyen con el mismo criterio del script 11 (dia <= 3 o sin acumulacion);
   - el dia mediano del shift;
   - cuantos cultivos cambian de dia (y cuantos cambian de ocurrencia)
     respecto al umbral de 15% que se usa en el manuscrito;
   - el AUC del modelo de riesgo M3 frente al rival "solo el dia", medido solo
     en las filas de los dias >= 4 (que son las que importan: antes del dia 4
     casi no hay eventos y la ventana de observacion aun no cierra), con
     intervalo por bootstrap de CULTIVOS completos.
   El AUC se calcula con el mismo protocolo del script 15: predicciones fuera
   de fold promediadas sobre 5 particiones agrupadas por cultivo
   (predicciones_fuera_de_fold) y el intervalo con bootstrap_auc. Semilla 0 y
   300 replicas de bootstrap, las mismas que usa el script 12 para sus
   coeficientes, para que todos los intervalos del manuscrito salgan del mismo
   procedimiento.
   La etiqueta de cada umbral se vuelve a construir entera (evento, dia,
   tiempo, exclusiones), asi que el modelo de riesgo se reentrena y se
   revalida contra SU propia etiqueta, no contra la del 15%.

B. VENTANA DE LA CINETICA (VCD >= 75%, >= 85% y cultivo completo)
   Para cada ventana, y para los dos modelos:
   - RMSE del perfil (reconstruccion explicativa con la VCD medida);
   - RMSE del pronostico VERDADERO a 2 dias desde los dias >= 4, con la VCD
     extrapolada y el interruptor congelado, que es la columna pron2 del
     script 18;
   - las diferencias pareadas contra la referencia simple y contra el modelo 1,
     con IC por bootstrap de cultivos (m1.ic_pareado).
   Si la conclusion del manuscrito ("el modelo 2 le gana a la referencia
   simple en el pronostico a 2 dias") solo se sostiene con el corte de 85%,
   esta tabla lo deja ver.

SALIDAS
   outputs/tablas/23_sensibilidad_umbral.csv
   outputs/tablas/23_sensibilidad_ventana.csv

Requiere: el dataset en data/raw/ y haber corrido antes el script 11
(outputs/tablas/etiquetas_evento_tasa.csv), que define la etiqueta de la
parte B.

Ejecutar:  python analysis/23_sensibilidad_definicion.py
           (tarda ~1-3 min en una laptop; la parte B reajusta las dos
           cineticas tres veces, con validacion por cultivo)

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

from _comun import TABLAS, VENTANA, cargar  # noqa: E402

warnings.filterwarnings("ignore")
d11 = import_module("11_definicion_final")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
m1 = import_module("17_modelo1_crecimiento")
m2 = import_module("18_modelo2_dos_estados")

SEED = 0
UMBRALES = (0.10, 0.15, 0.20, 0.25, 0.30)
UMBRAL_REFERENCIA = 0.15          # el del manuscrito (d11.CAIDA_MIN)
CORTES = (0.75, 0.85, None)       # None = cultivo completo
N_BOOT = 300                      # mismas replicas y semilla que el script 12
DIA_MINIMO_AUC = 4                # el AUC se mide en los dias >= 4


def etiquetas_con_umbral(raw: pd.DataFrame, caida: float) -> pd.DataFrame:
    """Etiqueta del shift con otro umbral de caida minima del lactato.

    Repite el bloque A del script 11 (dilucion 0) cambiando solo CAIDA_MIN.
    El valor se restaura siempre, aunque falle el calculo, para que un umbral
    no contamine al siguiente.
    """
    previo = d11.CAIDA_MIN
    d11.CAIDA_MIN = caida
    try:
        filas = []
        for cult, g in raw.sort_values("day").groupby("cult"):
            g = g.dropna(subset=["[Lactate]", "VCD"])
            dia = (d11.dia_shift_por_tasa(g["day"].to_numpy(), g["[Lactate]"].to_numpy(),
                                          g["VCD"].to_numpy(), 0.0)
                   if len(g) >= 4 else np.nan)
            filas.append({"cult": cult, "dia": dia,
                          "ultimo_dia": float(raw.loc[raw["cult"] == cult, "day"].max())})
    finally:
        d11.CAIDA_MIN = previo

    ev = pd.DataFrame(filas).set_index("cult")
    ev["evento"] = ev["dia"].notna()
    ev["tiempo"] = ev["dia"].fillna(ev["ultimo_dia"])
    lac_max = raw.groupby("cult")["[Lactate]"].max()
    ev["sin_acumulacion"] = lac_max.reindex(ev.index) < d11.LACTATO_MIN
    # mismo criterio del script 11: la bajada ya visible dentro de la ventana
    ev["excluir"] = (ev["evento"] & (ev["dia"] <= VENTANA - 1)) | ev["sin_acumulacion"]
    return ev


def auc_dias_tardios(raw_l: pd.DataFrame, ev: pd.DataFrame, cols_m3, cols_dia) -> dict:
    """AUC de M3 y del rival 'solo el dia' en las filas de los dias >= 4.

    Protocolo del script 15: predicciones fuera de fold promediadas en 5
    particiones agrupadas por cultivo, e intervalos por bootstrap de cultivos.
    """
    pp = est.persona_periodo(raw_l, ev, adelanto=1)
    if pp.empty or pp["y"].sum() < 5:
        return {"filas": len(pp), "eventos": int(pp["y"].sum()) if len(pp) else 0}
    p0 = c15.predicciones_fuera_de_fold(pp, cols_dia)
    p3 = c15.predicciones_fuera_de_fold(pp, cols_m3)
    tarde = (pp["dia"] >= DIA_MINIMO_AUC).to_numpy()
    pp4 = pp[tarde].reset_index(drop=True)
    p0_4, p3_4 = p0[tarde], p3[tarde]
    ic3, ic_dif = c15.bootstrap_auc(pp4, p0_4, p3_4, n=N_BOOT)
    return {"filas": len(pp), "eventos": int(pp["y"].sum()),
            "filas_dia4mas": len(pp4), "eventos_dia4mas": int(pp4["y"].sum()),
            "auc_solo_dia": roc_auc_score(pp4["y"], p0_4),
            "auc_m3": roc_auc_score(pp4["y"], p3_4),
            "auc_m3_ic_bajo": ic3[0], "auc_m3_ic_alto": ic3[1],
            "mejora_sobre_dia": roc_auc_score(pp4["y"], p3_4) - roc_auc_score(pp4["y"], p0_4),
            "mejora_ic_bajo": ic_dif[0], "mejora_ic_alto": ic_dif[1]}


def parte_a(raw: pd.DataFrame, raw_l: pd.DataFrame, cols_m3, cols_dia) -> pd.DataFrame:
    etiquetas = {u: etiquetas_con_umbral(raw, u) for u in UMBRALES}
    ref = etiquetas[UMBRAL_REFERENCIA]
    filas = []
    for u in UMBRALES:
        ev = etiquetas[u]
        mod = ev[~ev["excluir"]]
        ambos = ev["evento"] & ref["evento"]
        fila = {
            "umbral_caida": u,
            "cultivos": len(ev),
            "con_shift": int(ev["evento"].sum()),
            "censurados": int((~ev["evento"]).sum()),
            "excluidos": int(ev["excluir"].sum()),
            "en_modelado": len(mod),
            "eventos_en_modelado": int(mod["evento"].sum()),
            "dia_mediano": float(ev.loc[ev["evento"], "dia"].median()),
            "dia_p25": float(ev.loc[ev["evento"], "dia"].quantile(0.25)),
            "dia_p75": float(ev.loc[ev["evento"], "dia"].quantile(0.75)),
            "cambian_ocurrencia_vs_15": int((ev["evento"] != ref["evento"]).sum()),
            "cambian_dia_vs_15": int((ev.loc[ambos, "dia"] != ref.loc[ambos, "dia"]).sum()),
            "comparables_vs_15": int(ambos.sum()),
            "dif_dia_mediana_vs_15": float((ev.loc[ambos, "dia"] - ref.loc[ambos, "dia"]).median()),
        }
        fila.update(auc_dias_tardios(raw_l, ev, cols_m3, cols_dia))
        filas.append(fila)
        print(f"  umbral {u:.0%}: {fila['con_shift']} con shift, dia mediano "
              f"{fila['dia_mediano']:.0f}, cambian de dia vs 15% "
              f"{fila['cambian_dia_vs_15']}/{fila['comparables_vs_15']} | "
              f"AUC M3 (dias >= {DIA_MINIMO_AUC}) {fila.get('auc_m3', float('nan')):.3f} "
              f"vs solo dia {fila.get('auc_solo_dia', float('nan')):.3f}")
    return pd.DataFrame(filas)


def parte_b(raw_l: pd.DataFrame, et: pd.DataFrame, cols_m3) -> pd.DataFrame:
    filas = []
    pp = est.persona_periodo(raw_l, et, adelanto=1)
    ciego = et.copy()
    ciego["evento"] = False
    ciego["tiempo"] = ciego["ultimo_dia"]
    pp_ciego = est.persona_periodo(raw_l, ciego, adelanto=1)
    for corte in CORTES:
        nombre = "completa" if corte is None else f"VCD>={corte:.0%} del max"
        S = m1.series(raw_l, et, corte)
        ev1, _ = m1.evaluar(S, et, m2.D)                       # modelo 1
        t2 = m2.correr(S, pp, pp_ciego, et, cols_m3, True, "M2")  # modelo 2
        t = ev1.join(t2)
        dias = pd.Series({c: len(s) for c, s in S.items()})
        d_m2_base, ic_m2_base = m1.ic_pareado(t["M2_pron2_M2"], t["M2_pron2_base"])
        d_m1_base, ic_m1_base = m1.ic_pareado(t["M2_pron2_M1"], t["M2_pron2_base"])
        d_m2_m1, ic_m2_m1 = m1.ic_pareado(t["M2_pron2_M2"], t["M2_pron2_M1"])
        d_perf, ic_perf = m1.ic_pareado(t["M2_rmse_pred"], t["rmse_condicionado"])
        fila = {"ventana": nombre, "cultivos": len(t),
                "dias_por_cultivo_mediana": float(dias.median()),
                "dias_por_cultivo_total": int(dias.sum()),
                "rmse_perfil_promedio": t["rmse_perfil_promedio"].mean(),
                "rmse_perfil_M1": t["rmse_condicionado"].mean(),
                "rmse_perfil_M2": t["M2_rmse_pred"].mean(),
                "dif_perfil_M2_vs_M1": d_perf,
                "dif_perfil_ic_bajo": ic_perf[0], "dif_perfil_ic_alto": ic_perf[1],
                "cultivos_con_pronostico": int(t["M2_pron2_M2"].notna().sum()),
                "pron2_incremento_medio": t["M2_pron2_base"].mean(),
                "pron2_M1": t["M2_pron2_M1"].mean(),
                "pron2_M2": t["M2_pron2_M2"].mean(),
                "pron2_M2_vcd_observada": t["M2_pron2_M2_vcd_obs"].mean(),
                "dif_pron2_M1_vs_incremento": d_m1_base,
                "ic_M1_bajo": ic_m1_base[0], "ic_M1_alto": ic_m1_base[1],
                "dif_pron2_M2_vs_incremento": d_m2_base,
                "ic_M2_bajo": ic_m2_base[0], "ic_M2_alto": ic_m2_base[1],
                "dif_pron2_M2_vs_M1": d_m2_m1,
                "ic_M2_vs_M1_bajo": ic_m2_m1[0], "ic_M2_vs_M1_alto": ic_m2_m1[1]}
        filas.append(fila)
        print(f"  [{nombre}] perfil: M1 {fila['rmse_perfil_M1']:.4f}, M2 {fila['rmse_perfil_M2']:.4f} "
              f"(dif {d_perf:+.4f} [{ic_perf[0]:+.4f}, {ic_perf[1]:+.4f}])")
        print(f"      pronostico a 2 dias (dias >= 4): referencia {fila['pron2_incremento_medio']:.4f}, "
              f"M1 {fila['pron2_M1']:.4f}, M2 {fila['pron2_M2']:.4f} | M2 - referencia "
              f"{d_m2_base:+.4f} [{ic_m2_base[0]:+.4f}, {ic_m2_base[1]:+.4f}]")
    return pd.DataFrame(filas)


def main() -> None:
    raw = cargar("Raw Data")          # avisa claro si falta el dataset
    archivo_et = TABLAS / "etiquetas_evento_tasa.csv"
    if not archivo_et.exists():
        raise FileNotFoundError(
            f"No esta {archivo_et}. La parte B usa la etiqueta del manuscrito.\n"
            "Corre antes: python analysis/11_definicion_final.py"
        )
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(archivo_et, index_col="cult")

    cols_dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    cols_m3 = (cols_dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"]
               + list(est.MEDICIONES.values()) + ["dvcd"])

    print("=== A. Umbral de caida minima de la definicion del shift ===")
    a = parte_a(raw, raw_l, cols_m3, cols_dia)
    a.round(4).to_csv(TABLAS / "23_sensibilidad_umbral.csv", index=False)

    # Comprobacion: con 15% la etiqueta recalculada debe ser la del script 11.
    ref = etiquetas_con_umbral(raw, UMBRAL_REFERENCIA)
    comunes = ref.index.intersection(et.index)
    igual_dia = int((ref.loc[comunes, "dia"].fillna(-1) == et.loc[comunes, "dia"].fillna(-1)).sum())
    print(f"\ncontrol de consistencia: con {UMBRAL_REFERENCIA:.0%} se reproduce el dia del "
          f"script 11 en {igual_dia} de {len(comunes)} cultivos")

    print("\n=== B. Ventana de la cinetica (corte por caida de la VCD) ===")
    b = parte_b(raw_l, et, cols_m3)
    b.round(4).to_csv(TABLAS / "23_sensibilidad_ventana.csv", index=False)

    print(f"\nTablas en {TABLAS}: 23_sensibilidad_umbral.csv y 23_sensibilidad_ventana.csv")
    print("Lectura: en A, un umbral cambia la ETIQUETA; lo que importa es si el dia mediano y "
          "el AUC se mueven poco. En B, negativo = el modelo erra menos que la referencia.")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
