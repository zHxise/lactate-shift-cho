"""
37 - Dos errores que la revision caza: la cifra de la dilucion y el promedio
     entre pliegues.

POR QUE ESTE SCRIPT

A. LA CIFRA DE LA DILUCION ES CORRECTA, PERO EL REPOSITORIO INDUCE A LEERLA MAL.

   Dos revisores independientes fueron al CSV y concluyeron que el README y el
   manuscrito mentian al decir "con una dilucion supuesta de 2% diario, 98 de
   100 dias del shift no cambian; con 5%, 90 de 100". Los dos leyeron
   `shift_por_tasa_resumen.csv`, cuya columna `mismo_dia` decia 53 y 41.

   La cifra del texto es la correcta y sale de `etiquetas_evento_tasa.csv`,
   que es la etiqueta del manuscrito: el dia por tasa YA AJUSTADO al maximo
   crudo. Ahi `dia_D0.02` coincide con `dia_D0.00` en 98 de 100 cultivos y
   `dia_D0.05` en 90 de 100. Esto se vuelve a comprobar abajo.

   Lo que si esta mal es el repositorio, y que dos revisores cayeran en la
   misma trampa por separado lo prueba:

   1. Dos archivos de nombre casi igual guardan cantidades distintas.
      `shift_por_tasa.csv` tiene `dia_q_D*`, el dia por tasa SIN el ajuste al
      maximo crudo, que es un paso intermedio y no la etiqueta del articulo.
   2. Las columnas que se llamaban `mismo_dia` y `a_1_dia` (hoy
      `mismo_dia_que_concentracion` y `a_1_dia_de_concentracion`, renombradas en
      el script 10 por este motivo) no comparan cada
      dilucion contra la version sin dilucion, que es lo que sus nombres
      sugieren: comparan el dia por tasa contra el dia por CONCENTRACION, que
      es otra definicion. Por eso con 0% de dilucion `mismo_dia` ya vale 60 y
      no 103: lo que miden no es la dilucion, es el cambio de definicion.

   Asi que esta parte no corrige ninguna cifra. Calcula la sensibilidad a la
   dilucion sobre las dos definiciones por separado, para que ninguna de las
   dos lecturas quede sin numero, y deja dicho cual es cual.

B. EL PROMEDIO ENTRE PLIEGUES (Parker, Gunter y Bedo 2007).

   El AUC dentro del dia se calcula hoy sobre las predicciones fuera de fold
   de las 25 particiones ya CONCATENADAS. Parker et al., el articulo que este
   trabajo cita como fuente del sesgo de estratificacion, concluye que el
   sesgo viene de agrupar asi y que promediar el AUC de cada pliegue lo evita.
   El manuscrito nunca reporta la version promediada, asi que no se puede
   saber cuanto del 0.322 es eso.

   Aqui se calculan las dos para el modelo completo y para el rival de
   calendario: la agrupada (la que reporta el manuscrito) y la promediada por
   pliegue, con el AUC calculado dentro de cada dia DENTRO de cada pliegue y
   promediado con peso de eventos. Si el rival de calendario da 0.5 promediando
   por pliegue, el sesgo es un efecto de la concatenacion y hay que decirlo
   con esas palabras.

SALIDA
   outputs/tablas/37_dilucion.csv
   outputs/tablas/37_promedio_por_pliegue.csv

Ejecutar:  python analysis/37_dilucion_y_promedio_por_pliegue.py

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
DIA_MINIMO = 4
N_REP = 5


def auc_dentro_del_dia_en(sub):
    """AUC dentro de cada dia, promediada con peso de eventos, sobre un subconjunto.

    Se separa de la del script 27 para poder aplicarla a UN pliegue a la vez.
    Devuelve (auc, eventos_usados): los dias sin ambos resultados no cuentan,
    asi que el peso total no es el numero de eventos del subconjunto.
    """
    num = den = 0.0
    for _, g in sub.groupby("dia"):
        if g["y"].nunique() < 2:
            continue
        n_ev = int(g["y"].sum())
        num += roc_auc_score(g["y"], g["p"]) * n_ev
        den += n_ev
    return (num / den if den else np.nan), den


def parte_a():
    """La dilucion, sobre las dos definiciones, diciendo cual es cual."""
    print("=== A. Cuanto mueve el dia del shift la dilucion supuesta ===")
    filas = []

    # 1. La etiqueta del manuscrito: dia por tasa ajustado al maximo crudo.
    #    Es de aqui que salen el 98 y el 90 del README, y aqui se comprueban.
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    et = et[~et["excluir"]]
    print("  Sobre la etiqueta del manuscrito (dia por tasa ajustado al maximo crudo):")
    for tasa in ("0.02", "0.05"):
        j = et[[f"dia_D{tasa}", "dia_D0.00"]].dropna()
        a, b = j.iloc[:, 0], j.iloc[:, 1]
        filas.append({
            "definicion": "etiqueta_del_manuscrito",
            "dilucion_por_dia": float(tasa),
            "cultivos_con_dia_en_ambas": len(j),
            "mismo_dia": int((a == b).sum()),
            "dentro_de_un_dia": int((a - b).abs().le(1).sum()),
            "dif_maxima": float((a - b).abs().max()),
        })
        print(f"    {float(tasa):.0%}: mismo dia {filas[-1]['mismo_dia']} de {len(j)}, "
              f"dentro de un dia {filas[-1]['dentro_de_un_dia']} de {len(j)}")

    # 2. El paso intermedio sin el ajuste, que es lo que leyeron los revisores.
    d = pd.read_csv(TABLAS / "shift_por_tasa.csv")
    d = d[~d["excluir"]]
    base = d["dia_q_D0.00"]
    print("  Sobre el paso intermedio sin el ajuste (dia_q_*), que NO es la etiqueta:")
    for tasa in ("0.01", "0.02", "0.03", "0.05"):
        j = pd.concat([base, d[f"dia_q_D{tasa}"]], axis=1).dropna()
        a, b = j.iloc[:, 0], j.iloc[:, 1]
        filas.append({
            "definicion": "paso_intermedio_sin_ajuste",
            "dilucion_por_dia": float(tasa),
            "cultivos_con_dia_en_ambas": len(j),
            "mismo_dia": int((a == b).sum()),
            "dentro_de_un_dia": int((a - b).abs().le(1).sum()),
            "dif_maxima": float((b - a).abs().max()),
        })
        print(f"    {float(tasa):.0%}: mismo dia {filas[-1]['mismo_dia']} de {len(j)}, "
              f"dentro de un dia {filas[-1]['dentro_de_un_dia']} de {len(j)}")

    # 3. Lo que de verdad miden las columnas del resumen, para dejarlo escrito.
    j = pd.concat([d["dia_conc"], base], axis=1).dropna()
    iguales = int((j.iloc[:, 0] == j.iloc[:, 1]).sum())
    print(f"  Y lo que mide el resumen: el dia por tasa sin dilucion coincide con el dia "
          f"por concentracion en {iguales} de {len(j)} cultivos. Esa discrepancia es el "
          f"cambio de definicion, no la dilucion.")

    out = pd.DataFrame(filas)
    out.to_csv(TABLAS / "37_dilucion.csv", index=False)
    return out


def parte_b():
    """El AUC dentro del dia: agrupada entre pliegues contra promediada por pliegue."""
    print("\n=== B. Agrupar los pliegues contra promediarlos (Parker et al. 2007) ===")
    raw = cargar("Raw Data")
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    raw_l, _ = c15.qc_gases(raw)
    pp = est.persona_periodo(raw_l, et, adelanto=1).sort_values(
        ["cult", "dia"]).reset_index(drop=True)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    completo = dia + receta + list(est.MEDICIONES.values()) + ["dvcd"]
    modelos = {"completo": completo, "calendario": dia}

    filas = []
    for nombre, cols in modelos.items():
        # Agrupada: las 25 particiones concatenadas, que es lo que reporta el
        # manuscrito. Se recalcula aqui para que las dos salgan de la misma corrida.
        p_agrupada = c15.predicciones_fuera_de_fold(pp, cols, n_rep=N_REP)
        sub = pp.assign(p=p_agrupada)
        sub = sub[sub["dia"] >= DIA_MINIMO]
        auc_agr, _ = auc_dentro_del_dia_en(sub)

        # Promediada: el AUC de cada pliegue por separado, sobre sus propios
        # cultivos excluidos, y promediado con peso de los eventos que ese
        # pliegue pudo usar.
        num = den = 0.0
        por_pliegue = []
        for rep in range(N_REP):
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
            for tr, te in cv.split(pp, pp["y"], pp["cult"]):
                m = c15.modelo_robusto().fit(pp.iloc[tr][cols], pp.iloc[tr]["y"])
                g = pp.iloc[te].assign(p=m.predict_proba(pp.iloc[te][cols])[:, 1])
                g = g[g["dia"] >= DIA_MINIMO]
                a, ev = auc_dentro_del_dia_en(g)
                if np.isfinite(a) and ev:
                    por_pliegue.append(a)
                    num += a * ev
                    den += ev
        auc_prom = num / den
        filas.append({
            "modelo": nombre,
            "auc_dentro_del_dia_agrupada": round(auc_agr, 4),
            "auc_dentro_del_dia_promediada": round(auc_prom, 4),
            "diferencia": round(auc_prom - auc_agr, 4),
            "pliegues_con_auc": len(por_pliegue),
            "auc_por_pliegue_min": round(float(np.min(por_pliegue)), 4),
            "auc_por_pliegue_max": round(float(np.max(por_pliegue)), 4),
        })
        print(f"  {nombre}: agrupada {auc_agr:.4f}, promediada por pliegue "
              f"{auc_prom:.4f} (diferencia {auc_prom - auc_agr:+.4f}), "
              f"{len(por_pliegue)} pliegues con AUC definida")

    out = pd.DataFrame(filas)
    cal = out[out["modelo"] == "calendario"].iloc[0]
    print(f"\n  Lectura: el rival de calendario pasa de {cal['auc_dentro_del_dia_agrupada']:.4f} "
          f"agrupado a {cal['auc_dentro_del_dia_promediada']:.4f} promediando por pliegue, "
          f"contra el 0.5 que le toca por construccion.")
    print("  O sea que el sesgo medido "
          + ("SI" if abs(cal["auc_dentro_del_dia_promediada"] - 0.5)
             < abs(cal["auc_dentro_del_dia_agrupada"] - 0.5) / 2 else "NO")
          + " desaparece al promediar, que es lo que prescribe Parker et al.")
    out.to_csv(TABLAS / "37_promedio_por_pliegue.csv", index=False)
    return out


def main() -> None:
    parte_a()
    parte_b()
    print("\nEscrito: outputs/tablas/37_dilucion.csv, 37_promedio_por_pliegue.csv")


if __name__ == "__main__":
    main()
