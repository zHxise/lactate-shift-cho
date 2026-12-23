"""
38 - Dos pendientes de la ronda 8: la dilucion realista y que la puntuacion de
     la pregunta operativa no es una probabilidad.

POR QUE ESTE SCRIPT

A. LA DILUCION SOLO SE PROBABA UNIFORME Y HASTA 5%.

   La tasa especifica q = (dL + D*L)/IVCD ignora la dilucion por alimentacion,
   porque el regimen de alimentacion no esta en el dataset. La sensibilidad
   publicada la supone CONSTANTE y llega hasta 5% diario. Dos objeciones de la
   revision, las dos justas:

   1. En un fed-batch industrial la dilucion diaria puede pasar del 5%.
   2. Y no es constante: la alimentacion se acopla a la demanda de las celulas,
      asi que crece con el VCD y es casi nula los primeros dias. Una dilucion
      uniforme reparte el efecto donde no lo hay y lo quita de donde si.

   Aqui se prueban las dos cosas: uniforme hasta 15% diario, y acoplada al VCD
   con D(t) = D_pico * X(t)/max(X), que es la forma mas simple que respeta "se
   alimenta cuando hay celulas que alimentar". En la acoplada D_pico es la
   dilucion del dia de maximo VCD, asi que su promedio sobre el cultivo es
   bastante menor: es la comparacion honesta contra una uniforme del mismo pico,
   no del mismo promedio, y por eso se reporta tambien el promedio.

   El dia se recalcula con la MISMA definicion del manuscrito, incluido el
   ajuste al maximo crudo, y se compara contra D = 0, que es la etiqueta.

B. LA PUNTUACION DE LA SECCION 3.9 NO ES UNA PROBABILIDAD.

   El producto de las probabilidades diarias de no girar, con las mediciones
   del dia 4 congeladas, se presenta como "la probabilidad de que el cultivo
   siga produciendo lactato el dia 7". El manuscrito ya declara que no esta
   calibrada (pendiente 0.84, intercepto -2.92) y que los umbrales del 5% al
   30% caben entre 0.9964 y 0.9815. Un revisor puso el dedo en que eso no es
   una salvedad menor: la mediana predicha y la frecuencia observada difieren
   por un factor grande, asi que la cantidad sirve para ORDENAR y no para
   decidir con un umbral nominal. Aqui se mide ese factor para poder escribirlo
   con numero en vez de con adjetivo.

SALIDA
   outputs/tablas/38_dilucion_acoplada.csv
   outputs/tablas/38_puntuacion_operativa.csv

Ejecutar:  python analysis/38_dilucion_acoplada_y_puntuacion.py

Desarrollado por Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lactateshift import regularize, smooth  # noqa: E402
from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
tasa = import_module("lactateshift.tasa") if False else None
s11 = import_module("11_definicion_final")

N_CONSEC = 2
CAIDA_MIN = 0.15


def _tasa_mod():
    """El modulo de tasas que usa el script 11, sea cual sea su ruta."""
    return sys.modules[s11.__module__].tasa if hasattr(s11, "tasa") else s11.tasa


def tasas_D_variable(dias, lac, vcd, D):
    """Igual que tasa.tasas, pero D puede ser un vector por intervalo.

    Se reimplementa aqui en vez de tocar la libreria, porque la libreria esta
    cubierta por los 63 tests y la etiqueta publicada sale de ella. D escalar
    reproduce exactamente la version de la libreria; se comprueba abajo.
    """
    t = s11.tasa
    d, L = regularize(dias, lac)
    _, X = regularize(dias, vcd)
    L = smooth(L, t.SUAVIZADO)
    dL = np.diff(L)
    L_medio = (L[:-1] + L[1:]) / 2
    ivcd = (X[:-1] + X[1:]) / 2
    Dv = np.full(len(dL), float(D)) if np.isscalar(D) else np.asarray(D, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (dL + Dv * L_medio) / ivcd
    q[~np.isfinite(q) | (ivcd <= 0)] = np.nan
    return d[:-1], q


def dia_shift(dias, lac, vcd, D):
    """El dia del shift con la definicion del manuscrito, con D escalar o vector."""
    d_ini, q = tasas_D_variable(dias, lac, vcd, D)
    _, L_crudo = regularize(dias, lac)
    L_suave = smooth(L_crudo, s11.tasa.SUAVIZADO)
    for i in range(len(q) - N_CONSEC + 1):
        if not np.any(q[:i] > 0):
            continue
        if np.all(q[i:i + N_CONSEC] < 0):
            pico = bajo = L_suave[i]
            for k in range(i + 1, len(L_suave)):
                if L_suave[k] > pico:
                    break
                bajo = min(bajo, L_suave[k])
            if pico <= 0 or (pico - bajo) / pico < CAIDA_MIN:
                continue
            lo, hi = max(0, i - 1), min(len(L_crudo), i + 2)
            return float(d_ini[0] + lo + int(np.nanargmax(L_crudo[lo:hi])))
    return np.nan


def perfil_acoplado(dias, vcd, d_pico):
    """D(t) por intervalo, proporcional al VCD del intervalo, con pico d_pico."""
    _, X = regularize(dias, vcd)
    xm = (X[:-1] + X[1:]) / 2
    mx = np.nanmax(xm)
    if not np.isfinite(mx) or mx <= 0:
        return np.zeros(len(xm))
    return d_pico * xm / mx


def parte_a():
    print("=== A. Dilucion uniforme hasta 15% y acoplada al VCD ===")
    raw = cargar("Raw Data")
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    validos = et.index[~et["excluir"]]

    series = {}
    for cult, g in raw.sort_values("day").groupby("cult"):
        g = g.dropna(subset=["[Lactate]", "VCD"])
        if len(g) >= 4:
            series[cult] = (g["day"].to_numpy(), g["[Lactate]"].to_numpy(), g["VCD"].to_numpy())

    # Comprobacion: con D escalar esto tiene que dar la etiqueta publicada.
    iguales = sum(
        1 for c in validos if c in series
        and (np.isnan(dia_shift(*series[c], 0.0)) and np.isnan(et.loc[c, "dia_D0.00"])
             or dia_shift(*series[c], 0.0) == et.loc[c, "dia_D0.00"]))
    print(f"  Control: la reimplementacion con D = 0 reproduce la etiqueta publicada "
          f"en {iguales} de {len(validos)} cultivos.")

    filas = []
    escenarios = [("uniforme", d) for d in (0.02, 0.05, 0.07, 0.10, 0.15)]
    escenarios += [("acoplada_al_vcd", d) for d in (0.05, 0.10, 0.15, 0.20)]
    for forma, d_val in escenarios:
        mismo = dentro = pareados = 0
        difs, promedios = [], []
        for c in validos:
            if c not in series:
                continue
            dias, lac, vcd = series[c]
            if forma == "uniforme":
                D = d_val
            else:
                D = perfil_acoplado(dias, vcd, d_val)
                promedios.append(float(np.nanmean(D)))
            a, b = et.loc[c, "dia_D0.00"], dia_shift(dias, lac, vcd, D)
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            pareados += 1
            difs.append(b - a)
            mismo += int(a == b)
            dentro += int(abs(a - b) <= 1)
        filas.append({
            "forma": forma,
            "dilucion": d_val,
            "dilucion_promedio": round(float(np.mean(promedios)), 4) if promedios else d_val,
            "cultivos_pareados": pareados,
            "mismo_dia": mismo,
            "dentro_de_un_dia": dentro,
            "dif_mediana": float(np.median(difs)),
            "dif_maxima": float(np.max(np.abs(difs))),
        })
        f = filas[-1]
        extra = (f" (promedio {f['dilucion_promedio']:.1%})"
                 if forma == "acoplada_al_vcd" else "")
        print(f"  {forma:16s} pico {d_val:.0%}{extra}: mismo dia {mismo} de {pareados}, "
              f"dentro de un dia {dentro} de {pareados}, maximo {f['dif_maxima']:.0f} dias")

    out = pd.DataFrame(filas)
    out.to_csv(TABLAS / "38_dilucion_acoplada.csv", index=False)
    u = out[(out.forma == "uniforme") & (out.dilucion == 0.10)].iloc[0]
    a = out[(out.forma == "acoplada_al_vcd") & (out.dilucion == 0.10)].iloc[0]
    print(f"\n  Lectura: con el mismo pico de 10%, la acoplada al VCD conserva el dia en "
          f"{a['mismo_dia']} de {a['cultivos_pareados']} y la uniforme en "
          f"{u['mismo_dia']} de {u['cultivos_pareados']}. "
          + ("La acoplada es mas benigna, que es lo esperado: su promedio es menor y "
             "concentra la correccion despues del pico de VCD, que es donde el lactato "
             "ya esta cayendo."
             if a["mismo_dia"] >= u["mismo_dia"] else
             "La acoplada es MAS severa que la uniforme del mismo pico, asi que la "
             "sensibilidad publicada subestima el efecto."))
    return out


def parte_b():
    """La puntuacion de la 3.9 contra la frecuencia observada."""
    print("\n=== B. La puntuacion de la seccion 3.9 no es una probabilidad ===")
    d = pd.read_csv(TABLAS / "28_pregunta_operativa.csv")
    # El CSV no guarda la puntuacion cultivo por cultivo, pero si el umbral de
    # cada fraccion marcada, y el umbral de la fraccion 0.50 ES la mediana de la
    # puntuacion: es el valor que deja la mitad de los cultivos arriba.
    um = d[d["fraccion_marcada"].notna()].set_index("fraccion_marcada")["umbral"]
    disc = d[d["detalle"].astype(str).str.startswith("AUC")].iloc[0]
    n, ev = int(disc["n"]), int(disc["eventos"])
    obs = ev / n
    mediana = float(um.loc[0.50])
    fila = {
        "cultivos": n,
        "siguen_produciendo": ev,
        "frecuencia_observada": round(obs, 4),
        "mediana_de_la_puntuacion": round(mediana, 4),
        "cuartil_superior": round(float(um.loc[0.25]), 4),
        "cuartil_inferior": round(float(um.loc[0.75]), 4),
        "rango_intercuartil": round(float(um.loc[0.25] - um.loc[0.75]), 4),
        "factor_mediana_sobre_observada": round(mediana / obs, 2),
    }
    print(f"  {n} cultivos, {ev} siguen produciendo el dia 7: frecuencia observada {obs:.2f}.")
    print(f"  La puntuacion tiene mediana {mediana:.4f} y su mitad central va de "
          f"{fila['cuartil_inferior']:.4f} a {fila['cuartil_superior']:.4f}, "
          f"o sea {fila['rango_intercuartil']:.4f} de ancho.")
    print(f"  La mediana es {fila['factor_mediana_sobre_observada']:.2f} veces la frecuencia "
          f"observada. La cantidad ORDENA bien (AUC {disc['valor']:.3f}) y no es una "
          f"probabilidad: leida como tal diria que casi todos los cultivos siguen "
          f"produciendo, cuando lo hacen {obs:.0%}.")
    out = pd.DataFrame([fila])
    out.to_csv(TABLAS / "38_puntuacion_operativa.csv", index=False)
    return out


def main() -> None:
    parte_a()
    parte_b()
    print("\nEscrito: outputs/tablas/38_dilucion_acoplada.csv, 38_puntuacion_operativa.csv")


if __name__ == "__main__":
    main()
