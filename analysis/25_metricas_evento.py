"""
25 - Metricas de tiempo al evento, calibracion, utilidad clinica y coeficientes.

POR QUE ESTE SCRIPT

Dos objeciones razonables al modelo de riesgo diario (scripts 12 y 15):

(a) El AUC POR FILA no es una metrica de supervivencia. Mide si, entre todas
    las filas cultivo-dia, las que son "hoy es el ultimo dia de produccion"
    tienen mas riesgo que las demas; mezcla filas del mismo cultivo y no dice
    nada sobre el ORDEN de los tiempos al evento entre cultivos. Las metricas
    propias del problema son el indice C en tiempo discreto (concordancia
    entre el tiempo al evento y la supervivencia predicha, version de Antolini
    para tiempos discretos) y el AUC dependiente del tiempo (en cada dia t,
    separar los cultivos que ya hicieron el shift de los que no).
(b) No se publican los coeficientes. Sin ellos nadie puede reproducir una
    prediccion ni criticar el modelo; la tabla de razones de momios del script
    15 no basta porque le faltan el intercepto y los valores de centrado y
    escala del preprocesamiento.

Ademas, un modelo de alarma necesita dos cosas que ningun AUC contesta:
que tan bien calibrado esta el riesgo diario (si "riesgo 20%" significa que
ocurre el 20% de las veces) y si usarlo rinde mas que las dos estrategias
triviales ("alarmar siempre" y "no alarmar nunca") en un rango de umbrales.

QUE HACE

A. DISCRIMINACION
   - AUC por fila (el que ya existia), en todas las filas y en los dias >= 4.
   - Indice C en tiempo discreto: para cada par de cultivos comparables
     (i con evento en t_i, j todavia en riesgo despues de t_i), es concordante
     si la supervivencia predicha de i en t_i es menor que la de j.
     S_c(t) = prod_{s <= t} (1 - h_s) con los riesgos diarios h fuera de fold.
   - AUC dependiente del tiempo: en cada dia t, entre los cultivos todavia en
     riesgo al empezar ese dia, separar los que hacen el shift dentro del
     horizonte (1 dia, y tambien 2 dias, que es la anticipacion pedida) de los
     que siguen en riesgo despues. El marcador es el riesgo del dia t. No se
     calcula la version "acumulada" clasica porque despues del shift el
     cultivo deja de aportar filas y su riesgo ya no se actualiza: cualquier
     F_c(t) de un cultivo que ya hizo el shift estaria congelado y la
     comparacion saldria invertida por construccion.
   Todo con el rival "solo el dia" al lado, que es el que importa.

B. CALIBRACION del riesgo diario en los dias >= 4: deciles del riesgo
   predicho contra la frecuencia observada de eventos, con intervalo de
   Wilson, mas la pendiente y el intercepto de calibracion (regresion
   logistica de la etiqueta sobre el logit del riesgo predicho: pendiente 1 e
   intercepto 0 = calibracion perfecta).

C. CURVA DE DECISION (net benefit) sobre las mismas filas:
       NB(pt) = TP/N - (FP/N) * pt/(1 - pt)
   con pt el umbral de alarma, frente a "alarmar siempre" (NB = prevalencia -
   (1 - prevalencia) * pt/(1 - pt)) y "no alarmar nunca" (NB = 0). El umbral
   pt se lee como el intercambio que acepta el operador: a pt = 0.2 esta
   dispuesto a revisar 4 cultivos de mas por cada shift anticipado.

D. COEFICIENTES del modelo final reajustado con TODOS los cultivos (no es el
   modelo de la validacion: es el que se publicaria). Para cada variable:
   coeficiente, razon de momios por rango intercuartilico, y los valores de
   centrado y escala del RobustScaler mas la mediana de imputacion, que es lo
   unico que hace falta para reproducir una prediccion a mano:

       z = intercepto + suma_j coef_j * (x_j - centro_j) / escala_j
       h = 1 / (1 + exp(-z))

   donde x_j es el valor del dia (si falta, la mediana de imputacion). Se
   incluyen los indicadores del dia del cultivo (d3..d11 y d12p; el dia 2 es
   la categoria de referencia), que son el riesgo basal y que el script 12
   quitaba de su tabla. Para esos indicadores el rango intercuartilico es 0 y
   RobustScaler deja la escala en 1, asi que su razon de momios es la del dia
   contra el dia 2. Los IC son los del script 15 (bootstrap de cultivos).

SALIDAS
   outputs/tablas/25_metricas_evento.csv      (bloques A, B y C, formato largo)
   outputs/tablas/25_coeficientes_modelo.csv  (bloque D)
   outputs/figuras/fig6_calibracion_riesgo.png  y copia en docs/figuras/

Requiere: el dataset en data/raw/ y el script 11 corrido
(outputs/tablas/etiquetas_evento_tasa.csv).

Ejecutar:  python analysis/25_metricas_evento.py
           (tarda menos de 1 min; casi todo es el bootstrap de los coeficientes)

Desarrollado por Arturo Rodriguez.
"""

import shutil
import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _comun import FIGURAS, TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
fig19 = import_module("19_figuras")   # paleta y rcParams de las figuras del repo

import matplotlib.pyplot as plt  # noqa: E402  (19_figuras ya fijo el backend Agg)

SEED = 0
DIA_MINIMO = 4
DECILES = 10
UMBRALES_NB = np.round(np.arange(0.02, 0.62, 0.02), 2)
MIN_POR_GRUPO = 5   # minimo de casos y de controles para reportar un AUC


# ------------------------------------------------------------------ A
def curvas_por_cultivo(pp: pd.DataFrame, p: np.ndarray):
    """Supervivencia discreta por cultivo y su tiempo al evento.

    S_c(t) = prod_{s <= t} (1 - h_s) con los riesgos diarios fuera de fold.
    Devuelve {cultivo: Serie S indexada por dia} y una tabla con evento y
    tiempo (dia del shift, o ultimo dia observado si esta censurado).
    """
    d = pp.assign(h=p).sort_values(["cult", "dia"])
    sup, info = {}, []
    for c, g in d.groupby("cult"):
        sup[c] = pd.Series(np.cumprod(1 - g["h"].to_numpy()),
                           index=g["dia"].to_numpy().astype(int))
        evento = bool(g["y"].sum() > 0)
        t = int(g.loc[g["y"] == 1, "dia"].iloc[0]) if evento else int(g["dia"].max())
        info.append({"cult": c, "evento": evento, "tiempo": t})
    return sup, pd.DataFrame(info).set_index("cult")


def _s_en(S: pd.Series, t: int) -> float:
    """Supervivencia predicha en el dia t (1 antes del primer dia con filas)."""
    previo = S[S.index <= t]
    return float(previo.iloc[-1]) if len(previo) else 1.0


def indice_c(sup: dict, info: pd.DataFrame):
    """Indice C en tiempo discreto (Antolini) sobre pares comparables de cultivos."""
    cult = list(info.index)
    evento = info["evento"].to_dict()
    tiempo = info["tiempo"].to_dict()
    conc = emp = comp = 0
    for i in cult:
        if not evento[i]:
            continue
        ti = tiempo[i]
        si = _s_en(sup[i], ti)
        for j in cult:
            if j == i or tiempo[j] <= ti:
                continue  # j tiene que seguir en riesgo despues de ti
            comp += 1
            sj = _s_en(sup[j], ti)
            if si < sj:
                conc += 1
            elif si == sj:
                emp += 1
    if comp == 0:
        return np.nan, 0
    return (conc + 0.5 * emp) / comp, comp


def auc_dependiente_del_tiempo(pp: pd.DataFrame, p: np.ndarray, horizonte: int = 1) -> pd.DataFrame:
    """AUC dependiente del tiempo, con el dia t como punto de prediccion.

    En cada dia t se toman SOLO los cultivos todavia en riesgo al empezar el
    dia t (los que ya hicieron el shift salieron, y por eso no se puede
    calcular un AUC "acumulado" clasico: despues del shift el cultivo deja de
    aportar filas y su riesgo no se sigue actualizando).

      horizonte = 1  casos: el shift ocurre el dia t (AUC incidente/dinamico;
                     es la misma cifra que el "AUC dentro de cada dia" del
                     script 15, aqui recalculada para publicarla junto con las
                     demas metricas de tiempo al evento).
      horizonte = 2  casos: el shift ocurre el dia t o el t+1 (anticipacion de
                     1-2 dias, que es lo que pidio la Dra. Kontoravdi).
                     Controles: siguen en riesgo despues de t+1.

    El marcador es el riesgo del dia t (h_t), que se calcula solo con datos
    hasta t: no hay truncamiento ni uso de informacion futura.
    """
    d = pp.assign(h=p)
    por_cult = {c: g.set_index("dia") for c, g in d.groupby("cult")}
    tiempos, eventos = {}, {}
    for c, g in por_cult.items():
        eventos[c] = bool(g["y"].sum() > 0)
        tiempos[c] = int(g.index[g["y"] == 1][0]) if eventos[c] else int(g.index.max())
    filas = []
    for t in range(2, max(tiempos.values()) + 1):
        en_riesgo = [c for c in por_cult if tiempos[c] >= t and t in por_cult[c].index]
        casos = [c for c in en_riesgo if eventos[c] and tiempos[c] <= t + horizonte - 1]
        controles = [c for c in en_riesgo if tiempos[c] > t + horizonte - 1]
        if len(casos) < MIN_POR_GRUPO or len(controles) < MIN_POR_GRUPO:
            continue
        orden = casos + controles
        y = np.r_[np.ones(len(casos)), np.zeros(len(controles))]
        marcador = np.array([float(por_cult[c].loc[t, "h"]) for c in orden])
        filas.append({"dia": t, "horizonte_dias": horizonte, "en_riesgo": len(en_riesgo),
                      "casos": len(casos), "controles": len(controles),
                      "auc": roc_auc_score(y, marcador)})
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ B
def wilson(exitos: int, n: int, z: float = 1.96):
    """Intervalo de Wilson para una proporcion (no degenera con 0 eventos)."""
    if n == 0:
        return (np.nan, np.nan)
    p = exitos / n
    den = 1 + z ** 2 / n
    centro = (p + z ** 2 / (2 * n)) / den
    medio = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (max(0.0, centro - medio), min(1.0, centro + medio))


def calibracion(y: np.ndarray, p: np.ndarray, grupos: int = DECILES) -> pd.DataFrame:
    """Riesgo predicho medio contra frecuencia observada, por grupos de riesgo."""
    s = pd.Series(p)
    try:
        corte = pd.qcut(s.rank(method="first"), grupos, labels=False)
    except ValueError:  # demasiados empates o muy pocas filas
        corte = pd.Series(np.zeros(len(s), dtype=int))
    filas = []
    for k, idx in pd.Series(corte).groupby(corte):
        i = idx.index.to_numpy()
        n, ev = len(i), int(y[i].sum())
        lo, hi = wilson(ev, n)
        filas.append({"grupo": int(k) + 1, "n": n, "eventos": ev,
                      "riesgo_predicho": float(np.mean(p[i])),
                      "observado": ev / n, "ic_bajo": lo, "ic_alto": hi})
    return pd.DataFrame(filas)


def pendiente_calibracion(y: np.ndarray, p: np.ndarray, iteraciones: int = 50):
    """Pendiente e intercepto de calibracion (regresion sobre el logit del riesgo).

    Se ajusta por Newton-Raphson aqui mismo, en diez lineas, y NO con
    LogisticRegression: la regresion de scikit-learn viene regularizada por
    omision (y la forma de apagar la penalizacion cambio entre versiones), lo
    que encogeria justo el coeficiente que se quiere medir. Pendiente 1 e
    intercepto 0 = calibracion perfecta.
    """
    q = np.clip(p, 1e-6, 1 - 1e-6)
    X = np.column_stack([np.ones(len(q)), np.log(q / (1 - q))])
    b = np.zeros(2)
    for _ in range(iteraciones):
        eta = X @ b
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + 1e-10 * np.eye(2)
        paso = np.linalg.solve(H, X.T @ (y - mu))
        b = b + paso
        if np.max(np.abs(paso)) < 1e-8:
            break
    return float(b[1]), float(b[0])


# ------------------------------------------------------------------ C
def curva_decision(y: np.ndarray, p: np.ndarray, umbrales=UMBRALES_NB) -> pd.DataFrame:
    """Net benefit del modelo frente a alarmar siempre y no alarmar nunca."""
    n = len(y)
    prev = y.mean()
    filas = []
    for pt in umbrales:
        alarma = p >= pt
        tp = int(np.sum(alarma & (y == 1)))
        fp = int(np.sum(alarma & (y == 0)))
        peso = pt / (1 - pt)
        filas.append({"umbral": float(pt), "alarmas": int(alarma.sum()),
                      "verdaderos_positivos": tp, "falsos_positivos": fp,
                      "nb_modelo": tp / n - (fp / n) * peso,
                      "nb_siempre": prev - (1 - prev) * peso,
                      "nb_nunca": 0.0})
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ D
def tabla_coeficientes(pp: pd.DataFrame, cols, dia) -> pd.DataFrame:
    """Modelo final con todos los cultivos: coeficientes y preprocesamiento.

    El pipeline es el del script 15 (imputacion por mediana + RobustScaler +
    regresion logistica), reajustado SIN particiones: es el modelo que se
    publicaria. Los IC vienen del bootstrap de cultivos del mismo script.
    """
    full = c15.modelo_robusto().fit(pp[cols], pp["y"])
    imp, esc, lr = full.named_steps["i"], full.named_steps["s"], full.named_steps["m"]
    tipo = {}
    for c in cols:
        if c in dia:
            tipo[c] = "indicador de dia (referencia: dia 2)"
        elif c in ("temperatura", "bajo_T_hoy", "baja_T_manana"):
            tipo[c] = "receta"
        else:
            tipo[c] = "medicion del dia"
    t = pd.DataFrame({"variable": cols,
                      "tipo": [tipo[c] for c in cols],
                      "coeficiente": lr.coef_[0],
                      "or_por_iqr": np.exp(lr.coef_[0]),
                      "centro_mediana": esc.center_,
                      "escala_iqr": esc.scale_,
                      "mediana_imputacion": imp.statistics_})
    ic = c15.razones_momios(pp, cols, cols)        # IC por bootstrap de cultivos
    t = t.merge(ic.rename_axis("variable").reset_index()[["variable", "ic_bajo", "ic_alto"]],
                on="variable", how="left")
    t["ic_excluye_1"] = (t["ic_bajo"] > 1) | (t["ic_alto"] < 1)
    intercepto = pd.DataFrame([{"variable": "intercepto", "tipo": "intercepto",
                                "coeficiente": float(lr.intercept_[0]),
                                "or_por_iqr": np.nan, "centro_mediana": np.nan,
                                "escala_iqr": np.nan, "mediana_imputacion": np.nan,
                                "ic_bajo": np.nan, "ic_alto": np.nan, "ic_excluye_1": False}])
    return pd.concat([t, intercepto], ignore_index=True)


# ------------------------------------------------------------------ figura
def figura(cal: pd.DataFrame, nb: pd.DataFrame, nombre="fig6_calibracion_riesgo.png") -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.8))

    a = ax[0]
    a.plot([0, cal["riesgo_predicho"].max() * 1.1], [0, cal["riesgo_predicho"].max() * 1.1],
           color=fig19.GRIS, lw=1, ls="--", label="calibracion perfecta")
    a.errorbar(cal["riesgo_predicho"], cal["observado"],
               yerr=[cal["observado"] - cal["ic_bajo"], cal["ic_alto"] - cal["observado"]],
               fmt="o", color=fig19.AZUL, ecolor=fig19.AZUL, elinewidth=1,
               capsize=2, ms=4, label=f"deciles de riesgo (dias >= {DIA_MINIMO})")
    a.set_xlabel("riesgo diario predicho")
    a.set_ylabel("frecuencia observada del shift")
    a.set_title("Calibracion del riesgo diario", loc="left")
    a.legend(frameon=False, fontsize=8)

    b = ax[1]
    b.plot(nb["umbral"], nb["nb_modelo"], color=fig19.AZUL, lw=1.6, label="modelo de riesgo")
    b.plot(nb["umbral"], nb["nb_siempre"], color=fig19.NARANJA, lw=1.2, label="alarmar siempre")
    b.plot(nb["umbral"], nb["nb_nunca"], color=fig19.GRIS, lw=1.2, ls="--", label="no alarmar nunca")
    b.set_ylim(min(-0.02, nb["nb_modelo"].min() - 0.01), max(nb["nb_modelo"].max(), 0.01) * 1.25)
    b.set_xlabel("umbral de alarma")
    b.set_ylabel("beneficio neto")
    b.set_title("Curva de decision", loc="left")
    b.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    salida = FIGURAS / nombre
    fig.savefig(salida)
    plt.close(fig)
    destino = FIGURAS.parents[1] / "docs" / "figuras"
    destino.mkdir(parents=True, exist_ok=True)
    shutil.copy(salida, destino / nombre)
    return destino / nombre


def main() -> None:
    raw = cargar("Raw Data")          # avisa claro si falta el dataset
    archivo_et = TABLAS / "etiquetas_evento_tasa.csv"
    if not archivo_et.exists():
        raise FileNotFoundError(
            f"No esta {archivo_et}.\nCorre antes: python analysis/11_definicion_final.py"
        )
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(archivo_et, index_col="cult")

    pp = est.persona_periodo(raw_l, et, adelanto=1)
    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    m3 = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]
    print(f"{len(pp)} filas, {pp['cult'].nunique()} cultivos, {int(pp['y'].sum())} eventos")

    p0 = c15.predicciones_fuera_de_fold(pp, dia)
    p3 = c15.predicciones_fuera_de_fold(pp, m3)
    y = pp["y"].to_numpy()
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()

    print("\n=== A. Discriminacion ===")
    sup3, info = curvas_por_cultivo(pp, p3)
    sup0, _ = curvas_por_cultivo(pp, p0)
    c3, pares = indice_c(sup3, info)
    c0, _ = indice_c(sup0, info)
    auc_fila, auc_fila4 = roc_auc_score(y, p3), roc_auc_score(y[tarde], p3[tarde])
    auc0_fila4 = roc_auc_score(y[tarde], p0[tarde])
    print(f"AUC por fila: {auc_fila:.3f} (todas) | {auc_fila4:.3f} (dias >= {DIA_MINIMO}); "
          f"solo dia {auc0_fila4:.3f}")
    print(f"indice C en tiempo discreto: M3 {c3:.3f} | solo dia {c0:.3f} ({pares} pares comparables)")
    td = pd.concat([auc_dependiente_del_tiempo(pp, p3, h) for h in (1, 2)], ignore_index=True)
    print("AUC dependiente del tiempo (cultivos en riesgo ese dia, marcador = riesgo del dia):")
    print(td.round(3).to_string(index=False))

    print("\n=== B. Calibracion (dias >= 4) ===")
    cal = calibracion(y[tarde], p3[tarde])
    pend, inter = pendiente_calibracion(y[tarde], p3[tarde])
    print(cal.round(3).to_string(index=False))
    print(f"pendiente de calibracion {pend:.2f} (1 = perfecta), intercepto {inter:+.2f} (0 = perfecto)")

    print("\n=== C. Curva de decision (dias >= 4) ===")
    nb = curva_decision(y[tarde], p3[tarde])
    util = nb[(nb["nb_modelo"] > nb["nb_siempre"]) & (nb["nb_modelo"] > 0)]
    print(nb[nb["umbral"].isin([0.1, 0.2, 0.3, 0.4, 0.5])].round(4).to_string(index=False))
    if len(util):
        print(f"el modelo rinde mas que las dos estrategias triviales entre los umbrales "
              f"{util['umbral'].min():.2f} y {util['umbral'].max():.2f}")
    else:
        print("el modelo NO supera a las dos estrategias triviales en ningun umbral probado")

    # ---- salida larga con los tres bloques
    filas = [
        {"bloque": "discriminacion", "detalle": "AUC por fila, todas las filas",
         "n": len(pp), "eventos": int(y.sum()), "valor": auc_fila},
        {"bloque": "discriminacion", "detalle": f"AUC por fila, dias >= {DIA_MINIMO}",
         "n": int(tarde.sum()), "eventos": int(y[tarde].sum()), "valor": auc_fila4},
        {"bloque": "discriminacion", "detalle": f"AUC por fila, solo el dia, dias >= {DIA_MINIMO}",
         "n": int(tarde.sum()), "eventos": int(y[tarde].sum()), "valor": auc0_fila4},
        {"bloque": "discriminacion", "detalle": "indice C en tiempo discreto, M3",
         "n": pares, "eventos": int(info["evento"].sum()), "valor": c3},
        {"bloque": "discriminacion", "detalle": "indice C en tiempo discreto, solo el dia",
         "n": pares, "eventos": int(info["evento"].sum()), "valor": c0},
    ]
    for _, r in td.iterrows():
        filas.append({"bloque": "auc_dependiente_del_tiempo",
                      "detalle": f"dia {int(r['dia'])}, horizonte {int(r['horizonte_dias'])} dia(s)",
                      "n": int(r["casos"] + r["controles"]),
                      "eventos": int(r["casos"]), "valor": r["auc"]})
    for _, r in cal.iterrows():
        filas.append({"bloque": "calibracion", "detalle": f"decil {int(r['grupo'])}",
                      "n": int(r["n"]), "eventos": int(r["eventos"]),
                      "riesgo_predicho": r["riesgo_predicho"], "observado": r["observado"],
                      "ic_bajo": r["ic_bajo"], "ic_alto": r["ic_alto"]})
    filas += [{"bloque": "calibracion", "detalle": "pendiente de calibracion",
               "n": int(tarde.sum()), "eventos": int(y[tarde].sum()), "valor": pend},
              {"bloque": "calibracion", "detalle": "intercepto de calibracion",
               "n": int(tarde.sum()), "eventos": int(y[tarde].sum()), "valor": inter}]
    for _, r in nb.iterrows():
        filas.append({"bloque": "curva_decision", "detalle": f"umbral {r['umbral']:.2f}",
                      "n": int(tarde.sum()), "eventos": int(y[tarde].sum()),
                      "alarmas": int(r["alarmas"]), "nb_modelo": r["nb_modelo"],
                      "nb_siempre": r["nb_siempre"], "nb_nunca": r["nb_nunca"]})
    met = pd.DataFrame(filas)
    met.round(5).to_csv(TABLAS / "25_metricas_evento.csv", index=False)

    print("\n=== D. Coeficientes del modelo final (todos los cultivos) ===")
    coef = tabla_coeficientes(pp, m3, dia)
    coef.round(5).to_csv(TABLAS / "25_coeficientes_modelo.csv", index=False)
    print(coef[["variable", "tipo", "coeficiente", "or_por_iqr", "ic_bajo", "ic_alto"]]
          .round(3).to_string(index=False))
    print("\nPara reproducir una prediccion a mano: z = intercepto + suma coef*(x - centro)/escala, "
          "h = 1/(1+exp(-z)); los faltantes se sustituyen por mediana_imputacion.")

    ruta = figura(cal, nb)
    print(f"\nTablas en {TABLAS}: 25_metricas_evento.csv y 25_coeficientes_modelo.csv")
    print(f"Figura en {FIGURAS / 'fig6_calibracion_riesgo.png'} | copia para el README en {ruta}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
