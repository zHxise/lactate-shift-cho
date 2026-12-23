"""
31 - El benchmark con participantes ajenos.

POR QUE ESTE SCRIPT

La objecion central de la ultima ronda de revision, hecha por cuatro revisores
por separado: el articulo se titula "benchmarking" y el protocolo nunca se
aplica a ningun modelo que no sea el propio. Un benchmark con un solo
participante no es un benchmark.

Este script pone a competir, bajo el MISMO protocolo congelado (evento con
censura en tiempo discreto, StratifiedGroupKFold 5x5 agrupado por cultivo,
semilla 0, IC por bootstrap de cultivos), las hipotesis publicadas sobre que
anticipa el lactate shift. Cada una se implementa como una version REDUCIDA
con las variables que este conjunto tiene; no es el modelo de esos autores,
es su SENAL evaluada aqui. Eso se declara como limitacion y no se disimula:
ninguno de esos grupos publico codigo que se pueda correr sobre estos datos,
y sus variables de entrada (regimen de alimentacion, oxigeno disuelto medido,
transcriptoma) no estan todas aqui.

Participantes:
  B0  Calendario solo                          referencia del protocolo
  B1  Zalai et al. (2015)        receta de pH y temperatura
  B2  Li et al. (2026)           pH y su cambio diario (su senal de deteccion)
  B3  Okamura et al. (2024a)     oxigeno y agotamiento de glutamina
  B4  Kotidis et al. (2019)      freno por el propio lactato
  B5  Sietaram et al. (2025)     umbral de glucosa
  B6  Torres et al. (2024)       agotamiento de glutamina
  B7  Ben Yahia et al. (2016)    quiebre lineal segmentado de la trayectoria
  B8  Este trabajo, 4 variables  dia, VCD, cambio de VCD, pH
  B9  Este trabajo, 23 variables modelo completo

B7 es el unico que no es una regresion de riesgo: se reimplementa de verdad.
Para cada cultivo y cada dia d, se ajusta por minimos cuadrados un modelo de
dos rectas al lactato de los dias 1..d, con el quiebre buscado en una rejilla,
y el puntaje de riesgo es el dia del quiebre estimado leido al reves (cuanto
mas cerca queda el quiebre, mayor el riesgo). Solo usa datos hasta hoy, igual
que todos los demas.

Las metricas son las mismas para todos, que es el punto del protocolo:
AUC en los dias >= 4, AUC dentro del dia fuera de fold, AUC dentro del dia con
todos los datos, el sesgo de exclusion como la diferencia entre las dos, y
eventos por parametro.

SALIDA
   outputs/tablas/31_benchmark_externos.csv
   outputs/tablas/31_benchmark_difs.csv

Ejecutar:  python analysis/31_benchmark_externos.py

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
s27 = import_module("27_parsimonia_y_rivales")

SEED = 0
N_BOOT = 300
DIA_MINIMO = 4


def quiebre_segmentado(dias: np.ndarray, valores: np.ndarray) -> float:
    """Dia del quiebre de dos rectas ajustadas al lactato observado hasta hoy.

    Ben Yahia et al. (2016) localizan los puntos de quiebre metabolicos de un
    fed-batch de CHO con modelos lineales segmentados. Aqui se reimplementa esa
    idea con lo unico que hay en este conjunto: la serie de lactato. Para cada
    quiebre candidato k se ajusta y = a + b*t + c*max(t-k, 0) y se queda el k
    con menor suma de cuadrados. Devuelve ese k. Si hay menos de cuatro puntos
    no hay quiebre que estimar y devuelve NaN.
    """
    m = np.isfinite(valores)
    t, y = dias[m].astype(float), valores[m].astype(float)
    if len(t) < 4:
        return np.nan
    mejor, mejor_sse = np.nan, np.inf
    for k in np.arange(t.min() + 1, t.max(), 0.5):
        X = np.column_stack([np.ones_like(t), t, np.maximum(t - k, 0.0)])
        beta, res, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        if rank < 3:
            continue
        sse = float(np.sum((y - X @ beta) ** 2))
        # solo cuenta como quiebre si la segunda recta baja respecto de la primera
        if beta[2] < 0 and sse < mejor_sse:
            mejor, mejor_sse = float(k), sse
    if not np.isfinite(mejor):
        # sin quiebre a la baja: el cultivo todavia sube, riesgo minimo
        return float(t.max() + 10.0)
    return mejor


def puntaje_ben_yahia(pp: pd.DataFrame, lac_serie: pd.Series) -> np.ndarray:
    """Riesgo diario segun el quiebre extrapolado, solo con datos hasta hoy."""
    p = np.full(len(pp), np.nan)
    for i, (cult, dia) in enumerate(zip(pp["cult"], pp["dia"])):
        hist = lac_serie.loc[cult]
        hist = hist[hist.index <= dia]
        k = quiebre_segmentado(hist.index.to_numpy(), hist.to_numpy())
        if not np.isfinite(k):
            p[i] = 0.0
        else:
            # cuanto mas cerca el quiebre del dia de hoy, mayor el riesgo
            p[i] = 1.0 / (1.0 + max(k - dia, 0.0))
    return p


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = est.persona_periodo(raw_l, et, adelanto=1).sort_values(["cult", "dia"]).reset_index(drop=True)

    pp["dph"] = pp.groupby("cult")["ph"].diff()
    pp["dglutamina"] = pp.groupby("cult")["glutamina"].diff()
    pp["dglucosa"] = pp.groupby("cult")["glucosa"].diff()
    pp["dpo2"] = pp.groupby("cult")["po2"].diff()
    lac = raw_l.sort_values("day").set_index(["cult", "day"])["[Lactate]"]
    pp["lactato"] = [lac.get((c, d), np.nan) for c, d in zip(pp["cult"], pp["dia"])]
    pp["lactato"] = pp.groupby("cult")["lactato"].ffill()
    pp["dlactato"] = pp.groupby("cult")["lactato"].diff()

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    mediciones = list(est.MEDICIONES.values()) + ["dvcd"]

    participantes = {
        "B0_calendario (referencia del protocolo)": dia,
        "B1_Zalai2015_receta_pH_T": dia + receta,
        "B2_Li2026_pH": dia + ["ph", "dph"],
        "B3_Okamura2024a_O2_glutamina": dia + ["po2", "dpo2", "glutamina", "dglutamina"],
        "B4_Kotidis2019_freno_lactato": dia + ["lactato", "dlactato"],
        "B5_Sietaram2025_glucosa": dia + ["glucosa", "dglucosa"],
        "B6_Torres2024_glutamina": dia + ["glutamina", "dglutamina"],
        "B8_este_trabajo_4var": dia + ["vcd", "dvcd", "ph"],
        "B9_este_trabajo_23var": dia + receta + mediciones,
    }

    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    y = pp["y"].to_numpy()
    n_ev = int(y.sum())
    pp4 = pp[tarde].reset_index(drop=True)

    pred = {k: c15.predicciones_fuera_de_fold(pp, v) for k, v in participantes.items()}
    dentro = {k: c15.modelo_robusto().fit(pp[v], pp["y"]).predict_proba(pp[v])[:, 1]
              for k, v in participantes.items()}

    # B7 no se ajusta: es una regla, asi que no tiene version fuera de fold ni
    # dentro de muestra distintas. Se evalua la misma serie en las dos columnas.
    lac_serie = lac.copy()
    p7 = puntaje_ben_yahia(pp, lac_serie)
    pred["B7_BenYahia2016_quiebre_segmentado"] = p7
    dentro["B7_BenYahia2016_quiebre_segmentado"] = p7
    participantes["B7_BenYahia2016_quiebre_segmentado"] = []  # 0 parametros ajustados

    orden = ["B0_calendario (referencia del protocolo)", "B1_Zalai2015_receta_pH_T",
             "B2_Li2026_pH", "B3_Okamura2024a_O2_glutamina", "B4_Kotidis2019_freno_lactato",
             "B5_Sietaram2025_glucosa", "B6_Torres2024_glutamina",
             "B7_BenYahia2016_quiebre_segmentado", "B8_este_trabajo_4var",
             "B9_este_trabajo_23var"]

    filas = []
    for k in orden:
        cols = participantes[k]
        npar = len(cols) + 1 if cols else 0
        p = pred[k]
        comun, _ = s27.auc_dentro_del_dia(pp4, p[tarde])
        ic = s27.ic_auc_dentro_del_dia(pp4, p[tarde])
        todos, _ = s27.auc_dentro_del_dia(pp4, dentro[k][tarde])
        filas.append({
            "participante": k,
            "n_parametros": npar,
            "eventos_por_parametro": round(n_ev / npar, 2) if npar else np.nan,
            "auc_dia4mas": roc_auc_score(y[tarde], p[tarde]),
            "auc_dentro_del_dia_fuera_de_fold": comun,
            "ic_bajo": ic[0], "ic_alto": ic[1],
            "auc_dentro_del_dia_todos_los_datos": todos,
            "sesgo_de_exclusion": todos - comun,
        })
    res = pd.DataFrame(filas)

    ref = "B9_este_trabajo_23var"
    difs = []
    for k in orden:
        if k == ref:
            continue
        _, ic = c15.bootstrap_auc(pp4, pred[k][tarde], pred[ref][tarde], n=N_BOOT)
        d = roc_auc_score(y[tarde], pred[ref][tarde]) - roc_auc_score(y[tarde], pred[k][tarde])
        difs.append({"comparacion": f"{ref} - {k}", "dif_auc_dia4mas": d,
                     "ic_bajo": ic[0], "ic_alto": ic[1],
                     "ic_excluye_0": bool(ic[0] > 0 or ic[1] < 0)})
    difs = pd.DataFrame(difs)

    print(f"{len(pp)} filas, {pp['cult'].nunique()} cultivos, {n_ev} eventos\n")
    print("=== Benchmark: hipotesis publicadas bajo el mismo protocolo congelado ===")
    print(res.round(4).to_string(index=False))
    print("\n=== Diferencias contra el modelo completo (IC 95%, bootstrap de cultivos) ===")
    print(difs.round(4).to_string(index=False))

    res.round(5).to_csv(TABLAS / "31_benchmark_externos.csv", index=False)
    difs.round(5).to_csv(TABLAS / "31_benchmark_difs.csv", index=False)
    print(f"\nEscrito en {TABLAS}/31_benchmark_externos.csv y 31_benchmark_difs.csv")


if __name__ == "__main__":
    main()
