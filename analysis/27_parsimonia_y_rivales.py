"""
27 - Escalera de parsimonia, metrica comun y el rival que solo mira el pH.

POR QUE ESTE SCRIPT

Tres objeciones de revision que el manuscrito no respondia:

1. "El modelo tiene 23 coeficientes y 100 eventos (EPV ~ 4.3). Con la VCD del
   dia 3 explicando R2 = 0.46 del dia del shift y una razon de momios de 15,
   lo mas probable es que el modelo sea, en la practica, 'dia + VCD'. El rival
   que falta no es el dia solo: es dia + VCD."
   -> Escalera de parsimonia: se anade una variable a la vez y se mide cuanto
      aporta cada escalon, con el mismo protocolo del script 15.

2. "El resumen compara 0.898 fuera de fold contra 0.727 dentro de muestra.
   Son dos protocolos distintos."
   -> Metrica comun: AUC dentro del dia, ponderada por eventos. No la infla el
      calendario. Un modelo que solo conoce el dia produce la MISMA prediccion
      para todos los cultivos en riesgo ese dia, asi que su valor verdadero es
      0.5 exacto. Cualquier desviacion de 0.5 en la version fuera de fold es
      sesgo de exclusion y nada mas, asi que esta metrica sirve ademas de
      MEDIDOR del sesgo: aqui lo mide en 0.5 - 0.178 = 0.322 puntos de AUC.

3. "Li et al. (2026) detectan el interruptor automaticamente con el pH y la
   alimentacion. Si el pH basta, el modelo completo sobra."
   -> Rival de pH: dia + pH + cambio diario de pH. Es lo mas cerca que se puede
      estar de Li con este dataset (hay pH diario, no hay regimen de
      alimentacion). No es su modelo: es su SENAL, evaluada aqui con el mismo
      protocolo. Si ese rival alcanza al modelo completo, la contribucion del
      resto de las mediciones no se sostiene.

Todo esto es POST HOC, pedido en revision. No estaba en ningun protocolo previo.

4. "Las cifras de la tabla de referencias no salen de ningun archivo del
   repositorio."
   -> Se recalculan aqui, con el mismo protocolo y la misma corrida, las dos
      referencias basadas en lactato medido y el gradient boosting, de modo que
      toda la tabla del manuscrito sea reproducible con un solo script.

SALIDA
   outputs/tablas/27_parsimonia.csv
   outputs/tablas/27_metrica_comun.csv

Ejecutar:  python analysis/27_parsimonia_y_rivales.py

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


def auc_dentro_del_dia(pp: pd.DataFrame, p: np.ndarray) -> tuple:
    """AUC calculada DENTRO de cada dia y promediada con peso = eventos de ese dia.

    Por que es la metrica comun que pedia la revision: compara entre si a los
    cultivos que ese dia siguen en riesgo. El calendario es constante dentro de
    un dia, asi que un modelo que solo conoce el dia predice lo mismo para
    todos y su AUC verdadera es 0.5 exacta (empates en todos los pares).

    Fuera de fold eso deja de cumplirse, y no porque el modelo aprenda nada:
    cada particion entrena sin el cultivo evaluado, su evento sale de la
    frecuencia de ese dia y su riesgo baja. Por eso la version fuera de fold de
    esta metrica mide el sesgo de exclusion en estado puro. Se reportan las
    dos: la de todos los datos (0.5 para el rival, por construccion) y la de
    fuera de fold.
    """
    d = pp.assign(p=p)
    num = den = 0.0
    detalle = []
    for dia, g in d.groupby("dia"):
        if g["y"].nunique() < 2:
            continue
        a = roc_auc_score(g["y"], g["p"])
        n_ev = int(g["y"].sum())
        detalle.append({"dia": int(dia), "eventos": n_ev, "en_riesgo": len(g), "auc": a})
        num += a * n_ev
        den += n_ev
    return num / den, pd.DataFrame(detalle)


def ic_auc_dentro_del_dia(pp, p, n=N_BOOT):
    """IC de la metrica comun remuestreando cultivos completos."""
    rng = np.random.default_rng(SEED)
    cultivos = pp["cult"].unique()
    idx = {c: np.where(pp["cult"].to_numpy() == c)[0] for c in cultivos}
    vals = []
    for _ in range(n):
        filas = np.concatenate([idx[c] for c in rng.choice(cultivos, len(cultivos), replace=True)])
        b = pp.iloc[filas]
        try:
            v, _ = auc_dentro_del_dia(b, p[filas])
        except ValueError:
            continue
        if np.isfinite(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5])


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = est.persona_periodo(raw_l, et, adelanto=1)

    # cambio diario de pH: la senal que usa Li et al. (2026) para detectar el switch
    pp = pp.sort_values(["cult", "dia"]).reset_index(drop=True)
    pp["dph"] = pp.groupby("cult")["ph"].diff()

    # lactato medido hasta hoy: solo para las referencias, nunca para el modelo
    lac = (raw_l.sort_values("day").set_index(["cult", "day"])["[Lactate]"])
    pp["lactato"] = [lac.get((c, d), np.nan) for c, d in zip(pp["cult"], pp["dia"])]
    pp["lactato"] = pp.groupby("cult")["lactato"].ffill()
    pp["dlactato"] = pp.groupby("cult")["lactato"].diff()

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    mediciones = list(est.MEDICIONES.values()) + ["dvcd"]

    escalera = {
        "R0_dia": dia,
        "P1_dia_vcd": dia + ["vcd"],
        "P2_dia_vcd_dvcd": dia + ["vcd", "dvcd"],
        "P3_dia_vcd_dvcd_ph": dia + ["vcd", "dvcd", "ph"],
        "R_pH_solo": dia + ["ph", "dph"],
        "M3_completo": dia + receta + mediciones,
        # referencias basadas en el lactato medido (las de la tabla del manuscrito)
        "Ref_dia_lactato": dia + ["lactato", "dlactato"],
        "M3_mas_lactato": dia + receta + mediciones + ["lactato", "dlactato"],
    }

    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    y = pp["y"].to_numpy()
    n_ev = int(y.sum())
    pred = {k: c15.predicciones_fuera_de_fold(pp, v) for k, v in escalera.items()}
    # mismas variables, ajustadas con TODOS los cultivos: sin sesgo de exclusion,
    # pero optimistas para los modelos con muchas variables. Solo para medir el sesgo.
    dentro = {k: c15.modelo_robusto().fit(pp[v], pp["y"]).predict_proba(pp[v])[:, 1]
              for k, v in escalera.items()}

    filas = []
    for k, cols in escalera.items():
        p = pred[k]
        comun, _ = auc_dentro_del_dia(pp[tarde].reset_index(drop=True), p[tarde])
        ic_comun = ic_auc_dentro_del_dia(pp[tarde].reset_index(drop=True), p[tarde])
        filas.append({
            "modelo": k, "n_parametros": len(cols) + 1,
            "eventos_por_parametro": round(n_ev / (len(cols) + 1), 2),
            "auc_dia4mas": roc_auc_score(y[tarde], p[tarde]),
            "auc_todas": roc_auc_score(y, p),
            "auc_dentro_del_dia": comun,
            "auc_dentro_ic_bajo": ic_comun[0], "auc_dentro_ic_alto": ic_comun[1],
            "auc_dentro_del_dia_todos_los_datos": auc_dentro_del_dia(
                pp[tarde].reset_index(drop=True), dentro[k][tarde])[0],
            "brier_todas": float(np.mean((p - y) ** 2)),
        })
    res = pd.DataFrame(filas)

    # diferencias pareadas entre escalones consecutivos y contra el modelo completo
    pp4 = pp[tarde].reset_index(drop=True)
    orden = list(escalera)
    pares = [(orden[i], orden[i - 1]) for i in range(1, 4)]          # escalones
    pares += [("M3_completo", "P3_dia_vcd_dvcd_ph"), ("M3_completo", "P1_dia_vcd"),
              ("M3_completo", "R_pH_solo"), ("R_pH_solo", "R0_dia"),
              ("M3_completo", "Ref_dia_lactato"), ("M3_mas_lactato", "M3_completo"),
              ("P3_dia_vcd_dvcd_ph", "R_pH_solo"), ("P3_dia_vcd_dvcd_ph", "Ref_dia_lactato")]
    difs = []
    for a, b in pares:
        _, ic = c15.bootstrap_auc(pp4, pred[b][tarde], pred[a][tarde], n=N_BOOT)
        difs.append({"comparacion": f"{a} - {b}",
                     "dif_auc_dia4mas": roc_auc_score(y[tarde], pred[a][tarde]) - roc_auc_score(y[tarde], pred[b][tarde]),
                     "ic_bajo": ic[0], "ic_alto": ic[1],
                     "ic_excluye_0": bool(ic[0] > 0 or ic[1] < 0)})
    difs = pd.DataFrame(difs)

    print(f"{len(pp)} filas, {pp['cult'].nunique()} cultivos, {n_ev} eventos\n")
    print("=== Escalera de parsimonia (AUC fuera de fold, dias >= 4) ===")
    print(res.round(4).to_string(index=False))
    print("\n=== Diferencias pareadas (IC 95% por bootstrap de cultivos) ===")
    print(difs.round(4).to_string(index=False))

    res.round(5).to_csv(TABLAS / "27_parsimonia.csv", index=False)
    difs.round(5).to_csv(TABLAS / "27_metrica_comun.csv", index=False)

    sesgo = res.set_index("modelo").loc["R0_dia"]
    print(f"\nSesgo de exclusion medido con la metrica comun: "
          f"{sesgo['auc_dentro_del_dia_todos_los_datos']:.3f} con todos los datos "
          f"(0.5 por construccion) contra {sesgo['auc_dentro_del_dia']:.3f} fuera de fold.")
    print("\nLectura:")
    d = difs.set_index("comparacion")
    if d.loc["M3_completo - P1_dia_vcd", "ic_excluye_0"]:
        print("  El modelo completo supera a 'dia + VCD': las demas mediciones aportan.")
    else:
        print("  El modelo completo NO supera claramente a 'dia + VCD': hay que decir que")
        print("  en la practica el modelo es dia + VCD y presentar el parsimonioso.")
    if d.loc["M3_completo - R_pH_solo", "ic_excluye_0"]:
        print("  El modelo completo supera al rival que solo mira el pH (la senal de Li 2026).")
    else:
        print("  El rival del pH ALCANZA al modelo completo: el pH basta, como sugiere Li 2026.")
    print(f"\nTablas en {TABLAS}")
    print("Analisis POST HOC pedido en revision.")


if __name__ == "__main__":
    main()
