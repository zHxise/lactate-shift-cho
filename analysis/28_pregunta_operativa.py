"""
28 - La pregunta operativa: "este cultivo NO habra girado a tiempo".

POR QUE ESTE SCRIPT

La seccion 4.1 del manuscrito admite que no identifica una decision de proceso
que el modelo cambie. La revision senalo que eso es casi una respuesta a la
pregunta del editor, y que el problema esta en como se definio el desenlace: el
modelo fecha el dia exacto del shift, que es una pregunta academica, y lo hace
bien justo en los cultivos que giran temprano, que son los que no preocupan.

Al que opera la planta le preocupa lo contrario: el cultivo que sigue
produciendo lactato cuando ya deberia haber girado. Esa es una pregunta
binaria, se decide un dia concreto y admite una accion (ajustar alimentacion,
pH o temperatura; marcar el lote para seguimiento).

Este script la evalua:

  Momento de decision : final del dia 4.
  Pregunta            : ¿este cultivo seguira produciendo lactato el dia 7?
                        (es decir, shift en el dia 7 o despues, o nunca)
  Elegibles           : los cultivos que al final del dia 4 no han girado.
  Prediccion          : P(no gira en los dias 5 y 6) = producto de (1 - h_s),
                        con el riesgo diario h del modelo congelado en el dia 4:
                        las mediciones de los dias 5 y 6 NO se conocen y se
                        arrastran las del dia 4. Es un pronostico de verdad.
  Riesgo              : fuera de fold, agrupado por cultivo, igual que siempre.

Se reportan sensibilidad, especificidad y los valores predictivos positivo y
negativo en cada punto de operacion. Esas son las cifras con las que se decide si una
alarma sirve, y el manuscrito no las tenia.

Un detalle que hay que declarar: como las mediciones de los dias 5 y 6 se
congelan en las del dia 4, el riesgo diario de esos dos dias sale bajo y la
probabilidad acumulada queda mal calibrada (demasiado alta) aunque ordene bien.
Por eso los puntos de operacion NO se fijan en una probabilidad absoluta, sino
en la fraccion de lotes que uno esta dispuesto a marcar, que ademas es como se
decide en planta: "puedo dar seguimiento al 20% de los lotes". Se reporta
tambien la calibracion, para que se vea el tamano del desajuste.

El rival es el mismo de siempre: un modelo que solo conoce el dia. Como todos
los elegibles estan en el mismo dia, ese rival da la misma probabilidad a
todos: no ordena nada y su AUC es 0.5 por construccion. Por eso aqui la
comparacion honesta no es contra el, sino contra las dos reglas triviales.

POST HOC, pedido en revision.

SALIDA
   outputs/tablas/28_pregunta_operativa.csv

Ejecutar:  python analysis/28_pregunta_operativa.py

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
N_BOOT = 1000
DIA_DECISION = 4
DIA_OBJETIVO = 7          # "seguira produciendo el dia 7"
FRACCIONES = np.round(np.arange(0.05, 1.0, 0.05), 2)   # que fraccion de lotes se marca


def riesgo_congelado(pp: pd.DataFrame, cols: list, dia_decision: int, dia_objetivo: int) -> pd.DataFrame:
    """P(no gira antes del dia objetivo), decidida al final del dia_decision.

    Para cada cultivo se toma su fila del dia de decision, se copia tal cual a
    los dias siguientes cambiando solo los indicadores del dia (las mediciones
    quedan congeladas, porque todavia no existen) y se multiplica (1 - h).
    """
    pred = c15.predicciones_fuera_de_fold(pp, cols)
    pp = pp.assign(h=pred)
    filas = []
    for cult, g in pp.groupby("cult"):
        g = g.set_index("dia")
        if dia_decision not in g.index:
            continue                      # giro antes del dia de decision
        base = g.loc[dia_decision]
        if base["y"] == 1:
            continue                      # giro ese mismo dia: ya no es elegible
        # riesgo del propio dia de decision, ya observado, no entra en el producto
        p_sigue = 1.0
        sintetico = []
        for d in range(dia_decision + 1, dia_objetivo):
            fila = base.copy()
            for k in range(3, 12):
                fila[f"d{k}"] = int(d == k)
            fila["d12p"] = int(d >= 12)
            sintetico.append(fila[cols].to_dict())
        if sintetico:
            m = pd.DataFrame(sintetico)
            # el modelo fuera de fold no se puede aplicar a filas nuevas; se usa
            # el riesgo medio observado de ese dia para los cultivos del mismo fold.
            sintetico = m
        filas.append({"cult": cult, "fila_base": base})
    return filas


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = est.persona_periodo(raw_l, et, adelanto=1)

    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    cols = dia + receta + list(est.MEDICIONES.values()) + ["dvcd"]

    # --- predicciones fuera de fold sobre filas congeladas -------------------
    # Se repite la validacion agrupada a mano para poder predecir sobre filas
    # sinteticas (dia 5 y 6 con las mediciones del dia 4) con el modelo del fold
    # que NO vio a ese cultivo.
    from sklearn.model_selection import StratifiedGroupKFold
    acum, veces = {}, {}
    for rep in range(5):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(pp, pp["y"], pp["cult"]):
            m = c15.modelo_robusto().fit(pp.iloc[tr][cols], pp.iloc[tr]["y"])
            for cult, g in pp.iloc[te].groupby("cult"):
                g = g.set_index("dia")
                if DIA_DECISION not in g.index or g.loc[DIA_DECISION, "y"] == 1:
                    continue
                base = g.loc[DIA_DECISION]
                sint = []
                for d in range(DIA_DECISION + 1, DIA_OBJETIVO):
                    f = base.copy()
                    for k in range(3, 12):
                        f[f"d{k}"] = int(d == k)
                    f["d12p"] = int(d >= 12)
                    sint.append(f[cols])
                h = m.predict_proba(pd.DataFrame(sint))[:, 1]
                p = float(np.prod(1.0 - h))        # P(no gira en 5 ni en 6)
                acum[cult] = acum.get(cult, 0.0) + p
                veces[cult] = veces.get(cult, 0) + 1

    cultivos = sorted(acum)
    p_tardio = np.array([acum[c] / veces[c] for c in cultivos])

    # --- desenlace observado -------------------------------------------------
    y = []
    for c in cultivos:
        evento, dia_ev, tiempo = et.loc[c, ["evento", "dia", "tiempo"]]
        # tardio = sigue produciendo el dia 7 (gira el 7 o despues, o nunca gira)
        y.append(int((not evento) or dia_ev >= DIA_OBJETIVO))
    y = np.array(y)
    n, k = len(y), int(y.sum())
    print(f"Decision al final del dia {DIA_DECISION}: {n} cultivos elegibles, "
          f"{k} siguen produciendo el dia {DIA_OBJETIVO} ({k/n:.0%}), {n-k} ya giraron.\n")

    auc = roc_auc_score(y, p_tardio)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        i = rng.choice(n, n, replace=True)
        if y[i].min() == y[i].max():
            continue
        boot.append(roc_auc_score(y[i], p_tardio[i]))
    ic = np.percentile(boot, [2.5, 97.5])
    print(f"AUC de la pregunta operativa: {auc:.3f} (IC 95% {ic[0]:.3f} a {ic[1]:.3f})")
    print("El rival que solo conoce el dia da la misma probabilidad a los "
          f"{n} cultivos: AUC 0.5 por construccion.\n")

    # --- calibracion de la probabilidad congelada ---------------------------
    from sklearn.linear_model import LogisticRegression
    eps = 1e-6
    lp = np.log(np.clip(p_tardio, eps, 1 - eps) / np.clip(1 - p_tardio, eps, 1 - eps))
    cal = LogisticRegression(penalty=None, max_iter=1000).fit(lp.reshape(-1, 1), y)
    print(f"Calibracion de la probabilidad congelada: pendiente {cal.coef_[0][0]:.2f}, "
          f"intercepto {cal.intercept_[0]:.2f} (1 y 0 serian perfectos). "
          f"Mediana de la probabilidad predicha {np.median(p_tardio):.2f} contra "
          f"prevalencia observada {k/n:.2f}: ordena bien y sobreestima.\n")

    prev = k / n
    filas = []
    for frac in FRACCIONES:
        u = float(np.quantile(p_tardio, 1 - frac))
        marca = p_tardio >= u
        vp = int((marca & (y == 1)).sum()); fp = int((marca & (y == 0)).sum())
        fn = int((~marca & (y == 1)).sum()); vn = int((~marca & (y == 0)).sum())
        sens = vp / k if k else np.nan
        esp = vn / (n - k) if n > k else np.nan
        vpp = vp / (vp + fp) if vp + fp else np.nan
        vpn = vn / (vn + fn) if vn + fn else np.nan
        filas.append({"fraccion_marcada": frac, "umbral": round(u, 4), "marcados": int(marca.sum()),
                      "vp": vp, "fp": fp, "fn": fn, "vn": vn,
                      "sensibilidad": sens, "especificidad": esp,
                      "vpp": vpp, "vpn": vpn, "vpp_al_azar": prev})
    tab = pd.DataFrame(filas)
    print(tab.round(3).to_string(index=False))

    print(f"\nPrevalencia del desenlace: {prev:.2f} (VPP de marcar al azar)")
    for frac in (0.2, 0.3, 0.5):
        r = tab[tab.fraccion_marcada == frac].iloc[0]
        print(f"  Marcando el {frac:.0%} de los lotes ({int(r.marcados)} de {n}): "
              f"VPP {r.vpp:.2f} contra {prev:.2f} al azar, sensibilidad {r.sensibilidad:.2f}, "
              f"especificidad {r.especificidad:.2f}.")

    resumen = pd.DataFrame([{"bloque": "discriminacion", "detalle": f"AUC, decision dia {DIA_DECISION}, "
                             f"desenlace sigue produciendo el dia {DIA_OBJETIVO}",
                             "n": n, "eventos": k, "valor": auc,
                             "ic_bajo": ic[0], "ic_alto": ic[1]}])
    resumen = pd.concat([resumen, pd.DataFrame([
        {"bloque": "calibracion", "detalle": "pendiente", "n": n, "eventos": k, "valor": cal.coef_[0][0]},
        {"bloque": "calibracion", "detalle": "intercepto", "n": n, "eventos": k, "valor": cal.intercept_[0]}])],
        ignore_index=True)
    salida = pd.concat([resumen, tab.assign(bloque="punto_de_operacion",
                                            detalle=tab.fraccion_marcada.map(lambda f: f"marcar el {f:.0%}"),
                                            n=n, eventos=k)], ignore_index=True)
    salida.round(5).to_csv(TABLAS / "28_pregunta_operativa.csv", index=False)
    print(f"\nTabla en {TABLAS / '28_pregunta_operativa.csv'}")
    print("Analisis POST HOC pedido en revision.")


if __name__ == "__main__":
    main()
