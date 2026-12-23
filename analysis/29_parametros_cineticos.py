"""
29 - Los parametros de la cinetica, su identificabilidad y la cota en g/L.

POR QUE ESTE SCRIPT

Tres objeciones de revision sobre la parte mecanistica:

1. "El manuscrito llama interpretable a su cinetica y no reporta un solo
   parametro: ni alfa, ni beta, ni k, ni ap, ni ac."
   -> Tabla de parametros con IC por bootstrap de cultivos, y la distribucion
      de la alfa propia de cada cultivo.

2. "alfa, beta y k son colineales durante el crecimiento: no se sabe si estan
   identificados."
   -> Diagnostico de identificabilidad sobre la matriz de diseno de la ec. (3):
      correlaciones entre columnas, numero de condicion y factor de inflacion
      de varianza. Se reporta aunque salga mal, que es lo que importa.

3. "Una diferencia de RMSE de 0.0086 en unidades min-max no se puede juzgar:
   podria estar por debajo de la repetibilidad del ensayo de lactato."
   -> La fuente no publica los minimos y maximos, asi que la conversion exacta
      no existe. Lo que si se puede hacer es dar la cota como funcion del rango:
      g/L = RMSE_minmax x rango, y tabularla para rangos plausibles. Asi el
      lector decide con su propio rango en vez de quedarse sin nada.

POST HOC, pedido en revision.

SALIDA
   outputs/tablas/29_parametros_cineticos.csv
   outputs/tablas/29_identificabilidad.csv
   outputs/tablas/29_cota_unidades.csv

Ejecutar:  python analysis/29_parametros_cineticos.py

Desarrollado por Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _comun import TABLAS, VENTANA, cargar  # noqa: E402

warnings.filterwarnings("ignore")
c15 = import_module("15_correcciones_auditoria")
m1 = import_module("17_modelo1_crecimiento")
m2 = import_module("18_modelo2_dos_estados")

SEED = 0
N_BOOT = 300
NOMBRES = ["alfa (produccion ligada al crecimiento)", "beta (produccion por IVCD)",
           "k (consumo por IVCD)", "ap (efecto del pH sobre la produccion)",
           "ac (efecto del pCO2 sobre la produccion)"]


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    S = m1.series(raw_l, et, m1.CORTE_VCD)
    cultivos = sorted(S)
    todo = pd.concat([S[c] for c in cultivos])
    mu = (todo["ph_prev"].mean(), todo["pco2_prev"].mean())
    sd = (todo["ph_prev"].std(), todo["pco2_prev"].std())

    # ---- parametros comunes, ajustados con todos los cultivos ---------------
    p = m2.ajustar2(S, cultivos, et, mu, sd, True)
    alfas = []
    for c in cultivos:
        A, y = m2.matriz2(S[c], m2.f_obs(S[c], et.loc[c]), mu, sd, True)
        if len(y):
            alfas.append(p[0])
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        muestra = list(rng.choice(cultivos, len(cultivos), replace=True))
        try:
            boot.append(m2.ajustar2(S, muestra, et, mu, sd, True))
        except Exception:
            continue
    boot = np.array(boot)
    tab = pd.DataFrame({
        "parametro": NOMBRES,
        "valor": p[:5],
        "ic_bajo": np.percentile(boot[:, :5], 2.5, axis=0),
        "ic_alto": np.percentile(boot[:, :5], 97.5, axis=0),
    })
    # beta y k estan restringidos a ser >= 0 (ajustar_ef usa el limite [0, 0, -inf, -inf]).
    # Un parametro pegado a su limite no tiene un IC bilateral interpretable: decirlo.
    EN_EL_LIMITE = 1e-6
    tab["en_el_limite"] = (tab.valor.abs() < EN_EL_LIMITE) & tab.parametro.str.startswith(("beta", "k"))
    tab["ic_excluye_0"] = np.where(tab.en_el_limite, "pegado al limite inferior (0)",
                                   np.where((tab.ic_bajo > EN_EL_LIMITE) | (tab.ic_alto < -EN_EL_LIMITE),
                                            "si", "no"))

    # alfa propia de cada cultivo: se estima con sus dias 1-4 y se encoge
    lam = m2.lambda_pooling2(S, cultivos, et, p, mu, sd, True)
    alfa_c = []
    for c in cultivos:
        F = m2.f_obs(S[c], et.loc[c])
        alfa_c.append(m2.alfa_cond2(S[c], F, p, mu, sd, lam, True))
    alfa_c = np.array(alfa_c)
    tab = pd.concat([tab, pd.DataFrame([{
        "parametro": "alfa propia de cada cultivo (mediana y rango intercuartilico)",
        "valor": float(np.median(alfa_c)),
        "ic_bajo": float(np.percentile(alfa_c, 25)),
        "ic_alto": float(np.percentile(alfa_c, 75)), "ic_excluye_0": "-"},
        {"parametro": "lambda de encogimiento hacia la media", "valor": float(lam),
         "ic_bajo": np.nan, "ic_alto": np.nan, "ic_excluye_0": "-"}])], ignore_index=True)

    print("=== Parametros de la ecuacion (3), unidades min-max ===")
    print(tab.round(4).to_string(index=False))
    if bool(tab.loc[tab.parametro.str.startswith("beta"), "en_el_limite"].iloc[0]):
        frac0 = float((boot[:, 1] < EN_EL_LIMITE).mean())
        print(f"\nbeta queda pegado a 0 en el ajuste y en el {frac0:.0%} de las {len(boot)} replicas")
        print(f"de bootstrap; su limite superior, {np.percentile(boot[:, 1], 97.5):.4f}, es el "
              f"{np.percentile(boot[:, 1], 97.5) / tab.valor.iloc[0]:.0%} de alfa.")
        print("Con estos datos la produccion de lactato antes del shift es casi enteramente")
        print("proporcional al crecimiento, con poco o ningun termino independiente del")
        print("crecimiento. Es el mismo supuesto que hace la cinetica de Kotidis et al.")
        print("(2019); aqui sale de los datos, no de una decision previa.")
        print(f"Fraccion de replicas con beta pegado al limite: {frac0:.3f}")

    # ---- identificabilidad --------------------------------------------------
    A_all = np.vstack([m2.matriz2(S[c], m2.f_obs(S[c], et.loc[c]), mu, sd, True)[0] for c in cultivos])
    A_all = A_all[~np.isnan(A_all).any(axis=1)]
    cols = ["alfa", "beta", "k", "ap", "ac"]
    corr = pd.DataFrame(np.corrcoef(A_all, rowvar=False), index=cols, columns=cols)
    s_val = np.linalg.svd(A_all, compute_uv=False)
    cond = float(s_val[0] / s_val[-1])
    vif = {}
    for i, c in enumerate(cols):
        otros = np.delete(A_all, i, axis=1)
        coef, *_ = np.linalg.lstsq(np.column_stack([otros, np.ones(len(otros))]), A_all[:, i], rcond=None)
        pred = np.column_stack([otros, np.ones(len(otros))]) @ coef
        ss = np.sum((A_all[:, i] - A_all[:, i].mean()) ** 2)
        r2 = 1 - np.sum((A_all[:, i] - pred) ** 2) / ss if ss > 0 else np.nan
        vif[c] = 1 / (1 - r2) if r2 < 1 else np.inf
    ident = corr.copy()
    ident["vif"] = pd.Series(vif)
    ident.loc["numero_de_condicion", "vif"] = cond
    print(f"\n=== Identificabilidad de la ec. (3): correlaciones entre columnas, VIF y condicion ===")
    print(ident.round(3).to_string())
    print(f"Numero de condicion de la matriz de diseno: {cond:.1f} "
          f"(cociente entre el mayor y el menor valor singular de A, no de su matriz de "
          f"correlacion; con la matriz de correlacion y autovalores el cociente seria "
          f"{np.linalg.eigvalsh(corr.values).max() / np.linalg.eigvalsh(corr.values).min():.1f})")
    ident.loc["numero_de_condicion_corr", "vif"] = float(
        np.linalg.eigvalsh(corr.values).max() / np.linalg.eigvalsh(corr.values).min())
    ident.loc["fraccion_boot_beta_en_el_limite", "vif"] = float((boot[:, 1] < 1e-6).mean())

    # ---- cota en g/L --------------------------------------------------------
    dif = {"interruptor contra modelo 1 (perfil)": 0.0068,
           "modelo 2 contra la referencia (pronostico a 2 dias)": 0.0086,
           "RMSE del modelo 2 (pronostico a 2 dias)": 0.0362}
    rangos = [4, 6, 8, 10]
    filas = []
    for nombre, v in dif.items():
        fila = {"cantidad_minmax": nombre, "valor_minmax": v}
        for r in rangos:
            fila[f"g/L si el rango es {r} g/L"] = round(v * r, 4)
        filas.append(fila)
    cota = pd.DataFrame(filas)
    print("\n=== Cota en g/L: valor min-max x rango del lactato en el conjunto ===")
    print(cota.to_string(index=False))
    print("La fuente no publica los minimos y maximos, asi que el rango es del lector.")
    print("Repetibilidad tipica de un ensayo enzimatico de lactato: 2 a 5% del valor medido.")

    tab.round(5).to_csv(TABLAS / "29_parametros_cineticos.csv", index=False)
    ident.round(5).to_csv(TABLAS / "29_identificabilidad.csv")
    cota.to_csv(TABLAS / "29_cota_unidades.csv", index=False)
    print(f"\nTablas en {TABLAS}")
    print("Analisis POST HOC pedido en revision.")


if __name__ == "__main__":
    main()
