"""29 - The parameters of the kinetics, their identifiability and the bound in g/L.

WHY THIS SCRIPT

Three possible objections about the mechanistic part:

1. "The manuscript calls its kinetics interpretable and does not report a single
   parameter: neither alfa, nor beta, nor k, nor ap, nor ac."
   -> Parameter table with CI by bootstrap of cultures, and the distribution of
      each culture's own alfa.

2. "alfa, beta and k are collinear during growth: it is not known whether they
   are identified."
   -> Identifiability diagnosis on the design matrix of eq. (3): correlations
      between columns, condition number and variance inflation factor. It is
      reported even if it comes out badly, which is what matters.

3. "An RMSE difference of 0.0086 in min-max units cannot be judged: it could be
   below the repeatability of the lactate assay."
   -> The source does not publish the minima and maxima, so the exact conversion
      does not exist. What can be done is to give the bound as a function of the
      range: g/L = RMSE_minmax x range, and tabulate it for plausible ranges.
      Thus the reader decides with their own range instead of getting nothing.

POST HOC, requested in review.

OUTPUT
   outputs/tablas/29_parametros_cineticos.csv
   outputs/tablas/29_identificabilidad.csv
   outputs/tablas/29_cota_unidades.csv

Run:  python analysis/29_parametros_cineticos.py

Developed by Arturo Rodriguez.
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

    # ---- common parameters, fitted with all cultures -------------------------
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
    # beta and k are constrained to be >= 0 (ajustar_ef uses the bound [0, 0, -inf, -inf]).
    # A parameter stuck at its bound does not have an interpretable two-sided CI: say so.
    EN_EL_LIMITE = 1e-6
    tab["en_el_limite"] = (tab.valor.abs() < EN_EL_LIMITE) & tab.parametro.str.startswith(("beta", "k"))
    tab["ic_excluye_0"] = np.where(tab.en_el_limite, "pegado al limite inferior (0)",
                                   np.where((tab.ic_bajo > EN_EL_LIMITE) | (tab.ic_alto < -EN_EL_LIMITE),
                                            "si", "no"))

    # each culture's own alfa: estimated with its days 1-4 and shrunk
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

    print("=== Parameters of equation (3), min-max units ===")
    print(tab.round(4).to_string(index=False))
    if bool(tab.loc[tab.parametro.str.startswith("beta"), "en_el_limite"].iloc[0]):
        frac0 = float((boot[:, 1] < EN_EL_LIMITE).mean())
        print(f"\nbeta stays stuck at 0 in the fit and in {frac0:.0%} of the {len(boot)} bootstrap")
        print(f"replicates; its upper limit, {np.percentile(boot[:, 1], 97.5):.4f}, is "
              f"{np.percentile(boot[:, 1], 97.5) / tab.valor.iloc[0]:.0%} of alfa.")
        print("With these data lactate production before the shift is almost entirely")
        print("proportional to growth, with little or no term independent of")
        print("growth. It is the same assumption made by the kinetics of Kotidis et al.")
        print("(2019); here it comes out of the data, not from a prior decision.")
        print(f"Fraction of replicates with beta stuck at the bound: {frac0:.3f}")

    # ---- identifiability -----------------------------------------------------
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
    print(f"\n=== Identifiability of eq. (3): correlations between columns, VIF and condition ===")
    print(ident.round(3).to_string())
    print(f"Condition number of the design matrix: {cond:.1f} "
          f"(ratio between the largest and smallest singular value of A, not of its "
          f"correlation matrix; with the correlation matrix and eigenvalues the ratio would be "
          f"{np.linalg.eigvalsh(corr.values).max() / np.linalg.eigvalsh(corr.values).min():.1f})")
    ident.loc["numero_de_condicion_corr", "vif"] = float(
        np.linalg.eigvalsh(corr.values).max() / np.linalg.eigvalsh(corr.values).min())
    ident.loc["fraccion_boot_beta_en_el_limite", "vif"] = float((boot[:, 1] < 1e-6).mean())

    # ---- bound in g/L --------------------------------------------------------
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
    print("\n=== Bound in g/L: min-max value x lactate range in the dataset ===")
    print(cota.to_string(index=False))
    print("The source does not publish the minima and maxima, so the range is the reader's.")
    print("Typical repeatability of an enzymatic lactate assay: 2 to 5% of the measured value.")

    tab.round(5).to_csv(TABLAS / "29_parametros_cineticos.csv", index=False)
    ident.round(5).to_csv(TABLAS / "29_identificabilidad.csv")
    cota.to_csv(TABLAS / "29_cota_unidades.csv", index=False)
    print(f"\nTables in {TABLAS}")
    print("POST HOC analysis requested in review.")


if __name__ == "__main__":
    main()
