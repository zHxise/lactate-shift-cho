"""15 - Corrections after a verification review (October 2026).

The review of scripts 11-13 found four problems. This script fixes them and
leaves the figures that can be reported.

A. BLOOD GAS QUALITY CONTROL
   C75 day 2 has pH = 0 and pCO2 = 0 with normal values on days 1 and 3: it is a
   failed measurement, and since the data are min-max it defines the "floor" of
   the whole scale. Rule fixed before looking at results: a gas reading is
   invalid if its pH falls more than 3 interquartile ranges (IQR) from the
   quartiles of the dataset. If it is invalid, pH, pCO2 and pO2 of that row are
   masked (it is a single measurement of the gas analyser). Gaps are filled
   forwards as usual (never with future data).
   Second rule (added in the review): an exact 0 in pCO2 or pO2 is treated as a
   missing reading of that variable. There are 89 pCO2 zeros (40 cultures) and
   156 pO2 zeros (35 cultures), in blocks of consecutive days, while the lowest
   non-zero pCO2 value is ~0.09: they are not real minima but failed or absent
   readings. The pH rule does not see them (in 30 of the 89 pCO2 zeros pH is
   missing) and neither would an IQR rule on pCO2 itself (its lower fence is
   negative).
   In addition, odds ratios are reported per IQR (RobustScaler) and not per
   standard deviation: a single extreme value inflates the standard deviation
   but hardly moves the IQR.

B. METRICS THAT MATCH THE USE
   The pooled AUC of 0.92 includes what the model knows just from the culture day
   (0.83). What matters is the IMPROVEMENT over day, with an interval by
   bootstrap of cultures (not the variation between partitions). Also: AUC
   within each day (it separates those that shift that day from those that do
   not) and an alarm with a threshold fixed in advance (p >= 0.5).

C. ASSOCIATIONS BY GROUP WITH INTERVALS
   The criterion "same direction in all 3 groups" has a 25% chance of being met
   by chance. It is replaced by the confidence interval of each variable within
   each group.

D. TEMPERATURE: COMPARISON WITH CHANCE AND ADJUSTMENT FOR GROWTH
   - How many cultures with a temperature change shift within ±1 day of the
     change, compared with what chance would give (permuting the change days
     across cultures, overall and within each volume group).
   - Regression of the shift day on day-3 VCD and the day of the temperature
     change: whether the temperature change adds anything once it is known how
     fast the culture grew.

Run:  python analysis/15_correcciones_auditoria.py

Developed by Arturo Rodriguez.
"""

import warnings
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from _comun import TABLAS, cargar

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
SEED = 0
N_BOOT_OR = 300
N_BOOT_AUC = 1000
N_PERM = 5000
GASES = ["pH", "pCO2", "pO2"]


# ---------------------------------------------------------------- A
CEROS = ["pCO2", "pO2"]  # variables where an exact 0 is a failed reading


def qc_gases(raw):
    """Mask invalid gas readings.

    1) pH more than 3 IQR from the quartiles -> pH, pCO2 and pO2 of the row are masked.
    2) exact 0 in pCO2 or pO2 -> only that variable is masked.
    Neither rule uses labels; the fences of rule 1 are computed on the whole
    dataset (transductive but with no outcome information).
    """
    raw = raw.copy()
    q1, q3 = raw["pH"].quantile([0.25, 0.75])
    iqr = q3 - q1
    malas = (raw["pH"] < q1 - 3 * iqr) | (raw["pH"] > q3 + 3 * iqr)
    registro = raw.loc[malas, ["cult", "day"] + GASES].copy()
    raw.loc[malas, GASES] = np.nan
    for g in CEROS:
        raw.loc[raw[g] == 0, g] = np.nan
    return raw, registro


def resumen_ceros(raw):
    """How many exact-0 readings there are per variable (before masking)."""
    return pd.DataFrame([{"variable": g, "lecturas_cero": int((raw[g] == 0).sum()),
                          "cultivos": int(raw.loc[raw[g] == 0, "cult"].nunique()),
                          "con_pH_faltante": int(raw.loc[raw[g] == 0, "pH"].isna().sum())}
                         for g in CEROS])


def modelo_robusto():
    """Same as script 12, but scaled by IQR instead of standard deviation."""
    return Pipeline([("i", SimpleImputer(strategy="median")), ("s", RobustScaler()),
                     ("m", LogisticRegression(C=1.0, max_iter=2000))])


# ---------------------------------------------------------------- B
def predicciones_fuera_de_fold(pp, cols, n_rep=5):
    """Average of the out-of-fold predictions over n_rep partitions by culture."""
    acum = np.zeros(len(pp))
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(pp, pp["y"], pp["cult"]):
            m = modelo_robusto().fit(pp.iloc[tr][cols], pp.iloc[tr]["y"])
            acum[te] += m.predict_proba(pp.iloc[te][cols])[:, 1]
    return acum / n_rep


def bootstrap_auc(pp, p_a, p_b, n=N_BOOT_AUC):
    """CI of AUC(b) and of AUC(b) - AUC(a) resampling whole cultures."""
    rng = np.random.default_rng(SEED)
    cultivos = pp["cult"].unique()
    idx = {c: np.where(pp["cult"].to_numpy() == c)[0] for c in cultivos}
    y = pp["y"].to_numpy()
    aucs, difs = [], []
    for _ in range(n):
        filas = np.concatenate([idx[c] for c in rng.choice(cultivos, len(cultivos), replace=True)])
        if y[filas].min() == y[filas].max():
            continue
        a, b = roc_auc_score(y[filas], p_a[filas]), roc_auc_score(y[filas], p_b[filas])
        aucs.append(b)
        difs.append(b - a)
    return np.percentile(aucs, [2.5, 97.5]), np.percentile(difs, [2.5, 97.5])


def alarma(pp, p, umbral=0.5):
    """First day on which the predicted risk exceeds the threshold, against the true day."""
    res = {"exacto": 0, "antes": 0, "sin_alarma_a_tiempo": 0}
    for _, g in pp.assign(p=p).groupby("cult"):
        if g["y"].sum() == 0:
            continue  # censored: there is no true day
        dia_real = int(g.loc[g["y"] == 1, "dia"].iloc[0])
        alarmas = g.loc[g["p"] >= umbral, "dia"]
        if alarmas.empty:
            res["sin_alarma_a_tiempo"] += 1
        elif alarmas.min() == dia_real:
            res["exacto"] += 1
        else:
            res["antes"] += 1
    return res


# ---------------------------------------------------------------- C
def razones_momios(pp, cols, variables, n_boot=N_BOOT_OR):
    """OR per IQR with CI by bootstrap of cultures."""
    full = modelo_robusto().fit(pp[cols], pp["y"])
    coef = pd.Series(full.named_steps["m"].coef_[0], index=cols)
    rng = np.random.default_rng(SEED)
    cultivos = pp["cult"].unique()
    por_cult = {c: d for c, d in pp.groupby("cult")}
    boot = []
    for _ in range(n_boot):
        b = pd.concat([por_cult[c] for c in rng.choice(cultivos, len(cultivos), replace=True)])
        if b["y"].nunique() < 2:
            continue
        boot.append(pd.Series(modelo_robusto().fit(b[cols], b["y"]).named_steps["m"].coef_[0], index=cols))
    boot = pd.DataFrame(boot)
    v = [x for x in variables if x in cols]
    return pd.DataFrame({"or_por_iqr": np.exp(coef[v]),
                         "ic_bajo": np.exp(boot[v].quantile(0.025)),
                         "ic_alto": np.exp(boot[v].quantile(0.975))})


# ---------------------------------------------------------------- D
def temperatura(raw, et):
    rec = pd.read_csv(TABLAS / "receta_temperatura.csv", index_col="cult")
    vol = raw.groupby("cult")["Culture Volume"].first().round(5)
    v3 = raw[raw["day"] == 3].set_index("cult")["VCD"]
    d = et[(~et["excluir"]) & et["evento"]].join(rec).join(vol.rename("grupo")).join(v3.rename("vcd_d3"))
    t = d[d["tshift"] == 1].copy()
    dentro = lambda dia, td: np.mean(np.abs(dia - td) <= 1)
    obs = dentro(t["dia"].to_numpy(), t["tshift_day"].to_numpy())
    rng = np.random.default_rng(SEED)
    nulo = np.array([dentro(t["dia"].to_numpy(), rng.permutation(t["tshift_day"].to_numpy()))
                     for _ in range(N_PERM)])
    nulo_g = []
    for _ in range(N_PERM):
        td = t["tshift_day"].copy()
        for _, idx in t.groupby("grupo").groups.items():
            td.loc[idx] = rng.permutation(td.loc[idx].to_numpy())
        nulo_g.append(dentro(t["dia"].to_numpy(), td.to_numpy()))
    nulo_g = np.array(nulo_g)

    # Regression: shift day ~ day-3 VCD + day of temperature change
    tt = t.dropna(subset=["vcd_d3"])
    y = tt["dia"].to_numpy()
    filas = []
    for cols in (["vcd_d3"], ["tshift_day"], ["vcd_d3", "tshift_day"]):
        X = tt[cols].to_numpy()
        m = LinearRegression().fit(X, y)
        filas.append({"modelo": " + ".join(cols), "r2": m.score(X, y),
                      "coef_tshift_day": m.coef_[-1] if "tshift_day" in cols else np.nan})
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(tt), len(tt))
        boot.append(LinearRegression().fit(tt[["vcd_d3", "tshift_day"]].to_numpy()[i], y[i]).coef_[1])
    reg = pd.DataFrame(filas)
    ic_t = np.percentile(boot, [2.5, 97.5])

    # Group 0.00202: with / without temperature change contrast, crude and adjusted for day-3 VCD
    g = d[(d["grupo"] == 0.00202)].dropna(subset=["vcd_d3"])
    crudo = g.loc[g["tshift"] == 1, "dia"].mean() - g.loc[g["tshift"] == 0, "dia"].mean()
    aj = LinearRegression().fit(g[["tshift", "vcd_d3"]], g["dia"]).coef_[0]
    traslape = (g.groupby("tshift")["vcd_d3"].describe()[["min", "50%", "max"]])
    return {"n": len(t), "observado": obs, "nulo_media": nulo.mean(),
            "p": (np.sum(nulo >= obs) + 1) / (N_PERM + 1),
            "nulo_grupo_media": nulo_g.mean(), "p_grupo": (np.sum(nulo_g >= obs) + 1) / (N_PERM + 1),
            "reg": reg, "ic_coef_tshift": ic_t, "g_crudo": crudo, "g_ajustado": aj, "g_vcd": traslape}


def cambios_junto_al_lactato(raw_l):
    """Correlation (Spearman) between the daily change of lactate and that of each
    variable, within each culture. If pH or pCO2 move together with lactate (for
    example, because pH control responds to the acid), their odds ratios may partly
    reflect the dynamics of lactate itself even though lactate does not enter the
    model.
    """
    r = raw_l.sort_values(["cult", "day"])
    d = r.groupby("cult")[["[Lactate]", "pH", "pCO2", "Osmolality", "VCD"]].diff()
    filas = []
    for v in ("pH", "pCO2", "Osmolality", "VCD"):
        ok = d[["[Lactate]", v]].dropna()
        filas.append({"variable": v, "pares": len(ok), "rho_spearman": ok.corr("spearman").iloc[0, 1]})
    return pd.DataFrame(filas)


def main() -> None:
    raw = cargar("Raw Data")
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")

    print("=== A. Gas quality control ===")
    raw_l, registro = qc_gases(raw)
    print("masked readings (3 IQR rule on pH):")
    print(registro.to_string(index=False))
    registro.to_csv(TABLAS / "qc_gases_enmascarados.csv", index=False)
    ceros = resumen_ceros(raw)
    print(ceros.to_string(index=False))
    ceros.to_csv(TABLAS / "qc_gases_ceros.csv", index=False)

    pp = est.persona_periodo(raw_l, et, adelanto=1)
    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    receta = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
    medic = list(est.MEDICIONES.values()) + ["dvcd"]
    m3 = dia + receta + medic

    print("\n=== B. Metrics (1-day lead, clean data, IQR scaling) ===")
    p0 = predicciones_fuera_de_fold(pp, dia)
    p3 = predicciones_fuera_de_fold(pp, m3)
    auc0, auc3 = roc_auc_score(pp["y"], p0), roc_auc_score(pp["y"], p3)
    ic3, ic_dif = bootstrap_auc(pp, p0, p3)
    print(f"AUC day only {auc0:.3f} | M3 {auc3:.3f} (95% CI {ic3[0]:.3f}-{ic3[1]:.3f})")
    print(f"improvement over day: {auc3 - auc0:+.3f} (95% CI {ic_dif[0]:+.3f} to {ic_dif[1]:+.3f})")
    por_dia = []
    for d_, g in pp.assign(p0=p0, p3=p3).groupby("dia"):
        if g["y"].sum() >= 5 and (g["y"] == 0).sum() >= 5:
            por_dia.append({"dia": d_, "eventos": int(g["y"].sum()), "en_riesgo": len(g),
                            "auc_M3": roc_auc_score(g["y"], g["p3"])})
    por_dia = pd.DataFrame(por_dia)
    print("\nAUC within each day (only days with >= 5 events and >= 5 without):")
    print(por_dia.round(3).to_string(index=False))
    al0, al3 = alarma(pp, p0), alarma(pp, p3)
    print(f"\nalarm p >= 0.5 (first day it fires): day only {al0} | M3 {al3}")
    pd.DataFrame([{"modelo": "solo dia", "auc": auc0, **al0},
                  {"modelo": "M3", "auc": auc3, "auc_ic_bajo": ic3[0], "auc_ic_alto": ic3[1],
                   "mejora": auc3 - auc0, "mejora_ic_bajo": ic_dif[0], "mejora_ic_alto": ic_dif[1], **al3}]
                 ).round(3).to_csv(TABLAS / "metricas_corregidas.csv", index=False)
    por_dia.round(3).to_csv(TABLAS / "auc_por_dia.csv", index=False)

    print("\n=== C. Odds ratios per IQR (M3, clean data) ===")
    variables = receta + medic
    conjunto = razones_momios(pp, m3, variables)
    conjunto["ic_excluye_1"] = (conjunto["ic_bajo"] > 1) | (conjunto["ic_alto"] < 1)
    print("all cultures:")
    print(conjunto.round(2).to_string())
    filas = []
    for gr, n in pp.groupby("grupo")["cult"].nunique().items():
        if n < 15:
            continue
        sub = pp[pp["grupo"] == gr]
        cols = [c for c in m3 if sub[c].nunique() > 1]
        r = razones_momios(sub, cols, ["vcd", "ph", "pco2", "amonio", "glutamina", "temperatura"], n_boot=200)
        for v, fila in r.iterrows():
            filas.append({"grupo": f"{gr:.5f}", "cultivos": n, "variable": v, **fila.to_dict(),
                          "ic_excluye_1": (fila["ic_bajo"] > 1) or (fila["ic_alto"] < 1)})
    por_grupo = pd.DataFrame(filas)
    print("\nby volume group (CI by bootstrap of cultures within the group):")
    print(por_grupo.pivot(index="variable", columns="grupo", values="or_por_iqr").round(2).to_string())
    print("CI excluding 1:")
    print(por_grupo.pivot(index="variable", columns="grupo", values="ic_excluye_1").to_string())
    conjunto.round(3).to_csv(TABLAS / "or_por_iqr_conjunto.csv")
    por_grupo.round(3).to_csv(TABLAS / "or_por_iqr_por_grupo.csv", index=False)

    cj = cambios_junto_al_lactato(raw_l)
    print("\ndaily change of each variable vs daily change of lactate (within culture):")
    print(cj.round(2).to_string(index=False))
    cj.round(3).to_csv(TABLAS / "cambios_junto_al_lactato.csv", index=False)

    print("\n=== D. Temperature: against chance and adjusted for growth ===")
    t = temperatura(raw, et)
    print(f"{t['n']} cultures with temperature change and shift: {t['observado']:.0%} within ±1 day")
    print(f"  chance (permuting change days): {t['nulo_media']:.0%}, p = {t['p']:.3f}")
    print(f"  chance within each volume group: {t['nulo_grupo_media']:.0%}, p = {t['p_grupo']:.3f}")
    print("\nregression of the shift day:")
    print(t["reg"].round(3).to_string(index=False))
    print(f"coefficient of the temperature change day (with day-3 VCD): 95% CI "
          f"{t['ic_coef_tshift'][0]:.2f} to {t['ic_coef_tshift'][1]:.2f}")
    print(f"\ngroup 0.00202: difference in shift day with vs without T change: crude {t['g_crudo']:.2f}, "
          f"adjusted for day-3 VCD {t['g_ajustado']:.2f} days")
    print("day-3 VCD by recipe group (min, median, max) -> little overlap = the adjustment extrapolates:")
    print(t["g_vcd"].round(3).to_string())
    pd.DataFrame([{"n": t["n"], "observado": t["observado"], "azar": t["nulo_media"], "p": t["p"],
                   "azar_dentro_grupo": t["nulo_grupo_media"], "p_grupo": t["p_grupo"],
                   "coef_tshift_ajustado_ic_bajo": t["ic_coef_tshift"][0],
                   "coef_tshift_ajustado_ic_alto": t["ic_coef_tshift"][1],
                   "grupo_00202_crudo": t["g_crudo"], "grupo_00202_ajustado": t["g_ajustado"]}]
                 ).round(3).to_csv(TABLAS / "temperatura_corregida.csv", index=False)
    t["reg"].round(3).to_csv(TABLAS / "temperatura_regresion.csv", index=False)


if __name__ == "__main__":
    main()
