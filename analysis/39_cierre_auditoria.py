"""39 - The verification recalculations on v15.

WHY THIS SCRIPT

A review of v15 left five objections marked as blocking, and all five are
verification recalculations on comparisons that the manuscript ALREADY makes. No
new analysis is opened: what was already asserted is measured, with the same
frozen protocol (discrete-time event with censoring, StratifiedGroupKFold 5x5
grouped by culture, seed 0, CI by bootstrap of whole cultures).

A. THE BIAS SERIES, WITH THE SIMULATION THAT ACTUALLY CORRESPONDS
   Script 35 has two simulations. Part A permutes the label WITHIN the day and
   therefore breaks the absorbing nature of the event: it falls short (0.161 of
   bias with 5 folds against 0.322 observed). Part C simulates the event day
   culture by culture, with the risk set shrinking, and reproduces the observed
   value (0.341 against 0.322). The manuscript cites the 0.159 of part C and
   right after the series by number of folds of part A, as if they were the same
   simulation. Here the whole series is redone (number of folds and events per
   day) with the ABSORBING simulation, which is the one that corresponds to the
   real design.

B. THE SENSITIVITY OF THE ADJUSTMENT TO THE RAW MAXIMUM
   The label adjusts the day to the maximum of unsmoothed lactate within ±1 day.
   It is a decision taken looking at curves and it was never varied against the
   AUC. Script 23 varies the drop threshold, which is another thing. Here the
   label is rebuilt WITHOUT that adjustment and the model is retrained and
   revalidated against its own label, which is what script 23 does with the
   threshold.

C. THE PAIRED WITHIN-DAY DIFFERENCE BETWEEN FOUR VARIABLES AND THE FULL MODEL
   Section 3.3 concludes that they cannot be told apart relying on the metric
   from day 4 (-0.002, CI -0.026 to +0.026). In the common metric, which is the
   one the article itself declares as the only one where both are measured
   equally, the distance is 0.783 against 0.823 and there was no interval. Here
   it is computed, resampling whole cultures and recomputing both AUCs inside
   each replicate.

D. THE FORECAST WITHOUT KNOWING THE FUTURE RECIPE
   The variable baja_T_manana is built with the temperature of t+1. The
   manuscript's argument is that the change is scheduled in advance, but the text
   itself declares that the data do not confirm it. Here the cost of not knowing
   it is measured, in two ways: removing only that variable and removing the
   whole recipe.

E. THE PER-FOLD AVERAGE FOR ALL ENTRIES
   Script 37 computes the within-day AUC averaged per fold only for the full
   model and the calendar. Section 4.1 presents the averaging as a general
   recipe, so it is needed for the eleven entries of Table 4, including the two
   faithful ones of script 33, which are not regressions.

F. THE TWO STEPS THAT TABLE 3 DID NOT SHOW
   The 0.902 that 3.3 cites as best fixed step is P4 (+pCO2), and neither P4 nor
   P5 (+osmolality) were in Table 3, although the nested selection of script 34
   chose them more often than the others. Here they are evaluated with the same
   functions of script 27 to have all the columns of the table.

OUTPUT
   outputs/tablas/39_escalones_tabla3.csv
   outputs/tablas/39_sesgo_absorbente.csv
   outputs/tablas/39_ajuste_maximo.csv
   outputs/tablas/39_dif_dentro_del_dia.csv
   outputs/tablas/39_receta_futura.csv
   outputs/tablas/39_promedio_por_pliegue_todas.csv

NOTE. The figures quoted in this header are those that motivated the script,
computed with scikit-learn 1.7.2. The current ones (1.9.1) are in the output
tables and in the README.

Run:  python analysis/39_cierre_auditoria.py
      (about 10-20 min; part E refits eleven entries on 25 folds)

Developed by Arturo Rodriguez.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lactateshift import regularize, smooth  # noqa: E402
from _comun import TABLAS, VENTANA, cargar  # noqa: E402

warnings.filterwarnings("ignore")
d10 = import_module("10_tasa_especifica")
d11 = import_module("11_definicion_final")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
s27 = import_module("27_parsimonia_y_rivales")
s33 = import_module("33_benchmark_fiel")

SEED = 0
DIA_MINIMO = 4
N_BOOT = 300
N_REP = 5
N_SIM = 20

DIA = [f"d{k}" for k in range(3, 12)] + ["d12p"]
RECETA = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
MEDICIONES = list(est.MEDICIONES.values()) + ["dvcd"]
COMPLETO = DIA + RECETA + MEDICIONES


# --------------------------------------------------------------- utilities
def auc_dentro_del_dia_en(sub):
    """Within-day AUC on a subset, with event weight.

    Same as that of script 37: it is separated so it can be applied to one fold.
    Returns (auc, events_that_weighed).
    """
    num = den = 0.0
    for _, g in sub.groupby("dia"):
        if g["y"].nunique() < 2:
            continue
        n_ev = int(g["y"].sum())
        num += roc_auc_score(g["y"], g["p"]) * n_ev
        den += n_ev
    return (num / den if den else np.nan), den


def ic_dif_dentro_del_dia(pp, p_a, p_b, n=N_BOOT, semilla=SEED):
    """CI of within-day AUC(b) - AUC(a), resampling whole cultures.

    Both AUCs are recomputed in EACH replicate on the same resample, which is what
    makes the difference paired.
    """
    rng = np.random.default_rng(semilla)
    cultivos = pp["cult"].unique()
    idx = {c: np.where(pp["cult"].to_numpy() == c)[0] for c in cultivos}
    difs, aa, bb = [], [], []
    for _ in range(n):
        filas = np.concatenate([idx[c] for c in rng.choice(cultivos, len(cultivos), replace=True)])
        b = pp.iloc[filas]
        va, _ = auc_dentro_del_dia_en(b.assign(p=p_a[filas]))
        vb, _ = auc_dentro_del_dia_en(b.assign(p=p_b[filas]))
        if np.isfinite(va) and np.isfinite(vb):
            difs.append(vb - va)
            aa.append(va)
            bb.append(vb)
    return np.percentile(difs, [2.5, 97.5]), np.percentile(aa, [2.5, 97.5]), np.percentile(bb, [2.5, 97.5])


def pliegues(pp, n_splits=5, n_rep=N_REP, semilla=SEED):
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=semilla + rep)
        for tr, te in cv.split(pp, pp["y"], pp["cult"]):
            yield tr, te


def datos_base():
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    pp = (est.persona_periodo(raw_l, et, adelanto=1)
          .sort_values(["cult", "dia"]).reset_index(drop=True))
    return raw, raw_l, et, pp


# ----------------------------------------------------------------------- A
def riesgo_calendario_fuera_de_fold(df, k, n_rep=1, semilla=SEED):
    """L2 logistic with day as categories, out of fold, with k folds."""
    acum = np.zeros(len(df))
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=semilla + rep)
        for tr, te in cv.split(df, df["y"], df["cult"]):
            m = c15.modelo_robusto().fit(df.iloc[tr][DIA], df.iloc[tr]["y"])
            acum[te] += m.predict_proba(df.iloc[te][DIA])[:, 1]
    return acum / n_rep


def simula_absorbente(riesgos, ultimo, rng, factor=1.0):
    """A set of cultures simulated day by day, with an absorbing event.

    No measurement goes in: only the structure of days at risk and the observed daily
    risks (optionally scaled by 'factor', which is how events per day are varied
    without breaking the absorbing nature).
    """
    filas = []
    base = float(riesgos.mean())
    for c, ult in ultimo.items():
        for dia in range(DIA_MINIMO, int(ult) + 1):
            h = min(1.0, float(riesgos.get(dia, base)) * factor)
            y_i = int(rng.random() < h)
            filas.append({"cult": c, "dia": dia, "y": y_i})
            if y_i:
                break            # the event is absorbing: the culture leaves
    sim = pd.DataFrame(filas)
    for k in range(3, 12):
        sim[f"d{k}"] = (sim["dia"] == k).astype(int)
    sim["d12p"] = (sim["dia"] >= 12).astype(int)
    return sim


def parte_a(pp):
    print("=== A. The bias series with the absorbing simulation ===")
    real = pp[pp["dia"] >= DIA_MINIMO].reset_index(drop=True)
    riesgos = real.groupby("dia")["y"].mean()
    ultimo = pp.groupby("cult")["dia"].max()
    rng = np.random.default_rng(SEED)

    # the observed value, with the protocol estimator
    p_obs = c15.predicciones_fuera_de_fold(pp, DIA, n_rep=N_REP)
    auc_obs, _ = auc_dentro_del_dia_en(real.assign(p=p_obs[(pp["dia"] >= DIA_MINIMO).to_numpy()]))

    filas = []
    # Both columns matter: the observed value is computed averaging the 5
    # repetitions of the protocol, and the published series had been computed with a
    # SINGLE split. With one split the noise of who one happens to share a fold with
    # hides part of the inversion, so the bias comes out smaller.
    for n_rep in (1, N_REP):
        for variante, valores in (("pliegues", (2, 3, 5, 10, 20)),
                                  ("fraccion de eventos por dia", (0.1, 0.25, 0.5, 1.0))):
            for v in valores:
                k = int(v) if variante == "pliegues" else 5
                factor = 1.0 if variante == "pliegues" else float(v)
                vals = []
                for _ in range(N_SIM):
                    sim = simula_absorbente(riesgos, ultimo, rng, factor)
                    if sim.groupby("cult")["y"].max().nunique() < 2:
                        continue
                    if sim["y"].sum() < k:
                        continue
                    p = riesgo_calendario_fuera_de_fold(sim, k, n_rep=n_rep,
                                                        semilla=int(rng.integers(10_000)))
                    a, _ = auc_dentro_del_dia_en(sim.assign(p=p))
                    if np.isfinite(a):
                        vals.append(a)
                filas.append({"simulacion": "absorbente", "particiones": n_rep,
                              "variante": variante, "valor": float(v),
                              "auc_intra_dia_simulada": float(np.mean(vals)),
                              "de": float(np.std(vals)), "replicas": len(vals),
                              "sesgo_simulado": 0.5 - float(np.mean(vals))})
                print(f"  [{n_rep} split(s)] {variante} = {v}: within-day AUC "
                      f"{np.mean(vals):.4f} (sd {np.std(vals):.4f}) -> "
                      f"bias {0.5 - np.mean(vals):+.4f}")
    out = pd.DataFrame(filas)
    out.round(5).to_csv(TABLAS / "39_sesgo_absorbente.csv", index=False)
    print(f"  observed in the real data (5 folds): AUC {auc_obs:.4f} -> "
          f"bias {0.5 - auc_obs:+.4f}")
    return out, auc_obs


# ----------------------------------------------------------------------- B
def dia_shift_sin_ajuste(dias, lac, vcd, D=0.0):
    """The label of script 11 WITHOUT the adjustment to the raw maximum (±1 day).

    Literal copy of d11.dia_shift_por_tasa changing only the last step: instead of
    moving the day to the maximum of unsmoothed lactate within ±1, the day on which
    the specific rate becomes negative is returned.
    """
    d_ini, q = d10.tasas(dias, lac, vcd, D)
    _, L_crudo = regularize(dias, lac)
    L_suave = smooth(L_crudo, d10.SUAVIZADO)
    for i in range(len(q) - d11.N_CONSEC + 1):
        if not np.any(q[:i] > 0):
            continue
        if np.all(q[i:i + d11.N_CONSEC] < 0):
            pico, bajo = L_suave[i], L_suave[i]
            for k in range(i + 1, len(L_suave)):
                if L_suave[k] > pico:
                    break
                bajo = min(bajo, L_suave[k])
            if pico <= 0 or (pico - bajo) / pico < d11.CAIDA_MIN:
                continue
            return float(d_ini[0] + i)      # without refining to the raw maximum
    return np.nan


def etiqueta_sin_ajuste(raw):
    filas = []
    for cult, g in raw.sort_values("day").groupby("cult"):
        g = g.dropna(subset=["[Lactate]", "VCD"])
        dia = (dia_shift_sin_ajuste(g["day"].to_numpy(), g["[Lactate]"].to_numpy(),
                                    g["VCD"].to_numpy(), 0.0) if len(g) >= 4 else np.nan)
        filas.append({"cult": cult, "dia": dia,
                      "ultimo_dia": float(raw.loc[raw["cult"] == cult, "day"].max())})
    ev = pd.DataFrame(filas).set_index("cult")
    ev["evento"] = ev["dia"].notna()
    ev["tiempo"] = ev["dia"].fillna(ev["ultimo_dia"])
    lac_max = raw.groupby("cult")["[Lactate]"].max()
    ev["sin_acumulacion"] = lac_max.reindex(ev.index) < d11.LACTATO_MIN
    ev["excluir"] = (ev["evento"] & (ev["dia"] <= VENTANA - 1)) | ev["sin_acumulacion"]
    return ev


def auc_de_una_etiqueta(raw_l, ev, nombre):
    pp = (est.persona_periodo(raw_l, ev, adelanto=1)
          .sort_values(["cult", "dia"]).reset_index(drop=True))
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    pp4 = pp[tarde].reset_index(drop=True)
    p0 = c15.predicciones_fuera_de_fold(pp, DIA, n_rep=N_REP)
    p3 = c15.predicciones_fuera_de_fold(pp, COMPLETO, n_rep=N_REP)
    ic3, ic_dif = c15.bootstrap_auc(pp4, p0[tarde], p3[tarde], n=N_BOOT)
    dentro, _ = auc_dentro_del_dia_en(pp4.assign(p=p3[tarde]))
    dentro_dia, _ = auc_dentro_del_dia_en(pp4.assign(p=p0[tarde]))
    return {"etiqueta": nombre, "cultivos": int(pp["cult"].nunique()),
            "eventos": int(pp["y"].sum()),
            "eventos_dia4mas": int(pp4["y"].sum()),
            "auc_solo_dia": roc_auc_score(pp4["y"], p0[tarde]),
            "auc_completo": roc_auc_score(pp4["y"], p3[tarde]),
            "auc_completo_ic_bajo": ic3[0], "auc_completo_ic_alto": ic3[1],
            "mejora_sobre_dia": roc_auc_score(pp4["y"], p3[tarde]) - roc_auc_score(pp4["y"], p0[tarde]),
            "mejora_ic_bajo": ic_dif[0], "mejora_ic_alto": ic_dif[1],
            "auc_dentro_del_dia_completo": dentro,
            "auc_dentro_del_dia_solo_dia": dentro_dia}


def parte_b(raw, raw_l, et):
    print("\n=== B. Sensitivity of the adjustment to the raw maximum ===")
    sin = etiqueta_sin_ajuste(raw)
    comp = et[["evento", "dia", "excluir"]].join(sin[["evento", "dia"]], rsuffix="_sin")
    ambos = comp["evento"] & comp["evento_sin"]
    mov = (comp.loc[ambos, "dia"] - comp.loc[ambos, "dia_sin"]).value_counts().sort_index()
    print(f"  cultures with a day in both labels: {int(ambos.sum())}")
    print(f"  displacement of the day (with adjustment - without): {mov.to_dict()}")
    print(f"  change occurrence: {int((comp['evento'] != comp['evento_sin']).sum())}")

    filas = [auc_de_una_etiqueta(raw_l, et, "del manuscrito (con ajuste al maximo crudo)"),
             auc_de_una_etiqueta(raw_l, sin, "sin el ajuste al maximo crudo")]
    out = pd.DataFrame(filas)
    out["cultivos_que_mueven_dia"] = int((mov.index != 0).any() and mov[mov.index != 0].sum())
    out["cultivos_comparables"] = int(ambos.sum())
    out.round(5).to_csv(TABLAS / "39_ajuste_maximo.csv", index=False)
    print(out[["etiqueta", "eventos", "auc_solo_dia", "auc_completo",
               "auc_dentro_del_dia_completo"]].round(4).to_string(index=False))
    return out


# ----------------------------------------------------------------------- C
def parte_c(pp):
    print("\n=== C. Four variables against the full model, within day ===")
    cuatro = DIA + ["vcd", "dvcd", "ph"]
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    pp4 = pp[tarde].reset_index(drop=True)
    p4 = c15.predicciones_fuera_de_fold(pp, cuatro, n_rep=N_REP)[tarde]
    pc = c15.predicciones_fuera_de_fold(pp, COMPLETO, n_rep=N_REP)[tarde]
    a4, _ = auc_dentro_del_dia_en(pp4.assign(p=p4))
    ac, _ = auc_dentro_del_dia_en(pp4.assign(p=pc))
    ic_dif, ic4, icc = ic_dif_dentro_del_dia(pp4, p4, pc)
    # and the same difference in the metric from day 4, which is the one that was already there
    _, ic_dia4 = c15.bootstrap_auc(pp4, p4, pc, n=N_BOOT)
    out = pd.DataFrame([{
        "metrica": "AUC dentro del dia (metrica comun)",
        "cuatro_variables": a4, "completo": ac, "diferencia": ac - a4,
        "ic_bajo": ic_dif[0], "ic_alto": ic_dif[1],
        "ic_excluye_0": bool(ic_dif[0] > 0 or ic_dif[1] < 0),
        "ic_cuatro_bajo": ic4[0], "ic_cuatro_alto": ic4[1],
        "ic_completo_bajo": icc[0], "ic_completo_alto": icc[1]},
        {"metrica": "AUC desde el dia 4 (la que ya reportaba la 3.3)",
         "cuatro_variables": roc_auc_score(pp4["y"], p4),
         "completo": roc_auc_score(pp4["y"], pc),
         "diferencia": roc_auc_score(pp4["y"], pc) - roc_auc_score(pp4["y"], p4),
         "ic_bajo": ic_dia4[0], "ic_alto": ic_dia4[1],
         "ic_excluye_0": bool(ic_dia4[0] > 0 or ic_dia4[1] < 0),
         "ic_cuatro_bajo": np.nan, "ic_cuatro_alto": np.nan,
         "ic_completo_bajo": np.nan, "ic_completo_alto": np.nan}])
    out.round(5).to_csv(TABLAS / "39_dif_dentro_del_dia.csv", index=False)
    print(out.round(4).to_string(index=False))
    return out


# ----------------------------------------------------------------------- D
def parte_d(pp):
    print("\n=== D. The forecast without knowing the future recipe ===")
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    pp4 = pp[tarde].reset_index(drop=True)
    variantes = {
        "completo (con baja_T_manana)": COMPLETO,
        "sin baja_T_manana (receta solo del pasado)": DIA + ["temperatura", "bajo_T_hoy"] + MEDICIONES,
        "sin receta (dia + mediciones)": DIA + MEDICIONES,
    }
    pred = {k: c15.predicciones_fuera_de_fold(pp, v, n_rep=N_REP)[tarde] for k, v in variantes.items()}
    base = pred["completo (con baja_T_manana)"]
    filas = []
    for k, p in pred.items():
        dentro, _ = auc_dentro_del_dia_en(pp4.assign(p=p))
        fila = {"variante": k, "auc_dia4mas": roc_auc_score(pp4["y"], p),
                "auc_dentro_del_dia": dentro}
        if k != "completo (con baja_T_manana)":
            _, ic = c15.bootstrap_auc(pp4, base, p, n=N_BOOT)
            ic_d, _, _ = ic_dif_dentro_del_dia(pp4, base, p)
            fila.update({"dif_vs_completo_dia4mas": roc_auc_score(pp4["y"], p) - roc_auc_score(pp4["y"], base),
                         "ic_bajo": ic[0], "ic_alto": ic[1],
                         "dif_vs_completo_dentro_del_dia": dentro - auc_dentro_del_dia_en(pp4.assign(p=base))[0],
                         "ic_dentro_bajo": ic_d[0], "ic_dentro_alto": ic_d[1]})
        filas.append(fila)
    out = pd.DataFrame(filas)
    out.round(5).to_csv(TABLAS / "39_receta_futura.csv", index=False)
    print(out.round(4).to_string(index=False))
    return out


# ----------------------------------------------------------------------- E
def parte_e(pp):
    """Per-fold average of the within-day AUC, for the eleven entries."""
    print("\n=== E. Per-fold average for the eleven entries of Table 4 ===")
    pp = pp.copy()
    pp["dph"] = pp.groupby("cult")["ph"].diff()
    pp["dglutamina"] = pp.groupby("cult")["glutamina"].diff()
    pp["dglucosa"] = pp.groupby("cult")["glucosa"].diff()
    pp["dpo2"] = pp.groupby("cult")["po2"].diff()
    raw_l, _ = c15.qc_gases(cargar("Raw Data"))
    lac = raw_l.sort_values("day").set_index(["cult", "day"])["[Lactate]"]
    pp["lactato"] = [lac.get((c, d), np.nan) for c, d in zip(pp["cult"], pp["dia"])]
    pp["lactato"] = pp.groupby("cult")["lactato"].ffill()
    pp["dlactato"] = pp.groupby("cult")["lactato"].diff()
    pp = s33.arma_mu_y_q(raw_l, pp)
    pp["dph_s"] = (pp.groupby("cult")["ph"]
                   .transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
                   .groupby(pp["cult"]).diff())

    regresiones = {
        "B0_calendario": DIA,
        "B1_Zalai2015_receta_pH_T": DIA + RECETA,
        "B2_Li2026_pH": DIA + ["ph", "dph"],
        "B3_Okamura2024a_O2_glutamina": DIA + ["po2", "dpo2", "glutamina", "dglutamina"],
        "B4_Kotidis2019_freno_lactato": DIA + ["lactato", "dlactato"],
        "B5_Sietaram2025_glucosa": DIA + ["glucosa", "dglucosa"],
        "B6_Torres2024_glutamina": DIA + ["glutamina", "dglutamina"],
        "B8_este_trabajo_4var": DIA + ["vcd", "dvcd", "ph"],
        "B9_este_trabajo_23var": COMPLETO,
    }
    acum = {k: [0.0, 0.0, []] for k in list(regresiones) +
            ["B2f_Li2026_regla_de_pH (fiel)", "B7f_BenYahia2016_segmentada_en_mu (fiel)"]}

    rejilla_li = np.nanquantile(pp["dph_s"], np.linspace(0.5, 0.98, 25))
    for i, (tr, te) in enumerate(pliegues(pp)):
        d_tr, d_te = pp.iloc[tr], pp.iloc[te]
        for k, cols in regresiones.items():
            m = c15.modelo_robusto().fit(d_tr[cols], d_tr["y"])
            g = d_te.assign(p=m.predict_proba(d_te[cols])[:, 1])
            a, ev = auc_dentro_del_dia_en(g[g["dia"] >= DIA_MINIMO])
            if np.isfinite(a) and ev:
                acum[k][0] += a * ev
                acum[k][1] += ev
                acum[k][2].append(a)

        # faithful Ben Yahia: breaks estimated on training only (script 33)
        m_tr = np.isfinite(d_tr["mu"]) & np.isfinite(d_tr["q"])
        if m_tr.sum() >= 30:
            modelo = s33.elige_quiebres(d_tr.loc[m_tr, "mu"].to_numpy(),
                                        d_tr.loc[m_tr, "q"].to_numpy())
            mu_te = d_te["mu"].to_numpy()
            pred = np.where(np.isfinite(mu_te),
                            -s33.predice_segmentada(modelo, np.nan_to_num(mu_te)), np.nan)
            g = d_te.assign(p=pred).dropna(subset=["p"])
            a, ev = auc_dentro_del_dia_en(g[g["dia"] >= DIA_MINIMO])
            if np.isfinite(a) and ev:
                kk = "B7f_BenYahia2016_segmentada_en_mu (fiel)"
                acum[kk][0] += a * ev
                acum[kk][1] += ev
                acum[kk][2].append(a)

        # faithful Li: threshold chosen on training only (script 33)
        mejor_u, mejor_a = None, -np.inf
        for u in rejilla_li:
            s = (d_tr["dph_s"].to_numpy() >= u).astype(float)
            try:
                a_u, _ = s27.auc_dentro_del_dia(d_tr.reset_index(drop=True), s)
            except (ValueError, ZeroDivisionError):
                continue
            if np.isfinite(a_u) and a_u > mejor_a:
                mejor_u, mejor_a = u, a_u
        if mejor_u is not None:
            g = d_te.assign(p=(d_te["dph_s"].to_numpy() >= mejor_u).astype(float))
            a, ev = auc_dentro_del_dia_en(g[g["dia"] >= DIA_MINIMO])
            if np.isfinite(a) and ev:
                kk = "B2f_Li2026_regla_de_pH (fiel)"
                acum[kk][0] += a * ev
                acum[kk][1] += ev
                acum[kk][2].append(a)
        print(f"  fold {i + 1}/25 done", end="\r", flush=True)

    # the pooled ones, with the same run, to put the two side by side
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    pp4 = pp[tarde].reset_index(drop=True)
    agr = {}
    for k, cols in regresiones.items():
        p = c15.predicciones_fuera_de_fold(pp, cols, n_rep=N_REP)
        agr[k] = auc_dentro_del_dia_en(pp4.assign(p=p[tarde]))[0]
    p_by, _ = s33.fuera_de_fold_ben_yahia(pp)
    agr["B7f_BenYahia2016_segmentada_en_mu (fiel)"] = auc_dentro_del_dia_en(
        pp4.assign(p=p_by[tarde]))[0]
    p_li, _ = s33.fuera_de_fold_li(pp)
    agr["B2f_Li2026_regla_de_pH (fiel)"] = auc_dentro_del_dia_en(pp4.assign(p=p_li[tarde]))[0]

    filas = []
    for k, (num, den, vals) in acum.items():
        prom = num / den if den else np.nan
        filas.append({"entrada": k, "auc_dentro_del_dia_agrupada": agr.get(k, np.nan),
                      "auc_dentro_del_dia_promediada": prom,
                      "diferencia": prom - agr.get(k, np.nan),
                      "pliegues_con_auc": len(vals),
                      "min_por_pliegue": float(np.min(vals)) if vals else np.nan,
                      "max_por_pliegue": float(np.max(vals)) if vals else np.nan})
    out = pd.DataFrame(filas).sort_values("auc_dentro_del_dia_promediada", ascending=False)
    out.round(5).to_csv(TABLAS / "39_promedio_por_pliegue_todas.csv", index=False)
    print("\n" + out.round(4).to_string(index=False))
    return out


def parte_f(pp):
    """P3, P4, P5 and the full model with the columns of Table 3.

    P3 and the full model are already in the table: they are repeated as a control,
    because if they did not reproduce 0.900 and 0.898 the other two would not be
    comparable.
    """
    print("\n=== F. Steps missing in Table 3 ===")
    s34 = import_module("34_anidada_y_dias_vacios")
    escalera = s34.escalera_de([f"d{k}" for k in range(3, 12)] + ["d12p"])
    y = pp["y"].to_numpy()
    tarde = (pp["dia"] >= DIA_MINIMO).to_numpy()
    pp4 = pp[tarde].reset_index(drop=True)
    pred = {k: c15.predicciones_fuera_de_fold(pp, escalera[k])
            for k in ("P3_dia_vcd_dvcd_ph", "P4_mas_pco2", "P5_mas_osmolalidad", "M3_completo")}
    filas = []
    for k, p in pred.items():
        n_par = len(escalera[k]) + 1          # +1 for the intercept, as in script 27
        filas.append({"modelo": k, "n_parametros": n_par,
                      "eventos_por_parametro": round(int(y.sum()) / n_par, 2),
                      "auc_todas": roc_auc_score(y, p),
                      "auc_dia4mas": roc_auc_score(y[tarde], p[tarde]),
                      "auc_dentro_del_dia": s27.auc_dentro_del_dia(pp4, p[tarde])[0]})
    out = pd.DataFrame(filas)
    out.round(5).to_csv(TABLAS / "39_escalones_tabla3.csv", index=False)
    print(out.round(4).to_string(index=False))
    return out


def main() -> None:
    raw, raw_l, et, pp = datos_base()
    print(f"{len(pp)} rows, {pp['cult'].nunique()} cultures, {int(pp['y'].sum())} events\n")
    parte_a(pp)
    parte_b(raw, raw_l, et)
    parte_c(pp)
    parte_d(pp)
    parte_e(pp)
    parte_f(pp)
    print(f"\nTables in {TABLAS}")
    print("POST HOC analysis: verification recalculations requested in review.")


if __name__ == "__main__":
    main()
