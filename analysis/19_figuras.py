"""19 - Final figures of the current analysis (scripts 11-18).

Generates in outputs/figuras/:
  fig1_perfiles_modelos.png   observed lactate vs model 1 and model 2 in 6 example
                              cultures (validation by culture), with the labelled shift
  fig2_riesgo_diario.png      predicted fraction F (cumulative probability that the
                              shift has already occurred) in the same cultures
  fig3_asociaciones.png       odds ratios per IQR with CI: all cultures and by
                              volume group
  fig4_temperatura.png        coincidence with the temperature change vs chance, and
                              shift day vs day-3 VCD
  fig5_comparacion_modelos.png 2-day error and shift hits by model

Colours: validated categorical palette (blue, orange, aqua) in fixed order; grey
is reserved for references (model 1, chance, all cultures).
The examples are chosen deterministically (for each shift day, the culture with
the median model 2 error), not because they look good.

Run:  python analysis/19_figuras.py

Developed by Arturo Rodriguez.
"""

import warnings
from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from _comun import FIGURAS, TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")
m1 = import_module("17_modelo1_crecimiento")
m2 = import_module("18_modelo2_dos_estados")

AZUL, NARANJA, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRIS, TINTA, TINTA2 = "#8a8986", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c8c7c2", "axes.labelcolor": TINTA2,
                     "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})

def guardar(fig, nombre):
    fig.savefig(FIGURAS / nombre)


def ejemplos(et, S):
    """One culture per shift day (4 to 8) and one censored.

    In each group the culture with the median model 2 error (profile RMSE, out of
    fold) is taken, so that the examples are typical and neither the best nor the
    worst. An earlier version took the first one in alphabetical order and got six
    cultures that the model underestimates, which do not represent the set (median
    bias of model 2 over all of them: almost zero).
    """
    err = pd.read_csv(TABLAS / "modelo2_por_cultivo.csv", index_col="cult")["M2_rmse_pred"]
    mod = et[(~et["excluir"])]

    def mediano(cands):
        e = err.reindex([x for x in cands if x in S]).dropna().sort_values()
        return e.index[(len(e) - 1) // 2] if len(e) else None

    elegidos = [mediano(mod.index[mod["evento"] & (mod["dia"] == d)]) for d in (4, 5, 6, 7, 8)]
    elegidos.append(mediano(mod.index[~mod["evento"]]))
    return [c for c in elegidos if c is not None]


def simulaciones(raw_l, et, S, cultivos_ej):
    """Out-of-fold simulations (same split as scripts 17-18) for the examples."""
    pp = est.persona_periodo(raw_l, et, adelanto=1)
    ciego = et.copy(); ciego["evento"] = False; ciego["tiempo"] = ciego["ultimo_dia"]
    ppc = est.persona_periodo(raw_l, ciego, adelanto=1)
    dia = [f"d{k}" for k in range(3, 12)] + ["d12p"]
    m3 = dia + ["temperatura", "bajo_T_hoy", "baja_T_manana"] + list(est.MEDICIONES.values()) + ["dvcd"]
    cult = np.array(sorted(S))
    out = {}
    for tr_i, te_i in GroupKFold(n_splits=5).split(cult, groups=cult):
        tr, te = cult[tr_i], cult[te_i]
        te_ej = [c for c in te if c in cultivos_ej]
        if not te_ej:
            continue
        todo = pd.concat([S[c] for c in tr])
        mu = (todo["ph_prev"].mean(), todo["pco2_prev"].mean())
        sd = (todo["ph_prev"].std(), todo["pco2_prev"].std())
        p1, _, _ = m1.ajustar(S, tr, 0.0, mu, sd)
        lam1 = m1.lambda_pooling(S, tr, p1, 0.0, mu, sd)
        p2 = m2.ajustar2(S, tr, et, mu, sd, True)
        lam2 = m2.lambda_pooling2(S, tr, et, p2, mu, sd, True)
        Fp = m2.riesgo_predicho(ppc, pp[pp["cult"].isin(tr)], m3, te_ej)
        for c in te_ej:
            s = S[c]
            sim1 = m1.simular(s, p1, m1.alfa_condicionada(s, p1, 0.0, mu, sd, lam1), 0.0, mu, sd)
            F = Fp[c].reindex(s.index).fillna(0).to_numpy()
            sim2 = m2.simular2(s, F, p2, m2.alfa_cond2(s, F, p2, mu, sd, lam2, True), mu, sd, True)
            out[c] = pd.DataFrame({"obs": s["L"], "m1": sim1, "m2": sim2, "F": F}, index=s.index)
    return out


def fig_perfiles(sims, raw, et, orden):
    fig, ejes = plt.subplots(2, 3, figsize=(10, 5.6), sharey=False)
    for ax, c in zip(ejes.flat, orden):
        d = sims[c]
        completo = raw[raw["cult"] == c].set_index("day")["[Lactate]"]
        ax.plot(completo.index, completo.values, "o", ms=3.5, color="#c8c7c2", zorder=1)
        ax.plot(d.index, d["obs"], "o", ms=4, color=TINTA, label="observed", zorder=3)
        ax.plot(d.index, d["m1"], "--", lw=2, color=GRIS, label="model 1 (no switch)", zorder=2)
        ax.plot(d.index, d["m2"], "-", lw=2, color=AZUL, label="model 2 (two states)", zorder=4)
        if et.loc[c, "evento"]:
            # the day is already in the title; a text label inside the panel covered points
            ax.axvline(et.loc[c, "dia"], color=NARANJA, lw=1.5, ls=":", zorder=0, label="labelled shift")
            titulo = f"{c} · labelled shift day {int(et.loc[c, 'dia'])}"
        else:
            titulo = f"{c} · no shift"
        ax.set_title(titulo, fontsize=9, color=TINTA, loc="left")
        ax.set_xlabel("day")
    for ax in ejes[:, 0]:
        ax.set_ylabel("lactate (normalised)")
    h, l = ejes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.5, -0.03, "Grey points: days outside the modelled window (after the VCD decline). "
             "Out-of-fold simulations; measured VCD.", ha="center", color=TINTA2, fontsize=8)
    fig.tight_layout()
    guardar(fig, "fig1_perfiles_modelos.png")
    plt.close(fig)


def fig_riesgo(sims, et, orden):
    fig, ejes = plt.subplots(2, 3, figsize=(10, 5.2), sharey=True)
    for ax, c in zip(ejes.flat, orden):
        d = sims[c]
        ax.step(d.index, d["F"], where="post", color=AZUL, lw=2)
        ax.axhline(0.5, color="#c8c7c2", lw=1)
        if et.loc[c, "evento"]:
            ax.axvline(et.loc[c, "dia"], color=NARANJA, lw=1.5, ls=":")
            ax.set_title(f"{c} · labelled shift day {int(et.loc[c, 'dia'])}", fontsize=9, loc="left", color=TINTA)
        else:
            ax.set_title(f"{c} · no shift", fontsize=9, loc="left", color=TINTA)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("day")
    for ax in ejes[:, 0]:
        ax.set_ylabel("predicted F\n(prob. that the shift has occurred)")
    fig.suptitle("Predicted fraction in the consumption state from the daily hazard model "
                 "(dotted orange line: labelled shift)", fontsize=10, color=TINTA, x=0.01, ha="left")
    fig.tight_layout()
    guardar(fig, "fig2_riesgo_diario.png")
    plt.close(fig)


def fig_asociaciones():
    conj = pd.read_csv(TABLAS / "or_por_iqr_conjunto.csv", index_col=0)
    grp = pd.read_csv(TABLAS / "or_por_iqr_por_grupo.csv")
    variables = ["vcd", "ph", "pco2", "amonio", "glutamina", "temperatura"]
    nombres = {"vcd": "VCD", "ph": "pH", "pco2": "pCO2", "amonio": "ammonium",
               "glutamina": "glutamine", "temperatura": "temperature"}
    grupos = sorted(grp["grupo"].unique(), key=float)
    colores = dict(zip(grupos, (AZUL, NARANJA, AQUA)))
    marcas = dict(zip(grupos, ("o", "s", "^")))
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for i, v in enumerate(variables):
        y0 = len(variables) - i
        f = conj.loc[v]
        ax.errorbar(f["or_por_iqr"], y0 + 0.3, xerr=[[f["or_por_iqr"] - f["ic_bajo"]], [f["ic_alto"] - f["or_por_iqr"]]],
                    fmt="D", color=TINTA, ms=6, lw=2, capsize=0, label="all cultures" if i == 0 else None)
        for k, g in enumerate(grupos):
            r = grp[(grp["grupo"] == g) & (grp["variable"] == v)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.errorbar(r["or_por_iqr"], y0 - 0.1 - 0.15 * k,
                        xerr=[[r["or_por_iqr"] - r["ic_bajo"]], [r["ic_alto"] - r["or_por_iqr"]]],
                        fmt=marcas[g], color=colores[g], ms=5, lw=1.5, capsize=0,
                        label=f"volume group {k + 1}" if i == 0 else None)
    ax.axvline(1, color=GRIS, lw=1)
    ax.set_xscale("log")
    ax.set_yticks([len(variables) - i for i in range(len(variables))])
    ax.set_yticklabels([nombres[v] for v in variables])
    ax.set_xlabel("odds ratio per IQR (log scale) · < 1 delays the shift, > 1 brings it forward")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Association with the shift in the daily hazard model (95% CI, culture bootstrap)",
                 fontsize=10, loc="left", color=TINTA)
    fig.tight_layout()
    guardar(fig, "fig3_asociaciones.png")
    plt.close(fig)


def fig_temperatura(raw, et):
    rec = pd.read_csv(TABLAS / "receta_temperatura.csv", index_col="cult")
    v3 = raw[raw["day"] == 3].set_index("cult")["VCD"]
    d = et[(~et["excluir"]) & et["evento"]].join(rec).join(v3.rename("vcd_d3"))
    t = d[d["tshift"] == 1]
    obs = np.mean(np.abs(t["dia"] - t["tshift_day"]) <= 1)
    rng = np.random.default_rng(0)
    nulo = [np.mean(np.abs(t["dia"].to_numpy() - rng.permutation(t["tshift_day"].to_numpy())) <= 1) for _ in range(5000)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    a.hist(nulo, bins=np.arange(0.3, 1.0, 1 / len(t)), color="#c8c7c2", edgecolor="#fcfcfb")
    a.axvline(obs, color=AZUL, lw=2)
    a.text(obs, a.get_ylim()[1] * 0.9, f"  observed {obs:.0%}", color=TINTA, fontsize=8)
    a.text(np.mean(nulo), a.get_ylim()[1] * 0.98, f"chance {np.mean(nulo):.0%}", color=TINTA2, fontsize=8, ha="center")
    a.set_xlabel(f"fraction of the {len(t)} cultures with the shift within ±1 day of the temperature shift")
    a.set_ylabel("permutations")
    a.set_title("Coincidence with the temperature shift vs chance", fontsize=10, loc="left", color=TINTA)
    # R² of a straight line day ~ day-3 VCD, by subset. Note: the 0.66 that was quoted
    # was only of the 34 cultures with a temperature change, not of all.
    r2 = lambda g: np.corrcoef(g["vcd_d3"], g["dia"])[0, 1] ** 2
    dv = d.dropna(subset=["vcd_d3"])
    for val, col, nombre in ((0, NARANJA, "no T shift"), (1, AZUL, "with T shift")):
        g = dv[dv["tshift"] == val]
        b.scatter(g["vcd_d3"], g["dia"] + rng.uniform(-0.12, 0.12, len(g)), s=22, color=col,
                  edgecolor="#fcfcfb", lw=0.8, label=f"{nombre} (n={len(g)}, R² {r2(g):.2f})")
    b.set_xlabel("VCD on day 3 (normalised)")
    b.set_ylabel("shift day (jitter ±0.12)")
    b.legend(frameon=False, fontsize=8)
    b.set_title(f"Day-3 VCD and shift day (all: n={len(dv)}, R² {r2(dv):.2f})", fontsize=10, loc="left",
                color=TINTA)
    fig.tight_layout()
    guardar(fig, "fig4_temperatura.png")
    plt.close(fig)


def fig_modelos():
    """Panel a: profile error by model. Panel b: shift-day hits against references."""
    r = pd.read_csv(TABLAS / "modelo2_resumen.csv").set_index("modelo")
    filas_a = [("perfil promedio", "mean profile", GRIS),
               ("M1 sin interruptor (script 17)", "model 1 (no switch)", GRIS),
               ("M2 control: riesgo solo con el dia", "model 2, day-only hazard (control)", "#a9a8a2"),
               ("M2 dos estados (F predicho)", "model 2 (predicted switch)", AZUL),
               ("M2 con el shift real", "model 2 with the labelled shift", "#86b6ef")]
    t = pd.read_csv(TABLAS / "modelo2_tiempo.csv").set_index("metodo")
    filas_b = [("dia mediano de entrenamiento (constante)", "always the median day", GRIS),
               ("M1 sin interruptor", "model 1", GRIS),
               ("M2 riesgo solo con el dia (control)", "model 2, day-only hazard", "#a9a8a2"),
               ("riesgo solo (primer dia con F >= 0.5)", "daily hazard alone (F ≥ 0.5)", NARANJA),
               ("M2 dos estados", "model 2", AZUL)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"wspace": 0.9})
    y = np.arange(len(filas_a))[::-1]
    for yi, (k, _, c) in zip(y, filas_a):
        v = r.loc[k, "rmse_perfil"]
        a.plot([0, v], [yi, yi], color=c, lw=2)
        a.plot(v, yi, "o", color=c, ms=8)
        a.text(v + 0.0012, yi, f"{v:.4f}", va="center", fontsize=8, color=TINTA)
    a.set_yticks(y); a.set_yticklabels([e for _, e, _ in filas_a])
    a.set_xlim(0, 0.075)
    a.set_xlabel("lactate profile error (RMSE, lower is better)")
    y = np.arange(len(filas_b))[::-1]
    for yi, (k, _, c) in zip(y, filas_b):
        ex, pm = t.loc[k, "exacto"] * 100, t.loc[k, "pm1"] * 100
        b.plot([ex, pm], [yi, yi], color=c, lw=2, alpha=0.5)
        b.plot(ex, yi, "o", color=c, ms=8, label="exact day" if yi == y[0] else None)
        b.plot(pm, yi, "o", mfc="#fcfcfb", mec=c, mew=2, ms=8, label="within ±1 day" if yi == y[0] else None)
        b.text(pm + 3.5, yi, f"{ex:.0f}% / {pm:.0f}%", va="center", fontsize=8, color=TINTA)
    b.set_yticks(y); b.set_yticklabels([e for _, e, _ in filas_b])
    b.set_xlim(0, 120)
    b.set_xlabel(f"cultures with the shift day correct (%, n = {int(t['cultivos'].iloc[0])})")
    b.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.text(0.5, -0.04, "Out of fold, with measured VCD (explanatory reconstruction, not a forecast). "
             "A culture with no simulated shift counts as a miss.", ha="center", color=TINTA2, fontsize=8)
    guardar(fig, "fig5_comparacion_modelos.png")
    plt.close(fig)


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    S = m1.series(raw_l, et, m1.CORTE_VCD)
    orden = ejemplos(et, S)
    print("example cultures:", orden)
    sims = simulaciones(raw_l, et, S, orden)
    fig_perfiles(sims, raw, et, orden)
    fig_riesgo(sims, et, orden)
    fig_asociaciones()
    fig_temperatura(raw, et)
    fig_modelos()
    # outputs/ is not committed; the README shows two summary figures (no series of
    # individual cultures), so they are copied to docs/figuras/, which is versioned
    import shutil
    destino = FIGURAS.parents[1] / "docs" / "figuras"
    destino.mkdir(parents=True, exist_ok=True)
    for nombre in ("fig3_asociaciones.png", "fig5_comparacion_modelos.png"):
        shutil.copy(FIGURAS / nombre, destino / nombre)
    print("figures in", FIGURAS, "| copies for the README in", destino)


if __name__ == "__main__":
    main()
