"""22 - Answer to Dr. Kontoravdi's questions (e-mail of 13 Oct 2026).

The project is frozen; these three analyses are an exception because Dr.
Kontoravdi asks for them or because they answer those questions directly. The
success criteria were fixed BEFORE running the script (see project notes):

A. 2-DAY ANTICIPATION
   Same daily risk model as script 15 (gas QC, RobustScaler, L2 C = 1,
   validation grouped by culture 5 x 5, bootstrap of cultures), but with the
   measurements up to day t-1 (lead = 2 in script 12). The temperature recipe is
   still known because it was scheduled.
   Success: the 95% CI of the improvement over the day-only model does not
   include 0. A reduced model is added (day + recipe + VCD and its change) to see
   whether almost all the signal comes from growth (descriptive, no criterion).

B. LEAVING OUT A VOLUME GROUP
   Training is with all cultures except those of a large group (>= 15 cultures)
   and evaluation is on that group. Small groups always train. It is compared
   against the day-only model trained the same way.
   Success: the full model beats the day-only one in at least 2 of 3 groups (AUC
   difference > 0; the CI by bootstrap of the cultures of the evaluated group is
   reported).

C. PCA OF THE CULTURES (descriptive, no hypothesis test)
   One row per culture: trajectories of days 1 to 9 (the last day all cultures
   have) of VCD, glucose, glutamine, glutamate, ammonium, pH, pCO2, pO2,
   osmolality and lactate. Gaps within the culture by linear interpolation and,
   if they remain, the column median; then standardization. It is coloured by
   temperature change, volume group and shift day, and repeated within the group
   that has cultures with and without temperature change (to separate something
   of temperature from process).
   The explained variance is reported, and what fraction of the variance of PC1
   and PC2 is associated with group and temperature change (eta squared).

Run:  python analysis/22_preguntas_kontoravdi.py

Developed by Arturo Rodriguez.
"""

import warnings
from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from _comun import FIGURAS, TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
est = import_module("12_estado_celular")
c15 = import_module("15_correcciones_auditoria")

DIA = [f"d{k}" for k in range(3, 12)] + ["d12p"]
RECETA = ["temperatura", "bajo_T_hoy", "baja_T_manana"]
MEDIC = list(est.MEDICIONES.values()) + ["dvcd"]
M3 = DIA + RECETA + MEDIC
SOLO_VCD = DIA + RECETA + ["vcd", "dvcd"]


# ---------------------------------------------------------------- A
def anticipacion(raw_l, et):
    filas, por_dia = [], []
    for adelanto in (1, 2):
        pp = est.persona_periodo(raw_l, et, adelanto=adelanto)
        p0 = c15.predicciones_fuera_de_fold(pp, DIA)
        for nombre, cols in (("completo", M3), ("dia + receta + VCD", SOLO_VCD)):
            p = c15.predicciones_fuera_de_fold(pp, cols)
            ic, ic_dif = c15.bootstrap_auc(pp, p0, p)
            auc0, auc = roc_auc_score(pp["y"], p0), roc_auc_score(pp["y"], p)
            filas.append({"adelanto_dias": adelanto, "modelo": nombre, "auc_solo_dia": auc0, "auc": auc,
                          "auc_ic_bajo": ic[0], "auc_ic_alto": ic[1], "mejora": auc - auc0,
                          "mejora_ic_bajo": ic_dif[0], "mejora_ic_alto": ic_dif[1],
                          "filas": len(pp), "eventos": int(pp["y"].sum())})
            if nombre == "completo":
                for d_, g in pp.assign(p=p).groupby("dia"):
                    if g["y"].sum() >= 5 and (g["y"] == 0).sum() >= 5:
                        por_dia.append({"adelanto_dias": adelanto, "dia": d_, "eventos": int(g["y"].sum()),
                                        "en_riesgo": len(g), "auc": roc_auc_score(g["y"], g["p"])})
    return pd.DataFrame(filas), pd.DataFrame(por_dia)


# ---------------------------------------------------------------- B
def grupo_fuera(raw_l, et, n_boot=c15.N_BOOT_AUC):
    pp = est.persona_periodo(raw_l, et, adelanto=1)
    n_por_grupo = pp.groupby("grupo")["cult"].nunique()
    grandes = [g for g, n in n_por_grupo.items() if n >= 15]
    rng = np.random.default_rng(c15.SEED)
    filas = []
    for g in grandes:
        tr, te = pp[pp["grupo"] != g], pp[pp["grupo"] == g].copy()
        # constant columns in the evaluated group do no harm: the model is fitted with the rest
        p0 = c15.modelo_robusto().fit(tr[DIA], tr["y"]).predict_proba(te[DIA])[:, 1]
        p3 = c15.modelo_robusto().fit(tr[M3], tr["y"]).predict_proba(te[M3])[:, 1]
        y = te["y"].to_numpy()
        auc0, auc3 = roc_auc_score(y, p0), roc_auc_score(y, p3)
        cults = te["cult"].unique()
        idx = {c: np.where(te["cult"].to_numpy() == c)[0] for c in cults}
        difs = []
        for _ in range(n_boot):
            f = np.concatenate([idx[c] for c in rng.choice(cults, len(cults), replace=True)])
            if y[f].min() == y[f].max():
                continue
            difs.append(roc_auc_score(y[f], p3[f]) - roc_auc_score(y[f], p0[f]))
        filas.append({"grupo_fuera": f"{g:.5f}", "cultivos": len(cults), "eventos": int(y.sum()),
                      "auc_solo_dia": auc0, "auc_completo": auc3, "mejora": auc3 - auc0,
                      "mejora_ic_bajo": np.percentile(difs, 2.5), "mejora_ic_alto": np.percentile(difs, 97.5)})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- C
VARS_PCA = {"VCD": "VCD", "[Glucose]": "glucose", "[Glutamine]": "glutamine", "[Glutamate]": "glutamate",
            "[NH3]": "ammonium", "pH": "pH", "pCO2": "pCO2", "pO2": "pO2", "Osmolality": "osmolality",
            "[Lactate]": "lactate"}
DIAS_PCA = range(1, 10)


def matriz_pca(raw_l, cultivos):
    filas = {}
    for c in cultivos:
        g = raw_l[raw_l["cult"] == c].set_index("day").sort_index()
        g = g[~g.index.duplicated()].reindex(range(1, int(g.index.max()) + 1))
        g = g[list(VARS_PCA)].interpolate(limit_area="inside").loc[list(DIAS_PCA)]
        filas[c] = {f"{VARS_PCA[v]}_d{d}": g.loc[d, v] for v in VARS_PCA for d in DIAS_PCA}
    X = pd.DataFrame(filas).T
    faltantes = X.isna().mean().mean()
    X = X.fillna(X.median())
    return X, faltantes


def eta2(valores, etiquetas):
    """Fraction of the variance of a component explained by a categorical variable."""
    df = pd.DataFrame({"v": valores, "e": etiquetas})
    total = ((df["v"] - df["v"].mean()) ** 2).sum()
    entre = df.groupby("e")["v"].apply(lambda s: len(s) * (s.mean() - df["v"].mean()) ** 2).sum()
    return entre / total


def pca(raw_l, et):
    rec = pd.read_csv(TABLAS / "receta_temperatura.csv", index_col="cult")
    info = et[~et["excluir"]].join(rec[["tshift"]])
    vol = raw_l.groupby("cult")["Culture Volume"].first().round(5)
    info["grupo"] = vol.reindex(info.index)
    X, faltantes = matriz_pca(raw_l, info.index)
    Z = StandardScaler().fit_transform(X)
    modelo = PCA(n_components=5).fit(Z)
    S = pd.DataFrame(modelo.transform(Z)[:, :2], index=X.index, columns=["PC1", "PC2"]).join(info)
    cargas = pd.DataFrame(modelo.components_[:2].T, index=X.columns, columns=["PC1", "PC2"])
    # average loading per variable (sum over days) to read what each axis means
    cargas_var = cargas.groupby(cargas.index.str.rsplit("_d", n=1).str[0]).mean()
    resumen = {"faltantes_rellenados": faltantes,
               **{f"var_explicada_PC{i + 1}": v for i, v in enumerate(modelo.explained_variance_ratio_)}}
    for pc in ("PC1", "PC2"):
        resumen[f"eta2_{pc}_grupo"] = eta2(S[pc], S["grupo"])
        resumen[f"eta2_{pc}_tshift"] = eta2(S[pc], S["tshift"])
    # within the group with cultures with and without temperature change (>= 5 of each)
    mixto = [g for g, s in S.groupby("grupo") if (s["tshift"] == 1).sum() >= 5 and (s["tshift"] == 0).sum() >= 5]
    dentro = None
    if mixto:
        g = mixto[0]
        sub = X.loc[S.index[S["grupo"] == g]]
        Zg = StandardScaler().fit_transform(sub)
        mg = PCA(n_components=2).fit(Zg)
        dentro = pd.DataFrame(mg.transform(Zg), index=sub.index, columns=["PC1", "PC2"]).join(info)
        resumen["grupo_mixto"] = f"{g:.5f}"
        resumen["grupo_mixto_n_con_T"] = int((dentro["tshift"] == 1).sum())
        resumen["grupo_mixto_n_sin_T"] = int((dentro["tshift"] == 0).sum())
        resumen["grupo_mixto_var_PC1"] = mg.explained_variance_ratio_[0]
        resumen["grupo_mixto_var_PC2"] = mg.explained_variance_ratio_[1]
        resumen["grupo_mixto_eta2_PC1_tshift"] = eta2(dentro["PC1"], dentro["tshift"])
        resumen["grupo_mixto_eta2_PC2_tshift"] = eta2(dentro["PC2"], dentro["tshift"])
    return S, cargas_var, pd.Series(resumen), dentro


def figura_pca(S, dentro, resumen):
    AZUL, NARANJA, AQUA, GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#8a8986"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
    v1, v2 = resumen["var_explicada_PC1"], resumen["var_explicada_PC2"]
    xl, yl = f"PC1 ({v1:.0%} of variance)", f"PC2 ({v2:.0%})"
    for val, col, lab in ((0, GRIS, "no temperature shift"), (1, AZUL, "temperature shift")):
        s = S[S["tshift"] == val]
        ax[0].scatter(s["PC1"], s["PC2"], s=18, color=col, label=f"{lab} (n={len(s)})", edgecolor="white", lw=0.5)
    ax[0].set_title("A · by temperature shift", loc="left")
    # groups ordered by volume (smallest to largest), as in the "group left out" table
    conteo = S["grupo"].value_counts()
    grandes = sorted(g for g, n in conteo.items() if n >= 15)
    nombres = ["lowest volume", "intermediate volume", "highest volume"]
    paleta = [AQUA, NARANJA, AZUL]
    for g, col, nom in zip(grandes, paleta, nombres):
        s = S[S["grupo"] == g]
        ax[1].scatter(s["PC1"], s["PC2"], s=18, color=col, label=f"{nom} (n={len(s)})", edgecolor="white", lw=0.5)
    s = S[~S["grupo"].isin(grandes)]
    ax[1].scatter(s["PC1"], s["PC2"], s=18, color=GRIS, edgecolor="white", lw=0.5)
    ax[1].scatter([], [], color=GRIS, s=18, label=f"small groups (n={len(S[~S['grupo'].isin(grandes)])})")
    ax[1].set_title("B · by volume group", loc="left")
    sc = ax[2].scatter(S["PC1"], S["PC2"], s=18, c=S["dia"].where(S["evento"]), cmap="viridis",
                       edgecolor="white", lw=0.5)
    cens = S[~S["evento"]]
    ax[2].scatter(cens["PC1"], cens["PC2"], s=18, color=GRIS, label="no shift")
    fig.colorbar(sc, ax=ax[2], label="shift day")
    ax[2].set_title("C · by shift day", loc="left")
    for a in ax[:3]:
        a.set_xlabel(xl); a.set_ylabel(yl)
    for a in ax[:2]:
        a.legend(frameon=False, fontsize=7)
    ax[2].legend(frameon=False, fontsize=7)
    if dentro is not None:
        for val, col, lab in ((0, GRIS, "no T shift"), (1, AZUL, "T shift")):
            s = dentro[dentro["tshift"] == val]
            ax[3].scatter(s["PC1"], s["PC2"], s=18, color=col, label=f"{lab} (n={len(s)})", edgecolor="white", lw=0.5)
        ax[3].set_title("D · PCA within the mixed volume group", loc="left")
        ax[3].set_xlabel(f"PC1 ({resumen['grupo_mixto_var_PC1']:.0%})")
        ax[3].set_ylabel(f"PC2 ({resumen['grupo_mixto_var_PC2']:.0%})")
        ax[3].legend(frameon=False, fontsize=7)
    fig.text(0.5, -0.04, "One point per culture: days 1-9 of VCD, glucose, glutamine, glutamate, ammonium, pH, "
             "pCO2, pO2, osmolality and lactate (min-max data, standardised). Descriptive only. "
             "Panel A omits culture C27 (no temperature record); 104 cultures in B-C.",
             ha="center", fontsize=8, color="#52514e")
    fig.tight_layout()
    fig.savefig(FIGURAS / "fig6_pca_cultivos_en.png")
    plt.close(fig)


def main() -> None:
    raw = cargar("Raw Data")
    raw_l, _ = c15.qc_gases(raw)
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")

    print("=== A. 1 and 2 day anticipation ===")
    a, a_dia = anticipacion(raw_l, et)
    print(a.round(3).to_string(index=False))
    print(a_dia.round(3).to_string(index=False))
    a.round(4).to_csv(TABLAS / "kontoravdi_anticipacion.csv", index=False)
    a_dia.round(3).to_csv(TABLAS / "kontoravdi_anticipacion_por_dia.csv", index=False)

    print("\n=== B. Leaving out a volume group ===")
    b = grupo_fuera(raw_l, et)
    print(b.round(3).to_string(index=False))
    print("criterion (wins in >= 2 of 3):", int((b["mejora"] > 0).sum()), "of", len(b))
    b.round(4).to_csv(TABLAS / "kontoravdi_grupo_fuera.csv", index=False)

    print("\n=== C. PCA ===")
    S, cargas, resumen, dentro = pca(raw_l, et)
    print(resumen.apply(lambda v: round(float(v), 3) if isinstance(v, (int, float, np.floating, np.integer)) else v).to_string())
    print("average loadings per variable:")
    print(cargas.round(3).sort_values("PC1").to_string())
    figura_pca(S, dentro, resumen)
    resumen.to_frame("valor").to_csv(TABLAS / "kontoravdi_pca_resumen.csv")
    cargas.round(4).to_csv(TABLAS / "kontoravdi_pca_cargas.csv")
    S.round(4).to_csv(TABLAS / "kontoravdi_pca_puntajes.csv")


if __name__ == "__main__":
    main()
