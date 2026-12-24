"""Check that every figure in the README matches the analysis outputs.

Each entry says where the number comes from and how it must appear in the text.
If any is missing, the script exits with code 1.

Requires the analysis/ scripts and the example to have been run first:
    python examples/validar_detector_sintetico.py
    python docs/verificar_readme.py

Developed by Arturo Rodriguez.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
TAB = RAIZ / "outputs" / "tablas"
sys.path.insert(0, str(RAIZ / "analysis"))
sys.path.insert(0, str(RAIZ / "src"))


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def pm(x):
    return f"{x:+.3f}"


def leer(nombre, **kw):
    return pd.read_csv(TAB / nombre, **kw)


def cifras() -> list[tuple[str, str]]:
    c: list[tuple[str, str]] = []

    # --- labels
    et = leer("etiquetas_evento.csv", index_col="cult")
    mod = et[~et["excluir"]]
    ev = mod[mod["occurred"]]
    dias = ev["day"].value_counts().sort_index()
    c += [
        ("cultivos con shift", f"**{int(et['occurred'].sum())} of {len(et)} cultures shift**"),
        ("excluidos", f"{int(et['excluir'].sum())} cultures shift **inside**"),
        ("conjunto de modelado",
         f"**{len(mod)} cultures: {len(ev)} with an event and {len(mod) - len(ev)} censored**"),
        ("distribucion de dias",
         f"({int(dias[5])} cultures on day 5, {int(dias[6])} on day 6, {int(dias[7])} on day "
         f"7, {int(dias[8])} on day 8, {int(dias[9])} on day 9 and {int(dias[11])} on day 11)"),
        ("eventos a un dia del cierre",
         f"{int((ev['day'] == 5).sum())} of {len(ev)} events occur only one"),
        ("eventos en tres dias", f"{int(dias[[5, 6, 7]].sum())} of the {len(ev)} events fall on three days"),
    ]

    # --- regla del maximo global, mismos parametros
    from _comun import cargar
    from lactateshift.detect import regularize, smooth
    raw = cargar("Raw Data")
    n_global = 0
    for _, d in raw.groupby("cult"):
        d = d.sort_values("day")
        _, v = regularize(d["day"], d["[Lactate]"])
        s = smooth(v, 3)
        i = int(np.argmax(s))
        if (i < len(s) - 2 and np.all(np.diff(s)[i:i + 2] < 0)
                and (s[i] - s[i + 1:].min()) / s[i] >= 0.30):
            n_global += 1
    c.append(("regla del maximo global", f"detects {n_global} of 106 cultures"))

    # --- refinamiento en datos reales
    rr = leer("refine_real.csv").set_index("desplazamiento")["cultivos"]
    movidos = int(rr.drop(0.0, errors="ignore").sum())
    c.append(("refinamiento en datos reales",
              f"moves the day in {movidos} of {int(rr.sum())} cultures: "
              f"{int(rr.get(-1.0, 0))} backwards and {int(rr.get(1.0, 0))} forwards"))

    # --- detector sintetico
    ds = leer("detector_sintetico.csv")
    s1f, s1t = ds[(ds.seed == 1) & ~ds.refine_peak].iloc[0], ds[(ds.seed == 1) & ds.refine_peak].iloc[0]
    agg = ds.groupby("refine_peak").agg(sesgo=("sesgo_medio", "mean"), ex=("exactos", "sum"),
                                        det=("detectados", "sum"), real=("con_shift_real", "sum"),
                                        fp=("falsos_positivos", "sum"))
    a0, a1 = agg.loc[False], agg.loc[True]
    c += [
        ("sesgo 10 semillas", f"from {a0.sesgo:.2f} to {a1.sesgo:.2f} days".replace("-", "−")),
        ("exactos 10 semillas", f"from {a0.ex / a0.det * 100:.1f}% to {a1.ex / a1.det * 100:.1f}%"),
        ("deteccion sintetica", f"detects {a1.det / a1.real * 100:.1f}% of shifts"),
        ("falsos positivos", "no false positives" if a1.fp == 0 else f"{int(a1.fp)} false positives"),
        ("semilla 1", f"from {s1f.sesgo_medio:.2f} to {s1t.sesgo_medio:.2f} days, from "
         f"{int(s1f.exactos)}/{int(s1f.detectados)} to {int(s1t.exactos)}/{int(s1t.detectados)}".replace("-", "−")),
    ]

    # --- regression
    r = leer("resultados_regresion.csv").set_index(["conjunto", "modelo"])["MAE_dias"]
    c += [
        ("tabla nucleo", f"| Core (28) | {f3(r['nucleo', 'baseline (mediana)'])} | "
         f"{f3(r['nucleo', 'ridge'])} | **{f3(r['nucleo', 'random forest'])}** |"),
        ("tabla extendidas", f"| + glutamine and osmolality (36) | {f3(r['nucleo+extendidas', 'baseline (mediana)'])} | "
         f"{f3(r['nucleo+extendidas', 'ridge'])} | {f3(r['nucleo+extendidas', 'random forest'])} |"),
        ("tabla control", f"| Reactor scale only (control) | {f3(r['control: solo escala', 'baseline (mediana)'])} | "
         f"{f3(r['control: solo escala', 'ridge'])} | {f3(r['control: solo escala', 'random forest'])} |"),
        ("cifra destacada", f"**About the {f3(r['nucleo', 'random forest'])}.**"),
    ]

    # --- permutation
    p = leer("permutacion.csv").set_index("modelo")
    for nombre, etiqueta in [("ridge", "Ridge"), ("random forest", "Random Forest")]:
        x = p.loc[nombre]
        c.append((f"permutacion {nombre}",
                  f"| {etiqueta} | {f3(x.mae_observado)} | {f3(x.nulo_media)} ± {f3(x.nulo_sd)} | "
                  f"{f3(x.p_valor)} | {int(x.barajadas)} |"))

    # --- Cox
    cx = leer("cox.csv").iloc[0]
    c.append(("cox", f"c-index {f3(cx.c_index)}, against a permuted null of {f3(cx.nulo_media)} ± "
                     f"{f3(cx.nulo_sd)} (p = {f3(cx.p_valor)}, {int(cx.barajadas)} shuffles) and a "
                     f"scale-only control of {f3(cx.control_solo_escala)}"))

    # --- LOSO
    lo = leer("loso.csv")
    tab = {(m, e): v for m, e, v in zip(lo.modelo, lo.escala.astype(str), lo.mae)}
    for esc, n in [("0.00202", 43), ("0.00181", 18), ("0.0", 16)]:
        e = esc if esc != "0.0" else [k for k in ("0.0", "0.00000") if ("ridge", k) in tab][0]
        etq = esc if esc != "0.0" else "0.00000"
        c.append((f"LOSO {etq}", f"| {etq} | {n} | {f3(tab['baseline (mediana)', e])} | "
                                 f"{f3(tab['ridge', e])} | {f3(tab['random forest', e])} |"))
    c.append(("LOSO ponderado", f"| **Weighted** | | **{f3(tab['baseline (mediana)', 'ponderado'])}** | "
                                f"{f3(tab['ridge', 'ponderado'])} | {f3(tab['random forest', 'ponderado'])} |"))
    b0 = [k for k in ("0.00202",) if ("ridge", k) in tab][0]
    c.append(("Ridge gana en una escala", f"gets {f3(tab['ridge', b0])} against "
                                          f"{f3(tab['baseline (mediana)', b0])} for the baseline"))
    rf_peor = sum(tab['random forest', k] > tab['baseline (mediana)', k]
                  for k in {k2 for (_, k2) in tab if k2 != 'ponderado'})
    c.append(("RF empeora en cuantas escalas", "worse on all three scales" if rf_peor == 3
              else f"worse on {rf_peor} of the three scales"))
    sb = leer("aud_b_loso_sin_escala.csv").set_index(["variables", "modelo"])["mae_ponderado"]
    c.append(("LOSO sin escala", f"(Random Forest {f3(sb['SIN ' + chr(39) + 'escala' + chr(39), 'random forest'])} against "
                                 f"{f3(sb['con ' + chr(39) + 'escala' + chr(39) + ' entre las variables', 'random forest'])})"))

    # --- per-scale baseline
    bp = leer("baseline_por_escala.csv").set_index(["modelo", "baseline"])
    for (m, b), etq in [(("random forest", "mediana global"), "| Random Forest vs global median |"),
                        (("random forest", "mediana de la escala"), "| **Random Forest vs scale median** |"),
                        (("ridge", "mediana global"), "| Ridge vs global median |"),
                        (("ridge", "mediana de la escala"), "| Ridge vs scale median |")]:
        x = bp.loc[(m, b)]
        if "**" in etq:
            s = f"{etq} **{pm(x.diferencia)}** | **[{pm(x.ic_bajo)}, {pm(x.ic_alto)}]** |"
        else:
            s = f"{etq} {pm(x.diferencia)} | [{pm(x.ic_bajo)}, {pm(x.ic_alto)}] |"
        c.append((f"bootstrap {m} vs {b}", s))
    mae7 = leer("baseline_por_escala_mae.csv", index_col=0)["mae"]
    c.append(("mediana de la escala sola", f"which on its own errs by {f3(mae7['escala'])} days"))
    c.append(("07 reproduce a 04", "ok" if abs(mae7["rf"] - r["nucleo", "random forest"]) < 1e-3
              else "07 y 04 dan cifras distintas para el mismo modelo"))

    de = leer("dentro_de_escala.csv").iloc[0]
    c += [
        ("dentro de escala mediana", f"| Median | {f3(de.mediana)} |"),
        ("dentro de escala ridge", f"| Ridge | {f3(de.ridge)} |"),
        ("dentro de escala RF", f"| Random Forest | {f3(de.random_forest)} |"),
        ("dentro de escala permutacion", f"{f3(de.nulo_media)} ± {f3(de.nulo_sd)} (p = {f3(de.p_valor)}, the minimum with "
                                         f"{int(de.barajadas)} shuffles)"),
    ]
    pdia = leer("baseline_por_escala_por_dia.csv")
    for _, x in pdia.iterrows():
        dia = int(x.dia)
        rf = f"**{f2(x.random_forest)}**" if dia in (5, 8, 9) else f2(x.random_forest)
        c.append((f"por dia {dia}", f"| {dia} | {int(x.n)} | {f2(x.mediana_escala)} | {rf} |"))

    # --- SHAP
    g = leer("shap_importancia_agrupada.csv", index_col=0).iloc[:, 0]
    c += [
        ("SHAP principal", f"(0.{int(round(g.iloc[0] * 100)):02d} of summed |SHAP|, against "
                           f"0.{int(round(g.iloc[1] * 100)):02d} for the next one, glucose)"
         if g.index[1] == "glucose" else f"second variable: {g.index[1]}"),
        ("rho SHAP-permutacion", f"(rank correlation {f2(leer('shap_rho.csv').iloc[0, 0])})"),
    ]
    ab = leer("shap_ablacion.csv").set_index("conjunto")["MAE_dias"]
    c += [
        ("ablacion todas", f"| All variables | {f3(ab['todas las variables'])} |"),
        ("ablacion solo", f"| Glutamate only | {f3(ab['solo glutamate'])} |"),
        ("ablacion sin", f"| All **without** glutamate | {f3(ab['todas SIN glutamate'])} |"),
    ]

    # split at the glutamate median (recomputed as in 05)
    from sklearn.impute import SimpleImputer
    t = leer("features_d1_4.csv", index_col="cult")
    t = t[~t["excluir"]]
    con = t[t["evento"]]
    meta = ["evento", "dia_evento", "tiempo", "excluir"]
    ext = [x for x in t.columns if x.startswith(("glutamine", "osmolality"))]
    nucleo = [x for x in t.columns if x not in meta + ext]
    X = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(con[nucleo]),
                     columns=nucleo, index=con.index)
    alto = X["glutamate_mean"] > X["glutamate_mean"].median()
    frac = pd.crosstab(alto, con["escala"].round(5)).max(axis=1) / alto.value_counts().sort_index()
    med = con["dia_evento"].groupby(alto).median()
    c.append(("glutamato y escala", f"{frac[True] * 100:.0f}% of the high group falls in a single reactor scale"))
    c.append(("glutamato y dia", f"(median {med[True]:.0f} against {med[False]:.0f})"))

    # --- additional controls (script 06)
    a = leer("aud_a_sin_lactato.csv").set_index("conjunto")["MAE"]
    c += [
        ("sin lactato: solo lactato", f"| Lactate variables only (6) | {f3(a['solo variables de lactato'])} |"),
        ("sin lactato: sin", f"| **No lactate variable at all (22)** | **{f3(a['SIN ninguna variable de lactato'])}** |"),
        ("sin lactato: todas", f"| All (28 variables) | {f3(a['todas'])} |"),
    ]
    cd = leer("aud_cd_sensibilidad_desempeno.csv")
    sinref = cd[(cd.suav == 3) & (cd.consec == 2) & (cd.umbral == 0.3) & (~cd.refine.astype(bool))].iloc[0]
    c += [
        ("mejora rango", f"between {f3(cd.mejora.min())} and {f3(cd.mejora.max())} days (median {f3(cd.mejora.median())})"),
        ("variante sin refine", f"excludes {int(sinref.excluidos)} cultures instead of 16 (improvement {f3(sinref.mejora)})"),
    ]

    # --- external validation (validacion_externa/, versioned files)
    ve = RAIZ / "validacion_externa"
    r = pd.read_csv(ve / "resultado.csv")
    ex = pd.read_csv(ve / "exploratorio.csv")
    from scipy.stats import beta
    k, n = int(r["acierto"].sum()), len(r)
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    por = r.groupby("definicion")["acierto"].agg(["sum", "count"])
    pico = r[r["definicion"] == "pico"]
    assert (pico["diferencia"] == 0).all(), "some 'pico' hit was not exact: check the table"
    fallos = ex[~ex["acierto"]].sort_values("caida_suavizada")
    c += [
        ("validacion externa: curvas y fuentes",
         f"It was tested on {n} curves from {r['articulo'].nunique()} sources"),
        ("validacion externa: resultado",
         f"**Result: {k} of {n} hits ({k / n:.0%}, 95% CI {lo * 100:.0f}-{hi * 100:.0f}%)"),
        ("validacion externa: pico",
         f"| The day of the maximum | {por.loc['pico', 'count']} | {por.loc['pico', 'sum']}, all on the exact day |"),
        ("validacion externa: sin shift",
         f"| That there was no shift | {por.loc['no_aplica', 'count']} | {por.loc['no_aplica', 'sum']} |"),
        ("validacion externa: inicio del consumo",
         f"| The start of consumption, with a gentle drop | {por.loc['inicio_consumo', 'count']} | "
         f"{por.loc['inicio_consumo', 'sum']} |"),
        ("validacion externa: caidas de los fallos",
         f"({fallos['caida_suavizada'].iloc[0]:.0%} in one curve and "
         f"{fallos['caida_suavizada'].iloc[1]:.0%} in the other"),
        ("limitacion: shifts suaves",
         f"failed on the {len(fallos)} curves where lactate dropped by less than 30%"),
        ("limitacion: censurados",
         f"the {len(mod) - len(ev)} censored cultures may include"),
    ]

    # --- isolated low points (analysis/08_puntos_aislados.py)
    pa = leer("puntos_aislados.csv")
    k_pa = int(pa["cambia"].sum())
    efecto = ("removing it changes the result of none" if k_pa == 0
              else f"removing it changes the result of {k_pa}")
    c.append(("puntos aislados",
              f"{len(pa)} of {len(et)} cultures have an isolated low point and {efecto}"))

    c += cifras_v2()

    # --- tests
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"],
                         cwd=RAIZ, capture_output=True, text=True,
                         env={**__import__("os").environ, "PYTHONPATH": str(RAIZ / "src")})
    n_tests = sum(1 for linea in out.stdout.splitlines() if "::" in linea)
    c.append(("numero de tests", f"{n_tests} tests, none depending on the copyrighted dataset"))
    return c


def cifras_v2() -> list[tuple[str, str]]:
    """Figures of the current case study (scripts 10-19)."""
    c: list[tuple[str, str]] = []

    # --- labels by specific rate (11)
    et = leer("etiquetas_evento_tasa.csv", index_col="cult")
    m = et[~et["excluir"]]
    ev = m[m["evento"]]
    n_ev, n_cens = len(ev), len(m) - len(ev)
    d = ev["dia"].value_counts().sort_index()
    c += [
        ("v2: conjunto", f"**{len(m)} cultures, {n_ev} with a shift and {n_cens} censored**"),
        ("v2: excluidos", f"{' and '.join(et[et['excluir']].index)} are excluded"),
        ("v2: distribucion",
         f"median {ev['dia'].median():.0f} ({d[4]:.0f} cultures on day 4, {d[5]:.0f} on day 5, "
         f"{d[6]:.0f} on day 6, {d[7]:.0f} on day 7, {d[8]:.0f} on day 8, {d[9]:.0f} on day 9 and {d[11]:.0f} on day 11)"),
    ]
    for D, txt in (("0.02", "2% per day, {} of {} shift days do not change"), ("0.05", "5%, {} of {}")):
        k = int((m[f"dia_D{D}"] == m["dia_D0.00"]).sum())
        c.append((f"v2: dilucion {D}", txt.format(k, m["dia_D0.00"].notna().sum())))
    qc = leer("qc_gases_enmascarados.csv")
    ce = leer("qc_gases_ceros.csv", index_col="variable")
    c.append(("v2: ceros de gases",
              f"There are {ce.loc['pCO2', 'lecturas_cero']} pCO2 zeros in {ce.loc['pCO2', 'cultivos']} cultures and "
              f"{ce.loc['pO2', 'lecturas_cero']} pO2 zeros in {ce.loc['pO2', 'cultivos']}"))
    c.append(("v2: QC gases", f"There are {len(qc)}: " +
              " and ".join(f"{r.cult} day {int(r.day)}" for r in qc.sort_values("cult", ascending=False).itertuples())))

    # --- risk model (15)
    mc = leer("metricas_corregidas.csv", index_col="modelo")
    s, m3 = mc.loc["solo dia"], mc.loc["M3"]
    c += [
        ("v2: AUC solo dia", f"| Day only | {s['auc']:.3f} |"),
        ("v2: AUC M3", f"| Day + measurements | **{m3['auc']:.3f}** (95% CI {m3['auc_ic_bajo']:.3f}-{m3['auc_ic_alto']:.3f}) |"),
        ("v2: mejora", f"Improvement: {m3['mejora']:+.3f} (95% CI {m3['mejora_ic_bajo']:+.3f} to {m3['mejora_ic_alto']:+.3f}"),
        ("v2: alarma", f"in {int(m3['exacto'])} of {n_ev} cultures"),
    ]
    for r in leer("auc_por_dia.csv").itertuples():
        c.append((f"v2: AUC dia {r.dia}", f"| {r.dia} | {r.eventos} | {r.en_riesgo} | {r.auc_M3:.3f} |"))

    # --- associations (15)
    orc = leer("or_por_iqr_conjunto.csv", index_col=0)
    # >= 10: no decimals; the bootstrap end varies ~0.1 between platforms
    fmt = lambda x: f"{x:.0f}" if x >= 10 else f"{x:.2f}"
    for v, nombre in (("vcd", "VCD"), ("ph", "pH"), ("pco2", "pCO2"), ("glutamina", "Glutamine"), ("amonio", "Ammonium")):
        r = orc.loc[v]
        txt = f"| {nombre} | {fmt(r['or_por_iqr'])} | {fmt(r['ic_bajo'])}-{fmt(r['ic_alto'])} |"
        if v == "vcd":  # upper end unstable between platforms: +-1 is accepted
            hi = round(r["ic_alto"])
            opciones = [f"| VCD | {fmt(r['or_por_iqr'])} | {fmt(r['ic_bajo'])}-{h} |" for h in (hi - 1, hi, hi + 1)]
            txt = next((o for o in opciones if o in (RAIZ / "README.md").read_text(encoding="utf-8")), txt)
        c.append((f"v2: OR {v}", txt))
    og = leer("or_por_iqr_por_grupo.csv")
    for v, txt in (("vcd", "| VCD |"), ("ph", "| pH |"), ("pco2", "| pCO2 |")):
        k = int(og[og["variable"] == v]["ic_excluye_1"].sum())
        c.append((f"v2: {v} en grupos", "Yes |" if k == 3 else f"In {k} of 3 |"))
    ge = leer("glutamina_evento_auc.csv")
    incluye0 = bool(((ge["dif_ic_bajo"] <= 0) & (ge["dif_ic_alto"] >= 0)).all())
    c.append(("v2: glutamina evento",
              "(differences below 0.005, with CIs that include 0)"
              if incluye0 and ge["dif_vs_M3"].abs().max() < 0.005 else "MISSING: check the glutamine differences"))
    ga = leer("glutamina_agotamiento_vs_shift.csv", index_col=0)
    k = int(((ga["primer_agotamiento"] - ga["dia_shift"]).abs() <= 1).sum())
    c.append(("v2: glutamina coincidencia", f"shift in {k} of {len(ga)} cultures"))
    c.append(("v2: glutamina temprana", f"{int((ga['primer_agotamiento'] <= 2).sum())} of those {len(ga)} cultures reach the low level"))

    # --- day-3 VCD (computed here: the 0.66 applies only to the 34 with a temperature change)
    from _comun import cargar
    raw = cargar("Raw Data")
    v3 = raw[raw["day"] == 3].set_index("cult")["VCD"]
    rec = leer("receta_temperatura.csv", index_col="cult")
    dd = ev.join(v3.rename("v3")).join(rec).dropna(subset=["v3"])
    r2 = lambda g: np.corrcoef(g["v3"], g["dia"])[0, 1] ** 2
    c.append(("v2: R2 VCD d3",
              f"R² {r2(dd):.2f} of the shift day in the {len(dd)} cultures with a shift ({r2(dd[dd['tshift'] == 1]):.2f} in "
              f"the {int((dd['tshift'] == 1).sum())} with a temperature change and {r2(dd[dd['tshift'] == 0]):.2f} in the "
              f"{int((dd['tshift'] == 0).sum())} without it)"))

    # --- temperature (15)
    tc = leer("temperatura_corregida.csv").iloc[0]
    tr = leer("temperatura_regresion.csv", index_col="modelo")
    c += [
        ("v2: temperatura coincidencia",
         f"In the {int(tc['n'])} cultures with a temperature change, the shift falls within ±1 day of the change in "
         f"{tc['observado']:.0%}; by chance, permuting, {tc['azar']:.0%} is expected (p = {tc['p']:.3f})"),
        ("v2: temperatura por grupo", f"chance already gives {tc['azar_dentro_grupo']:.0%} (p = {tc['p_grupo']:.3f})"),
        ("v2: temperatura R2", f"explains R² {tr.loc['vcd_d3', 'r2']:.3f}"),
        ("v2: temperatura R2 tshift", f"alone explains {tr.loc['tshift_day', 'r2']:.3f}"),
        ("v2: temperatura coef",
         f"{tr.loc['vcd_d3 + tshift_day', 'coef_tshift_day']:.3f} (CI {tc['coef_tshift_ajustado_ic_bajo']:.3f} to "
         f"{tc['coef_tshift_ajustado_ic_alto']:.3f})".replace("-", "−")),
    ]

    # --- reversibility (16)
    rv = leer("reversibilidad_shift.csv")
    rp = rv["reproduce_15"].notna()
    c.append(("v2: reversibilidad",
              f"{int(rp.sum())} of {len(rv)} cultures produce lactate again"))
    c.append(("v2: reversibilidad dia", f"The median is day {rv.loc[rp, 'reproduce_15'].median():.0f}"))
    c.append(("v2: reversibilidad regla anterior",
              f"post-shift minimum ({int(rv['reproduce_15_rel_min'].notna().sum())} of 100)"))
    c.append(("v2: reversibilidad sin filtro", f"With no rise filter at all there are {int(rv['reproduce_0'].notna().sum())}"))
    c.append(("v2: reversibilidad rango", f"ranges from {int(rp.sum())} to {int(rv['reproduce_0'].notna().sum())} of 100"))
    c.append(("v2: reversibilidad VCD",
              f"{int((rv['vcd_relativa_al_max'] < 0.95).sum())} of those {int(rp.sum())}"))

    cj = leer("cambios_junto_al_lactato.csv").set_index("variable")["rho_spearman"]
    c.append(("v2: pH y pCO2 con el lactato",
              f"(Spearman {cj['pH']:.2f} for pH and {cj['pCO2']:.2f} for pCO2)".replace("-", "−")))
    # --- models 1 and 2 (17, 18), per-culture alpha
    neg = lambda x: f"{x:.4f}".replace("-", "−")
    neg3 = lambda x: f"{x:.3f}".replace("-", "−")
    pc = lambda x: f"{x * 100:.0f}%"
    ic = lambda f, a, b: f"CI {neg(f[a])} to {neg(f[b])}"
    r = leer("modelo2_resumen.csv", index_col="modelo")
    def fila(nombre, clave, negrita=False):
        f = r.loc[clave]
        b = "**" if negrita else ""
        return (f"v2: tabla {clave}", f"| {b}{nombre}{b} | {b}{f['rmse_perfil']:.4f}{b} | {b}{f['rmse_2dias']:.4f}{b} |")
    c += [fila("Average profile (reference)", "perfil promedio"),
          fila("Model 1, no switch", "M1 sin interruptor (script 17)"),
          fila("Model 2, day-only risk (control)", "M2 control: riesgo solo con el dia"),
          fila("Model 2, two states", "M2 dos estados (F predicho)", True),
          fila("Model 2 with the true shift", "M2 con el shift real")]
    g = r.loc["M2 dos estados (F predicho)"]
    ctl = r.loc["M2 control: riesgo solo con el dia"]
    sp = r.loc["M2 sin pH, pCO2 ni osmolalidad en el riesgo"]
    c += [
        ("v2: M2 vs M1", f"{neg(g['dif_perfil_vs_M1'])} on the profile (95% CI {neg(g['ic_perfil_bajo'])} to "
                         f"{neg(g['ic_perfil_alto'])}) and {neg(g['dif_2dias_vs_M1'])} at 2 days "
                         f"({ic(g, 'ic_bajo', 'ic_alto')})"),
        ("v2: control vs M1", f"{neg(ctl['dif_perfil_vs_M1'])} ({ic(ctl, 'ic_perfil_bajo', 'ic_perfil_alto')})"),
        ("v2: congelado", f"stays at {g['rmse_2dias_congelado']:.4f} and is still better than model 1 "
                          f"({neg(g['dif_congelado_vs_M1'])}, {ic(g, 'ic_congelado_bajo', 'ic_congelado_alto')})"),
        ("v2: sin proxies", f"the profile stays at {sp['rmse_perfil']:.4f}"),
        ("v2: pH", f"{r.loc['M2 con pH solo en el interruptor', 'rmse_2dias']:.4f} and "
                   f"{r.loc['M2 con pH solo en la cinetica', 'rmse_2dias']:.4f} at 2 days"),
    ]
    sc = leer("modelo2_serie_completa.csv", index_col="modelo").loc["M2 dos estados"]
    c.append(("v2: serie completa", f"(model 2 {neg(sc['dif_perfil_vs_promedio'])}, "
                                    f"{ic(sc, 'ic_perfil_bajo', 'ic_perfil_alto')})"))
    c.append(("v2: serie completa 2 dias", f"({neg(sc['dif_2dias_vs_promedio'])}, {ic(sc, 'ic_2dias_bajo', 'ic_2dias_alto')})"))
    pr = leer("modelo2_pronostico_2dias.csv", index_col="metodo")
    c += [("v2: pronostico incremento", f"| Today's lactate + mean training increment | "
                                        f"{pr.loc['incremento medio de entrenamiento', 'rmse_2dias']:.4f} |"),
          ("v2: pronostico M1", f"| Model 1, extrapolated VCD | {pr.loc['M1, VCD extrapolada', 'rmse_2dias']:.4f} |"),
          ("v2: pronostico M2", f"| **Model 2, extrapolated VCD** | "
                                f"**{pr.loc['M2 interruptor congelado, VCD extrapolada', 'rmse_2dias']:.4f}** |")]
    f2 = pr.loc["M2 interruptor congelado, VCD extrapolada"]
    f1 = pr.loc["M1, VCD extrapolada"]
    c.append(("v2: pronostico M2 dif", f"({neg(f2['dif_vs_incremento'])}, {ic(f2, 'ic_bajo', 'ic_alto')})"))
    c.append(("v2: pronostico M1 dif", f"({neg(f1['dif_vs_incremento'])}, {ic(f1, 'ic_bajo', 'ic_alto')})"))
    tt = leer("modelo2_tiempo.csv", index_col="metodo")
    for clave, nombre in (("dia mediano de entrenamiento (constante)", "Always the median training day"),
                          ("M1 sin interruptor", "Model 1, no switch"),
                          ("M2 riesgo solo con el dia (control)", "Model 2, day-only risk (control)"),
                          ("riesgo solo (primer dia con F >= 0.5)", "Daily risk alone (first day with F ≥ 0.5)"),
                          ("M2 dos estados", "Model 2, two states")):
        f = tt.loc[clave]
        c.append((f"v2: tiempo {clave}", f"| {nombre} | {pc(f['exacto'])} | {pc(f['pm1'])} |"))
    por = leer("modelo2_tiempo_por_dia.csv")
    m2d = por[por["metodo"] == "M2 dos estados"].set_index("dia_real")["cultivos"]
    c.append(("v2: shifts dias 5-7", f"{int(m2d.loc[[5, 6, 7]].sum())} of the {int(m2d.sum())} shifts inside the window"))
    c.append(("v2: constante +-1", f"already gets {pc(tt.loc['dia mediano de entrenamiento (constante)', 'pm1'])}"))
    pm = pd.read_csv(TAB / "modelo2_por_cultivo.csv", index_col="cult")
    lab = pm["dia_shift_etiqueta"]
    coincide = (pm["M2_shift_pred"] == pm["M2_dia_riesgo"])[lab.notna()].mean()
    c.append(("v2: coincide con el riesgo", f"coincides with that of the risk in {coincide:.0%} of cultures"))

    # --- script 20: consumption with a floor
    cv = leer("consumo_vs_lactato.csv").set_index("tramo")["median"]
    c.append(("v20: consumo por tramos", f"(median {min(cv['25-50%'], cv['50-75%'], cv['75-100%']):.3f} to "
                                         f"{max(cv['25-50%'], cv['50-75%'], cv['75-100%']):.3f})"))
    c.append(("v20: consumo bajo", f"({neg3(cv['0-25%'])})"))
    fo = leer("modelo2_consumo_formas.csv")
    c.append(("v20: formas", f"It was chosen over first order in the training fit of all {int((~np.isinf(fo['K'])).sum())} folds, with L* between {fo['piso'].min():.2f} "
                             f"and {fo['piso'].max():.2f} and K between {fo['K'].min():.2f} and {fo['K'].max():.2f}"))
    cm = leer("modelo2_consumo_mezcla.csv")
    def f20(comp, met):
        return cm[(cm["comparacion"] == comp) & (cm["metrica"] == met)].iloc[0]
    a0 = f20("A saturable vs lineal (reinicio en el shift real)", "RMSE despues del shift")
    a2 = f20("A saturable vs lineal (F predicho)", "RMSE despues del shift")
    ap = f20("A saturable vs lineal (F predicho)", "RMSE del perfil")
    b1 = f20("B mezcla de trayectorias vs de tasas (saturable)", "RMSE despues del shift")
    cc = f20("control de estructura con consumo saturable (riesgo solo dia vs M2)", "RMSE del perfil")
    c += [("v20: reinicio", f"by {neg(a0['dif'])} (CI {neg(a0['ic_bajo'])} to {neg(a0['ic_alto'])})"),
          ("v20: pred", f"{neg(a2['dif'])} (CI {neg(a2['ic_bajo'])} to {neg(a2['ic_alto'])})"),
          ("v20: perfil", f"drops from {ap['referencia']:.4f} to {ap['modelo']:.4f}"),
          ("v20: control", f"(+{cc['dif']:.4f}, CI {neg(cc['ic_bajo'])} to {neg(cc['ic_alto'])})"),
          ("v20: B", f"(+{b1['dif']:.4f}, CI {neg(b1['ic_bajo'])} to {neg(b1['ic_alto'])})")]

    # --- script 21: Kotidis-type form
    dg = leer("modelo_kotidis_diagnostico.csv").iloc[0]
    rk = leer("modelo_kotidis_resumen.csv").set_index("modelo")
    ck = leer("modelo_kotidis_comparaciones.csv").set_index("comparacion")
    K = rk.loc["tipo Kotidis, sin interruptor (inhibe el lactato)"]
    c += [("v21: c entre", f"c comes out negative ({neg3(dg['c_una_alfa_comun'])})"),
          ("v21: c dentro", f"c = {dg['c_alfa_por_cultivo']:.3f}"),
          ("v21: sin modelo", f"(median Spearman {neg3(dg['rho_mediana_sin_modelo'])[:-1]}, negative in "
                              f"{dg['frac_rho_negativo']:.0%} of {int(dg['cultivos_rho'])} cultures)"),
          ("v21: Kotidis vs M2", f"{K['rmse_perfil']:.4f} versus {rk.loc['M2 interruptor externo (riesgo)', 'rmse_perfil']:.4f} "
                                 f"(difference {neg(ck.loc['Kotidis - M2 (perfil)', 'dif'])}, CI "
                                 f"{neg(ck.loc['Kotidis - M2 (perfil)', 'ic_bajo'])} to {neg(ck.loc['Kotidis - M2 (perfil)', 'ic_alto'])})"),
          ("v21: Kotidis vs M1", f"({neg(ck.loc['Kotidis - M1 (perfil)', 'dif'])}, CI "
                                 f"{neg(ck.loc['Kotidis - M1 (perfil)', 'ic_bajo'])} to {neg(ck.loc['Kotidis - M1 (perfil)', 'ic_alto'])})"),
          ("v21: Kotidis tiempo", f"({pc(K['exacto'])} exact, {pc(K['pm1'])} within ±1 day)"),
          ("v21: controles", f"stays at {rk.loc['control: inhibe el dia del cultivo', 'rmse_perfil']:.4f} and "
                             f"{rk.loc['control: inhibe la IVCD acumulada', 'rmse_perfil']:.4f}"),
          ("v21: M2 + inhibicion", f"reaches {rk.loc['M2 + inhibicion por lactato (exploratorio)', 'rmse_perfil']:.4f} "
                                   f"({neg(ck.loc['M2 + inhibicion - M2 (perfil)', 'dif'])} against model 2, CI "
                                   f"{neg(ck.loc['M2 + inhibicion - M2 (perfil)', 'ic_bajo'])} to "
                                   f"{neg(ck.loc['M2 + inhibicion - M2 (perfil)', 'ic_alto'])})")]
    return c


def main() -> int:
    # for Windows consoles that lack some characters
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    # the figures of version 1 of the case study live in docs/caso_estudio_v1.md
    readme = "\n".join((RAIZ / f).read_text(encoding="utf-8")
                        for f in ("README.md", "docs/caso_estudio_v1.md"))
    fallos = 0
    lista = cifras()
    # compare ignoring line breaks and repeated spaces, so that reflowing a
    # paragraph does not break the check
    plano = lambda t: " ".join(t.split())
    readme_plano = plano(readme)
    for desc, texto in lista:
        if texto == "ok" or plano(texto) in readme_plano:
            print(f"  ok     {desc}")
        else:
            fallos += 1
            print(f"  FAIL   {desc}\n         expected in the README:\n         {texto!r}")
    print(f"\n{len(lista) - fallos} of {len(lista)} figures match.")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
