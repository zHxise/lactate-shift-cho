"""Compares the figures of the English manuscript against the tables that produce them.

Usage, from the repository root and with scripts 00-42 already run:

    python docs/verificar_manuscrito.py manuscript.docx [Supplementary_S13.docx ...]

Part of the numerical detail lives in supplement S13, so both are passed: the
sentence may be in either, and if it appears in both, both are checked.

verificar_readme.py checks the README; this one checks the article. Each check is
a sentence of the manuscript with # in place of each number, plus the cells of
outputs/tablas where each # comes from. It passes if the printed number is the
rounding of the cell to the printed decimals. If the sentence changed and is no
longer found, it also counts as a failure: a figure nobody checks must not pass
in silence.

It does not check: the references, what is attributed to other articles, nor the
figures of the external test that have no cell in outputs/tablas (listed at the
end).
"""
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd

T = Path(__file__).resolve().parents[1] / "outputs" / "tablas"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_cache = {}


def tabla(nombre):
    if nombre not in _cache:
        _cache[nombre] = pd.read_csv(T / f"{nombre}.csv")
    return _cache[nombre]


def c(nombre, donde, col):
    """One table cell: donde = {column: value} (text: a matching prefix is enough)."""
    d = tabla(nombre)
    for k, v in donde.items():
        k = d.columns[k] if isinstance(k, int) else k
        d = d[d[k].astype(str).str.startswith(v)] if isinstance(v, str) else d[d[k] == v]
    if len(d) != 1:
        raise LookupError(f"{nombre} {donde}: {len(d)} rows")
    return float(d.iloc[0][col])


def fila(nombre, donde, *cols):
    return [c(nombre, donde, k) for k in cols]


def lee_docx(ruta):
    cuerpo = ET.fromstring(zipfile.ZipFile(ruta).read("word/document.xml")).find(W + "body")
    texto = lambda e: "".join(t.text or "" for t in e.iter(W + "t"))
    parrafos, tablas = [], []
    for e in cuerpo:
        if e.tag == W + "p":
            parrafos.append(texto(e))
        elif e.tag == W + "tbl":
            tablas.append([[texto(x) for x in f.iter(W + "tc")] for f in e.iter(W + "tr")])
    return parrafos, tablas


NUM = r"([+\-]?\d+(?:,\d{3})*(?:\.\d+)?)"
norm = lambda s: s.replace("\u2212", "-").replace("\u2013", "-").replace("\u2019", "'").replace("\u00a0", " ")


def coincide(impreso, valor):
    dec = len(impreso.split(".")[1]) if "." in impreso else 0
    # 5e-6: the cell is rounded to 5 decimals, nothing more. A larger tolerance
    # lets double roundings through (0.416 for 0.41549).
    return abs(float(impreso.replace(",", "")) - valor) <= 0.5 * 10 ** -dec + 5e-6


def comprobaciones():
    P = []
    a = lambda frase, *v: P.append((frase, [x for y in v for x in (y if isinstance(y, list) else [y])]))
    pri = lambda s, *k: fila("41_comparacion_principal", {"comparacion": s}, *k)
    PR = "completo contra dia solo ajustado con todos, dias >= 4"
    FF = "completo contra dia solo, fuera de fold, dias >= 4"
    be = lambda e, k: c("31_benchmark_externos", {"participante": e}, k)
    A4 = "auc_dia4mas"
    fi = lambda e, k: c("33_benchmark_fiel", {"entrada": e}, k)
    pp = lambda e: fila("39_promedio_por_pliegue_todas", {"entrada": e}, "auc_dentro_del_dia_agrupada", "auc_dentro_del_dia_promediada")
    ti = lambda s, d, *k: fila("32_consecuencia_titulo", {"analisis": s, "detalle": d}, *k)
    gr = lambda g, s, *k: fila("32_titulo_por_grupo", {"grupo": g, "analisis": s}, *k)
    ic = ("ic_bajo", "ic_alto")
    dic = ("diferencia", "dif_ic_bajo", "dif_ic_alto")
    ext = be("B9", "auc_dentro_del_dia_todos_los_datos")

    # abstract
    a("reached an AUC of # (CI # to #) from day #, against # for day alone refitted on all cultures (#, CI # to #)",
      pri(PR, "auc_modelo", *ic), 4, pri(PR, "auc_referencia", *dic))
    a("not as their own method (#)", be("B2", A4))
    a("penalised the calendar rival by # in within-day AUC", be("B0", "sesgo_de_exclusion"))
    a("correlated with final titre (rho #), not after adjusting for duration and group (rho #)",
      ti("dia_shift vs titulo_final", "todos", "spearman"), ti("dia_shift vs titulo_final, parcial", "", "spearman"))
    # 2.x
    dl = lambda x, k: c("37_dilucion", {"definicion": "etiqueta", "dilucion_por_dia": x}, k)
    a("With an assumed dilution of #% per day, # of # shift days do not change; with #%, # of 100 keep",
      2, dl(.02, "mismo_dia"), dl(.02, "cultivos_con_dia_en_ambas"), 5, dl(.05, "mismo_dia"))
    g = tabla("qc_gases_ceros").set_index("variable")
    a("(# pCO2 readings in # cultures and # pO2 readings in #)", list(map(float, g.loc["pCO2"].iloc[:2])), list(map(float, g.loc["pO2"].iloc[:2])))
    rf = lambda v, *k: fila("39_receta_futura", {"variante": v}, *k)
    kk = ("dif_vs_completo_dia4mas", *ic)
    kd = ("dif_vs_completo_dentro_del_dia", "ic_dentro_bajo", "ic_dentro_alto")
    a("from day 4 onward by # (CI # to #) and the within-day AUC by # (CI # to #); dropping the temperature recipe altogether changes them by # (CI # to #) and # (CI # to #)",
      rf("sin baja", *kk), rf("sin baja", *kd), rf("sin receta", *kk), rf("sin receta", *kd))
    ec = tabla("receta_temperatura").merge(tabla("etiquetas_evento_tasa"), on="cult")
    ec = ec[~ec["excluir"].astype(bool) & (ec["tshift"] == 1)]
    a("In # of the 104 cultures the temperature", float(len(ec)))
    # 3.1
    u = lambda x, k: c("23_sensibilidad_umbral", {"umbral_caida": x}, k)
    a("the AUC from day 4 ranged from # (10 and 15%) to # (20 to 30%), always above day alone (# at 10 and 15%, # from 20 to 30%)",
      u(.15, "auc_m3"), u(.3, "auc_m3"), u(.15, "auc_solo_dia"), u(.3, "auc_solo_dia"))
    m1 = lambda k: c("39_ajuste_maximo", {"etiqueta": "del manuscrito"}, k)
    m0 = lambda k: c("39_ajuste_maximo", {"etiqueta": "sin el ajuste"}, k)
    a("changes the day in # of the # cultures", m1("cultivos_que_mueven_dia"), m1("cultivos_comparables"))
    a("the full model reached # from day 4 onward instead of #, day alone rose from # to # and the within-day AUC fell from # to #, so the improvement over day alone falls from # to #",
      m0("auc_completo"), m1("auc_completo"), m1("auc_solo_dia"), m0("auc_solo_dia"), m1("auc_dentro_del_dia_completo"),
      m0("auc_dentro_del_dia_completo"), m1("mejora_sobre_dia"), m0("mejora_sobre_dia"))
    a("by about # of AUC from day 4 and # within the day", m1("auc_completo") - m0("auc_completo"),
      m1("auc_dentro_del_dia_completo") - m0("auc_dentro_del_dia_completo"))
    # 3.2
    a("the model reached an AUC of # (95% CI # to #). Day alone, fitted on all cultures, reached #: an improvement of # (CI # to #)",
      pri(PR, "auc_modelo", *ic, "auc_referencia", *dic))
    a("day alone reached # (improvement #, CI # to #)", pri(FF, "auc_referencia", *dic))
    d9 = tabla("41_auc_por_dia_ic")
    # day 11 has a single event and is not in the table: average over 99 events
    a("out-of-fold risk was on average # lower", float((d9.eventos * d9.riesgo_dia_solo_sin_menos_con_evento).sum() / d9.eventos.sum()))
    TD = "completo contra dia solo ajustado con todos, todas"
    TF = "completo contra dia solo, fuera de fold, todas"
    a("improvement over day alone falls from # to # when day alone is fitted on all cultures (CI # to #)", pri(TF, "diferencia"), pri(TD, *dic))
    a("the AUC was # (CI # to #) versus #.", pri(TF, "auc_modelo", *ic, "auc_referencia"))
    a("data up to the previous day it was # (CI # to #) from day 4 onward, # over day alone (CI # to #)",
      pri("completo contra dia solo con datos hasta", "auc_modelo", *ic, *dic))
    r = tabla("41_repeticiones").pivot(index="repeticion", columns="modelo", values=A4)
    rd = tabla("41_repeticiones").pivot(index="repeticion", columns="modelo", values="auc_dentro_del_dia")
    fu, cu, di = r["completo"], r["cuatro variables"], r["dia solo"]
    a("ran from # to # for the full model (SD #) and from # to # for the four-variable model (SD #)",
      fu.min(), fu.max(), fu.std(), cu.min(), cu.max(), cu.std())
    a("a single repetition gives #, the same in all five once the folds are stratified, above the # of the averaged", di.min(), be("B0", A4))
    a("out-of-fold improvement is # to # per repetition rather than #", (fu - di).min(), (fu - di).max(), pri(FF, "diferencia"))
    q = pri(PR, "auc_referencia")[0]
    a("the main comparison, it is # to # (script 41)", fu.min() - q, fu.max() - q)
    me = lambda s: c("25_metricas_evento", {"detalle": s}, "valor")
    a("calibrated overall (slope #, intercept #;", me("pendiente"), me("intercepto"))
    pa = lambda m, k: c("27_parsimonia", {"modelo": m}, k)
    a("the AUC from day 4 ran from # to # for the full model, and the main improvement from # to #", fu.min(), fu.max(), fu.min() - q, fu.max() - q)
    a("The discrete-time C index was #, against", me("indice C en tiempo discreto, M3"))
    al = lambda m, k: c("metricas_corregidas", {"modelo": m}, k)
    a("exact shift day in # of 100 cultures, earlier in # (11 one day earlier) and did not alarm in #",
      al("M3", "exacto"), al("M3", "antes"), al("M3", "sin_alarma_a_tiempo"))
    pw = lambda m, k: c("33_peso_metrica", {"modelo": m}, k)
    a("the full model gives # instead of # and the calendar rival # instead of #, so the stratification bias is # rather than #",
      pw("modelo", "peso_heagerty_zheng"), pw("modelo", "peso_eventos"), pw("solo", "peso_heagerty_zheng"), pw("solo", "peso_eventos"),
      .5 - pw("solo", "peso_heagerty_zheng"), .5 - pw("solo", "peso_eventos"))
    a("discrete-time C index: # for the model", me("indice C en tiempo discreto, M3"))
    a("that rival scores # instead", me("indice C en tiempo discreto, solo"))
    a("the same contrast is # against #, a gap of #", ext, be("B9", "auc_dentro_del_dia_fuera_de_fold"), be("B9", "sesgo_de_exclusion"))
    h = lambda k: me(f"dia {k}, horizonte 2")
    a("the AUC was # on day 3, # on day 4, # on day 5 and # on day 6, and fell to # on day 7 and # on day 8", [h(k) for k in range(3, 9)])
    ob = lambda k, q: c("25_metricas_evento", {"detalle": f"decil {k}"}, q)
    ob = lambda k, q: float(tabla("25_metricas_evento").set_index("detalle").loc[f"decil {k}", q])
    a("(observed frequency #, # and # for mean predicted risk #, # and #)", [ob(k, "observado") for k in (5, 6, 7)], [ob(k, "riesgo_predicho") for k in (5, 6, 7)])
    dc = tabla("34_dias_colapsados").set_index("modelo")
    a("moved the AUC from day 4 onward by # and the within-day AUC by # (script 34)",
      float(dc.loc["M3_completo_dias_colapsados", A4] - dc.loc["M3_completo", A4]),
      float(dc.loc["M3_completo_dias_colapsados", "auc_dentro_del_dia"] - dc.loc["M3_completo", "auc_dentro_del_dia"]))
    S1, S2 = "sin pH, pCO2 ni osmolalidad contra completo", "sin pH, pCO2 ni osmolalidad contra dia solo"
    a("from day 4 onward fell to # (CI # to #), # (CI # to #) versus the full model, but remained above day alone (#, CI # to #)",
      pri(S1, "auc_modelo", *ic, *dic), pri(S2, *dic))
    gg = [pri(f"grupo de volumen {x} fuera", *dic, "cultivos") for x in ("0.00000", "0.00181", "0.00202")]
    a("without that group: # (CI # to #) with # cultures, # (CI # to #) with # and # (CI # to #) with #", *gg)
    # 3.3
    mc = lambda s: fila("27_metrica_comun", {"comparacion": s}, "dif_auc_dia4mas", *ic)
    a("Day and VCD alone reached # from day 4 onward, # above day alone (CI # to #)",
      pa("P1", A4), mc("P1_dia_vcd - R0"))
    a("The daily VCD change added nothing (#, CI # to #). Adding pH added # (CI # to #) and brought the model to #",
      mc("P2_dia_vcd_dvcd - P1"), mc("P3_dia_vcd_dvcd_ph - P2"), pa("P3", A4))
    a("not distinguishable from the full model with 23 (#, CI # to #)", mc("M3_completo - P3"))
    dd = lambda *k: fila("39_dif_dentro_del_dia", {"metrica": "AUC dentro"}, *k)
    a("the full model stands at # and the four-variable model at #; the paired difference is # (CI # to #)",
      dd("completo", "cuatro_variables", "diferencia", *ic))
    an = lambda e, *k: fila("34_anidada", {"escalon": e}, *k)
    a("The nested procedure reached # from day 4 onward and # within the day (CI # to #), against # for the best fixed step",
      an("variable", A4, "auc_dentro_del_dia", *ic), an("P4", A4))
    a("the one that adds pCO2 (Table 3), a difference of #;", an("P4", "optimismo_vs_anidada"))
    oa = lambda *k: fila("41_orden_anidado", {"comparacion": "orden anidado contra cuatro"}, *k)
    a("It reached # from day 4 onward and # within the day, against # and # for the fixed four (difference from day 4 onward #, CI # to #)",
      oa("auc_modelo", "dentro_del_dia_modelo", "auc_referencia", "dentro_del_dia_referencia", *dic))
    oe = tabla("41_orden_elegido")
    n = lambda v: float((oe[["v1", "v2", "v3"]] == v).any(axis=1).sum())
    a("pH was chosen in # of 25 folds and VCD in #, while the third variable changed from fold to fold and the daily VCD change entered in only #",
      n("ph"), n("vcd"), n("dvcd"))
    L = mc("M3_completo - Ref"); Z = mc("M3_mas_lactato")
    a("daily change reached # from day 4 onward", pa("Ref", A4))
    a("# below the full model (CI # to #), and adding lactate to the full model did not improve it (#, CI # to #)", L[0], -L[2], -L[1], Z)
    H = mc("M3_completo - R_pH")
    a("reached #: above day alone (#, CI # to #) and below the full model (#, CI # to #)",
      pa("R_pH", A4), mc("R_pH_solo - R0"), -H[0], -H[2], -H[1])
    # 2.7: the within-day average includes days 9 and 11
    _pd = tabla("41_auc_por_dia_ic")
    _d48 = _pd[_pd["dia"] <= 8]
    a("over days 4 to 8 alone the full model gives # instead of #",
      float((_d48["eventos"] * _d48["auc"]).sum() / _d48["eventos"].sum()),
      be("B9", "auc_dentro_del_dia_fuera_de_fold"))
    a("it includes day 9 with # events and day 11 with #",
      float(_pd[_pd["dia"] == 9]["eventos"].iloc[0]), 1)
    # 3.4
    BY, RP = "B7f", "B2f"
    # The minimum bias among the eleven entries comes from the two benchmark
    # tables, not from the segmented entry: the four-variable model has it lower.
    _be31 = tabla("31_benchmark_externos")
    _be31 = _be31[~_be31["participante"].str.startswith("B7_")]   # not in Table 4
    sesgo_min = min(list(_be31["sesgo_de_exclusion"].dropna())
                    + list(tabla("33_benchmark_fiel")["sesgo_de_estratificacion"].dropna()))
    a("the strongest was the pH of Qin et al. (2026) at #", be("B2", A4))
    a("Okamura et al. (2024a) at #, the temperature recipe of Zalai et al. (2015) at #, the glucose threshold of Sietaram et al. (2025) at #, the lactate brake of Kotidis et al. (2019) at # and glutamine depletion alone at #",
      [be(x, A4) for x in ("B3", "B1", "B5", "B4", "B6")])
    a("Ben Yahia et al. (2017) reached # and the pH rule of Qin et al. (2026) reached #, below chance", fi(BY, A4), fi(RP, A4))
    a("From day 4 the two entries reached # and #, and within the day # and #.", fi(BY, A4), fi(RP, A4), fi(BY, "auc_dentro_del_dia"), fi(RP, "auc_dentro_del_dia"))
    a("Across the eleven entries it ran from # to #, and it scaled", sesgo_min, be("B0", "sesgo_de_exclusion"))
    a("# for the calendar alone, # for the recipe, # for the pH signal, # for the full model and # for the four-variable model", [be(x, "sesgo_de_exclusion") for x in ("B0", "B1", "B2", "B9", "B8")])
    a("give it #: a stratification bias of #", be("B0", "auc_dentro_del_dia_fuera_de_fold"), be("B0", "sesgo_de_exclusion"))
    qb = tabla("33_quiebres_ben_yahia")
    a("selected two breakpoints, the maximum the search allows, in all # training folds", float((qb.n_quiebres == 2).sum()))
    sz = "sesgo_de_exclusion"
    a("the stratification bias ran from # to # in within-day AUC, and it scaled", sesgo_min, be("B0", sz))
    a("# for the calendar alone, # for the recipe, # for the pH signal, # for the full model, # for the pH rule and # for the segmented model, whose six parameters over 557 rows barely overfit, and # for the four-variable model",
      [be(x, sz) for x in ("B0", "B1", "B2", "B9")], fi(RP, "sesgo_de_estratificacion"), fi(BY, "sesgo_de_estratificacion"), be("B8", sz))
    ab = c("35_sesgo_prediccion", {"origen": "Simulacion con evento"}, "auc_intra_dia")
    ab_de = c("35_sesgo_prediccion", {"origen": "Simulacion con evento"}, "de_replicas")
    a("it gives a within-day AUC of # (SD #) against the # observed", ab, ab_de, be("B0", "auc_dentro_del_dia_fuera_de_fold"))
    sa = lambda p, v, x, k="sesgo_simulado": c("39_sesgo_absorbente", {"particiones": p, "variante": v, "valor": x}, k)
    a("(# with 2 folds, # with 5, # with 10 and # with 20) and falls as events per day rise (# at a tenth of the events, # at all of them)",
      [sa(5, "pliegues", x) for x in (2, 5, 10, 20)], sa(5, "fraccion", .1), sa(5, "fraccion", 1))
    a("(#, # and # with 2, 5 and 20 folds)", [c("35_sesgo_simulado", {"variante": "pliegues", "valor": x}, "sesgo_simulado") for x in (2, 5, 20)])
    a("the calendar scores # within the day (the same in all five, script 41), close to the # that", rd["dia solo"].mean(),
      sa(1, "pliegues", 5, "auc_intra_dia_simulada"))
    a("applied to a daily pH difference reaches #; their signal inside a risk regression reaches #", fi(RP, A4), be("B2", A4))
    # 3.5 and 3.6
    tc = tabla("temperatura_corregida").iloc[0]
    a("(p = #; p = # within volume groups)", float(tc.p), float(tc.p_grupo))
    a("Within each volume group chance gives #% and the coincidence remains above it (p = #)", 100 * float(tc.azar_dentro_grupo), float(tc.p_grupo))
    a("that reference reached # from day 4 onward versus # for day alone (#, CI # to #)", c("26_rival_receta", {"comparacion": "R1_receta - R0"}, A4), be("B0", A4), fila("26_rival_receta", {"comparacion": "R1_receta - R0"}, "dif_auc_dia4mas", *ic))
    a("The full model still exceeded it by # (CI # to #). With about", fila("26_rival_receta", {"comparacion": "M3_completo - R1"}, "dif_auc_dia4mas", *ic))
    rr = lambda s, *k: fila("26_rival_receta", {"comparacion": s}, *k)
    rk = ("dif_auc_dia4mas", *ic)
    a("it reached an AUC of # versus # for day alone (#, CI # to #)", rr("R1_receta - R0", A4), be("B0", A4), rr("R1_receta - R0", *rk))
    a("The full model still exceeded it by # (CI # to #), and adding the recipe distance to the full model did not improve it (# versus #)",
      rr("M3_completo - R1", *rk), c("26_rival_receta", {"modelo": "M3_mas"}, A4), be("B9", A4))
    rv = tabla("41_reversibilidad_en_ventana").set_index("criterio")
    a("Between # and # of the 100 cultures resumed", float(rv.loc["reproduce_15", "cultivos"]), float(rv.loc["reproduce_0", "cultivos"]))
    a("In # of the # it begins before the kinetic window", float(rv.loc["reproduce_15", "dentro_de_la_ventana"]), float(rv.loc["reproduce_15", "cultivos"]))
    # 3.8
    rp = lambda m, *k: fila("24_referencias_pronostico", {"metodo": m}, *k)
    dk = ("dif_vs_mejor_referencia", *ic)
    a("had an RMSE of # versus # for the simple reference (#, CI # to #) and lost almost nothing by not knowing the future VCD (# with",
      rp("M2 dos", "rmse_2dias"), rp("lactato de hoy", "rmse_2dias"), rp("M2 dos", *dk), rp("M2 con VCD", "rmse_2dias"))
    a("Model 1 did not beat the reference (#, CI # to #)", rp("M1", *dk))
    a("model 2 erred # more (CI # to #)", rp("M2 con riesgo", "dif_vs_M2", "ic_M2_bajo", "ic_M2_alto"))
    v = tabla("23_sensibilidad_ventana").set_index("ventana")
    cs = list(v.columns); i2 = cs.index("dif_pron2_M2_vs_incremento")
    v75, v85, vc = (v.loc[k] for k in v.index)
    a("Cut at 75% of maximum VCD it held (#, CI # to #), but over the whole culture it vanished (#, CI # to #)",
      list(map(float, v75.iloc[i2:i2 + 3])), list(map(float, vc.iloc[i2:i2 + 3])))
    a("model 2 over model 1 (#, # and #; all CIs exclude 0)", [float(x.iloc[i2 + 3]) for x in (v75, v85, vc)])
    ol = lambda m, k, *z: fila("40_origenes_en_linea", {"origenes_evaluados": "ventana abierta", "metodo": m, "contra": k}, *z)
    M2o = tabla("40_origenes_en_linea")
    M2o = M2o[M2o.origenes_evaluados.str.startswith("ventana") & (M2o.metodo == "M2") & (M2o.contra == "incremento medio")].iloc[0]
    a("model 2 # against # for the simple reference (#, CI # to #), model 1 still not better than the reference (#, CI # to #), and the day-only risk # worse than the full one (CI # to #)",
      float(M2o.rmse), ol("incremento medio", "incremento", "rmse"), [float(M2o[k]) for k in ("dif", *ic)], ol("M1", "incremento", "dif", *ic), ol("M2_solo_dia", "M2", "dif", *ic))
    mr = lambda m, *k: fila("modelo2_resumen", {"modelo": m}, *k)
    pk = ("dif_perfil_vs_M1", "ic_perfil_bajo", "ic_perfil_alto")
    a("the switch improved on model 1 by # (CI # to #)", mr("M2 dos", *pk))
    a("the improvement was not conclusive (#, CI # to #)", mr("M2 control", *pk))
    vs = lambda m, *k: fila("modelo2_serie_completa", {"modelo": m}, *k)
    a("model 2 still improved on model 1 (#, CI # to #), but there model 1 is worse than simply using the mean profile (# versus #) and model 2 barely beats it (#, CI # to #)",
      [float(vc[k]) for k in ("dif_perfil_M2_vs_M1", "dif_perfil_ic_bajo", "dif_perfil_ic_alto")], vs("M1", "rmse_perfil"), vs("perfil", "rmse_perfil"),
      vs("M2", "dif_perfil_vs_promedio", "ic_perfil_bajo", "ic_perfil_alto"))
    a("gives an equal or better profile (#)", mr("M2 sin pH", "rmse_perfil"))
    ko = lambda m, k: c("modelo_kotidis_resumen", {"modelo": m}, k)
    a("was not distinguishable from model 2 (#; Section 4.5)", ko("tipo Kotidis", "rmse_perfil"))
    mt = lambda m, k: c("modelo2_tiempo", {"metodo": m}, k)
    a("hit the exact day in #% of cultures, the same as model 2, versus #% for always predicting the median day. With ±1 day the constant already hits #%",
      100 * mt("riesgo solo", "exacto"), 100 * mt("dia mediano", "exacto"), 100 * mt("dia mediano", "pm1"))
    ci = lambda p: fila("29_parametros_cineticos", {"parametro": p}, "valor", *ic)
    a("α = # (CI # to #), k = # (# to #), ap = # (# to #) and ac = # (# to #)", ci("alfa (prod"), ci("k "), ci("ap "), ci("ac "))
    li = lambda j, p, *k: fila("42_signos_ajuste_comun", {"ajuste": j, "parametro": p}, *k)
    idv = lambda s: c("29_identificabilidad", {0: s}, "vif")
    a("stayed there in #% of the 300 bootstrap replicates (script 29)", 100 * idv("fraccion_boot"))
    a("β came out negative in #% of them (script 42)", 100 * li("beta sin", "beta", "replicas_negativas")[0])
    a("Releasing β alone gives # (CI # to #); releasing α as well gives β = # (CI # to #) while α falls to # and is zero or negative in # of 104",
      li("beta sin", "beta", "valor", *ic), li("alfa y beta", "beta", "valor", *ic), li("alfa y beta", "alfa", "valor", "alfas_en_cero_o_menos"))
    lt = lambda j, t, *k: fila("42_limite_en_tablas_6_y_7", {"ajuste": j, "tabla": t}, *k)
    a("is # (CI # to #) with β released and # (CI # to #) with both released, although in the second case the profile error rises from # to #",
      lt("beta sin", "Tabla 6, contra", "dif", *ic), lt("alfa y beta", "Tabla 6, contra", "dif", *ic), lt("alfa y beta", "Tabla 7", "rmse_publicado", "rmse"))
    a("had a median of # (interquartile range # to #)", ci("alfa propia"))
    a("the matrix itself, is #, and the largest variance inflation factor is #,", float(tabla("29_identificabilidad").set_index("Unnamed: 0").loc["numero_de_condicion", "vif"]), idv("alfa"))
    a("the eigenvalue ratio is #;", idv("numero_de_condicion_corr"))
    # 3.9
    ro = lambda m, *k: fila("30_rivales_operativos", {"puntaje": m}, *k)
    rj = ("dif_vs_modelo", "dif_ic_bajo", "dif_ic_alto")
    a("The AUC was # (95% CI # to # with the 300 resamples of script 30, which also gives the paired comparisons below; # to # with",
      ro("modelo", "auc", "auc_ic_bajo", "auc_ic_alto"), fila("28_pregunta_operativa", {"detalle": "AUC, decision"}, *ic))
    a("in the wrong direction (AUC #)", ro("R1", "auc"))
    a("Its daily slope reached # and a logistic model", ro("R2", "auc"))
    a("reached #, all three far below the risk model (difference #, CI # to #, against", ro("R3", "auc", *rj))
    a("Day-4 VCD alone, however, reached #, and the risk model was not clearly better than it (#, CI # to #); adding day-4 lactate to VCD gave #",
      ro("R4", "auc", *rj), ro("R5", "auc"))
    po = lambda *k: fila("30_puntos_de_operacion", {"fraccion_marcada": .3}, *k)
    a("caught # of the 37 (sensitivity #, specificity #) with a positive predictive value of # (95% Wilson CI # to #; one-sided Fisher exact test on flagged against unflagged batches, p = #; the prevalence is #). That is # batches",
      po("vp", "sensibilidad", "especificidad", "vpp", "vpp_ic_bajo", "vpp_ic_alto", "p_fisher_vpp_vs_azar", "vpp_al_azar", "lotes_ganados_vs_azar"))
    a("not calibrated (slope #, intercept #)", c("28_pregunta_operativa", {"detalle": "pendiente"}, "valor"), c("28_pregunta_operativa", {"detalle": "intercepto"}, "valor"))
    pu = tabla("38_puntuacion_operativa").iloc[0]
    a("the median of the quantity is # while # of the cultures were still producing, a factor of #, and its middle half spans only # to #",
      [float(pu[k]) for k in ("mediana_de_la_puntuacion", "frecuencia_observada", "factor_mediana_sobre_observada", "cuartil_inferior", "cuartil_superior")])
    # 3.11
    sic = ("spearman", *ic)
    a("(Spearman #, 95% CI # to #; Table 8)", ti("dia_shift vs titulo_final", "todos", *sic))
    a("the sign reverses: # (CI # to #) in one, # (CI # to #) in the second and # (CI # to #) in the third",
      *[gr(x, "dia_shift", *sic) for x in (0.0, .00181, .00202)])
    a("correlates with titre at # (CI # to #)", ti("dias_cultivo", "", *sic))
    a("the association is # (CI # to #)", ti("dia_shift vs titulo_final, parcial", "", *sic))
    a("the day-4 score of still producing on day 7: # (CI # to #) raw, # (CI # to #) after the same adjustment, with the raw sign again reversing between groups, # in one and # in another",
      ti("puntaje_dia4 vs titulo_final", "89", *sic), ti("puntaje_dia4 vs titulo_final, parcial", "", *sic), gr(.00181, "puntaje", "spearman"), gr(.00202, "puntaje", "spearman"))
    # 4.x
    a("goes from # to #, glutamine depletion from # to #, the glucose threshold from # to #, the pH signal from # to # and the four-variable model from # to #",
      *[pp(x) for x in ("B1", "B6", "B5", "B2_", "B8")])
    a("which was not penalised, moves from # to #", pp("B7f"))
    a("averaging it puts the calendar rival at #, its value by construction, and the full model at # rather than #", pp("B0")[1], pp("B9")[1], pp("B9")[0])
    a("between # and # over the range of partitions examined here with five repetitions averaged, and between # and # with a single one",
      sa(5, "pliegues", 2), sa(5, "pliegues", 20), sa(1, "pliegues", 2), sa(1, "pliegues", 20))
    a("The two versions of Qin et al. (2026) land # apart", be("B2", A4) - fi(RP, A4))
    a("(profile # versus #)", c("modelo2_consumo_mezcla", {"comparacion": "A saturable vs lineal (F", "metrica": "RMSE del perfil"}, "modelo"), mr("M2 dos", "rmse_perfil"))
    a("reached # in the profile (# versus model 2, CI # to #)", ko("M2 + inhib", "rmse_perfil"), fila("modelo_kotidis_comparaciones", {"comparacion": "M2 + inhib"}, "dif", *ic))
    a("no longer clearly worse than model 2 (#, CI # to #)", fila("modelo2_consumo_mezcla", {"comparacion": "control de estructura"}, "dif", *ic))
    dA = lambda f, x, *k: fila("38_dilucion_acoplada", {"forma": f, "dilucion": x}, *k)
    MP = ("mismo_dia", "cultivos_pareados")
    a("the day holds in # of # cultures at 2%, # of # at 5%, # of # at 7%, # of # at 10% and # of # at 15%", *[dA("uniforme", x, *MP) for x in (.02, .05, .07, .1, .15)])
    a("(# of # against # of # at a 10% peak)", dA("acoplada", .1, *MP), dA("uniforme", .1, *MP))
    fg = lambda x, k: c("36_fuga_preprocesamiento", {"paso": "Escalado", "version": x}, k)
    a("changes the AUC from day 4 onward by # and the within-day AUC by #.", fg("transd", A4) - fg("dentro", A4), fg("transd", "auc_dentro_del_dia") - fg("dentro", "auc_dentro_del_dia"))
    fv = tabla("40_fin_de_ventana"); df = (fv.fin_maximo_de_la_serie - fv.fin_publicada); df = df[df != 0]
    a("would close later in # of the 104 cultures, by # to # days", float(len(df)), float(df.min()), float(df.max()))
    a("a stratification bias that ran from # to # in within-day AUC across the entries", sesgo_min, be("B0", sz))
    a("not as their own method, at # against #", be("B2", A4), be("B9", A4))
    # shortened sentences of the body whose full detail is in S13
    a("changes the AUC from day 4 by # (CI # to #), and without the whole temperature recipe by # (CI # to #)", rf("sin baja", *kk), rf("sin receta", *kk))
    a("gave # from day 4 onward, against # for the best fixed step (#;", an("variable", A4), an("P4", A4), an("P4", "optimismo_vs_anidada"))
    a("gave # against # for the fixed four (#, CI # to #)", oa("auc_modelo", "auc_referencia", *dic))
    a("chose pH in # of 25 folds and VCD in #, while the daily VCD change entered in only #", n("ph"), n("vcd"), n("dvcd"))
    a("gives the calendar a within-day AUC of # (SD #), against the # observed", ab, ab_de, be("B0", "auc_dentro_del_dia_fuera_de_fold"))
    a("(# with 2 folds, # with 5, # with 10 and # with 20) and falls as events per day rise. Averaging", [sa(5, "pliegues", x) for x in (2, 5, 10, 20)])
    a("in a single repetition the calendar scores # in every one of the five, so", rd["dia solo"].min())
    a("Over the whole culture it vanished (#, CI # to #)", list(map(float, vc.iloc[i2:i2 + 3])))
    a("kept the comparisons (#, CI # to #, for model 2", [float(M2o[k]) for k in ("dif", *ic)])
    a("barely beats a constant mean profile (#, CI # to #)", vs("M2", "dif_perfil_vs_promedio", "ic_perfil_bajo", "ic_perfil_alto"))
    a("Releasing β alone gives # (CI # to #); releasing α as well gives β = # (CI # to #). The", li("beta sin", "beta", "valor", *ic), li("alfa y beta", "beta", "valor", *ic))
    a("Its AUC was # (95% CI # to #)", ro("modelo", "auc", "auc_ic_bajo", "auc_ic_alto"))
    a("trajectory up to day 4 reached #, far below the risk model (difference #, CI # to #)", ro("R3", "auc", *rj))
    a("reached #, and the risk model was not clearly better than it (#, CI # to #). The operational", ro("R4", "auc", *rj))
    a("caught # of the 37 (sensitivity #, specificity #) with a positive predictive value of # (95% Wilson CI # to #) against a prevalence of #, that is # batches",
      po("vp", "sensibilidad", "especificidad", "vpp", "vpp_ic_bajo", "vpp_ic_alto", "vpp_al_azar", "lotes_ganados_vs_azar"))
    a("its median is # while # of the cultures", float(pu["mediana_de_la_puntuacion"]), float(pu["frecuencia_observada"]))
    a("from 0.5 to # in within-day AUC, so any", be("B0", "auc_dentro_del_dia_fuera_de_fold"))
    a("lowered the profile error to # (# versus model 2, CI # to #)", ko("M2 + inhib", "rmse_perfil"), fila("modelo_kotidis_comparaciones", {"comparacion": "M2 + inhib"}, "dif", *ic))
    a("at 10% the day holds in # of # cultures and at 15% in # of #", dA("uniforme", .1, *MP), dA("uniforme", .15, *MP))
    return P


def tablas_esperadas():
    """{title of the first cell of the row: values of its numbers, in order}, per table."""
    E = []
    d = tabla("41_auc_por_dia_ic").set_index("dia")
    E.append(("Table 2", "At risk", {str(k): [k, *map(float, d.loc[k, ["eventos", "en_riesgo", "auc", "ic_bajo", "ic_alto"]])] for k in range(4, 9)}))
    p = tabla("27_parsimonia").set_index("modelo"); e = tabla("39_escalones_tabla3").set_index("modelo")
    k3 = ["n_parametros", "eventos_por_parametro", "auc_todas", "auc_dia4mas", "auc_dentro_del_dia"]
    nom = {"Day only": "R0_dia", "Day + lactate": "Ref_dia_lactato", "Day + pH": "R_pH_solo", "Day + VCD": "P1_dia_vcd", "Day + VCD + ΔVCD": "P2_dia_vcd_dvcd",
           "Day + VCD + ΔVCD + pH": "P3_dia_vcd_dvcd_ph", "Full model (23": "M3_completo", "Full model + lactate": "M3_mas_lactato"}
    t3 = {k: list(map(float, p.loc[v, k3])) for k, v in nom.items()}
    t3["Day only"][-1] = .5
    t3["Day + VCD + ΔVCD + pH + pCO2"] = list(map(float, e.loc["P4_mas_pco2", k3]))
    t3["Day + VCD + ΔVCD + pH + pCO2 + osmolality"] = list(map(float, e.loc["P5_mas_osmolalidad", k3]))
    E.append(("Table 3", "Events per parameter", t3))
    b = tabla("31_benchmark_externos").set_index("participante"); f = tabla("33_benchmark_fiel").set_index("entrada")
    kb = ["n_parametros", "auc_dia4mas", "auc_dentro_del_dia_fuera_de_fold", "ic_bajo", "ic_alto", "auc_dentro_del_dia_todos_los_datos", "sesgo_de_exclusion"]
    kf = ["auc_dia4mas", "auc_dentro_del_dia", "ic_bajo_x", "ic_alto_x", "auc_dentro_del_dia_todos_los_datos", "sesgo_de_estratificacion"]
    g = lambda pre: list(map(float, b[b.index.str.startswith(pre)].iloc[0][kb]))
    h = lambda pre, n: [n, *map(float, f[f.index.str.startswith(pre)].iloc[0][kf])]
    E.append(("Table 4", "How it was implemented", {
        "Calendar only": g("B0"), "Ben Yahia": h("B7f", 6), "Qin et al. (2026), pH derivative": h("B2f", 1), "Qin et al. (2026), pH signal": g("B2"),
        "Okamura": g("B3"), "Zalai": g("B1"), "Sietaram": g("B5"), "Kotidis": g("B4"), "Torres": g("B6"), "This work, four": g("B8"), "This work, full": g("B9")}))
    o = tabla("25_coeficientes_modelo").set_index("variable")
    n5 = {"VCD": "vcd", "pH": "ph", "pCO2": "pco2", "Glutamine": "glutamina", "Ammonium": "amonio", "Temperature": "temperatura", "VCD change": "dvcd",
          "Glutamate": "glutamato", "Osmolality": "osmolalidad", "Glucose": "glucosa", "pO2": "po2"}
    E.append(("Table 5", "Groups", {k: list(map(float, o.loc[v, ["or_por_iqr", "ic_bajo", "ic_alto"]])) for k, v in n5.items()}))
    r = tabla("24_referencias_pronostico").set_index("metodo")
    q = lambda pre, *k: list(map(float, r[r.index.str.startswith(pre)].iloc[0][["rmse_2dias", "dif_vs_mejor_referencia", "ic_bajo", "ic_alto"]]))
    E.append(("Table 6", "Method", {"Pure persistence": q("persistencia"), "Local slope": q("pendiente"), "Today's lactate": q("lactato")[:1], "Model 1": q("M1"),
                                    "Model 2, frozen": q("M2 dos"), "Model 2 with day-only": q("M2 con riesgo"), "Model 2 with observed": q("M2 con VCD")}))
    m = tabla("modelo2_resumen").set_index("modelo").rmse_perfil
    z = lambda pre: [float(m[m.index.str.startswith(pre)].iloc[0])]
    E.append(("Table 7", ("Model", "RMSE"), {"Mean profile": z("perfil"), "Model 1": z("M1"), "Model 2, day-only": z("M2 control"), "Model 2, two": z("M2 dos"), "Model 2 with the": z("M2 con el")}))
    t = tabla("32_consecuencia_titulo"); w = tabla("32_titulo_por_grupo"); ks = ["n", "spearman", "ic_bajo", "ic_alto"]
    s = lambda a_, d_: list(map(float, t[(t.analisis == a_) & t.detalle.str.startswith(d_)].iloc[0][ks]))
    y = lambda x: list(map(float, w[(w.grupo == x) & w.analisis.str.startswith("dia_shift")].iloc[0][ks]))
    A, B = "Shift day vs final titre, ", "Day-4 score of still producing vs final titre, "
    E.append(("Table 8", "Spearman's rho", {
        A + "all": s("dia_shift vs titulo_final", "todos"), A + "volume group A": y(0.0), A + "volume group B": y(.00181), A + "volume group C": y(.00202),
        A + "duration": s("dia_shift vs titulo_final, parcial", ""), B + "eligible": s("puntaje_dia4 vs titulo_final", "89"), B + "duration": s("puntaje_dia4 vs titulo_final, parcial", ""),
        "Maximum lactate": s("lactato_max vs titulo_final", ""), "Culture duration": s("dias_cultivo vs titulo_final", "")}))
    return E


def main(rutas):
    parrafos, tablas = [], []
    for ruta in rutas:
        p, t = lee_docx(ruta)
        parrafos += p; tablas += t
    texto = norm("\n".join(parrafos))
    bien = mal = 0
    for frase, valores in comprobaciones():
        patron = NUM.join(re.escape(x) for x in norm(frase).split("#"))
        halladas = list(re.finditer(patron, texto))
        if not halladas:
            mal += len(valores); print("SENTENCE NOT FOUND:", frase[:110]); continue
        for hay in halladas:
            if len(hay.groups()) != len(valores):
                raise SystemExit(f"badly written check: {frase[:80]} ({len(hay.groups())} against {len(valores)})")
            for x, v in zip(hay.groups(), valores):
                if coincide(x, float(v)): bien += 1
                else: mal += 1; print(f"MISMATCH: text says {x}, the cell gives {v:.5f} | {frase[:90]}")
    for nombre, clave, filas in tablas_esperadas():
        claves = clave if isinstance(clave, tuple) else (clave,)
        # a table is recognized by its header: with a single column there are
        # ties (RMSE is in Table 6 and in 7), so the whole set of columns is
        # required and, if needed, their exact number.
        cand = [t for t in tablas
                if all(any(k == norm(x) for x in t[0]) for k in claves)
                and (not isinstance(clave, tuple) or len(t[0]) == len(claves))]
        if len(cand) != 1: raise SystemExit(f"{nombre}: {len(cand)} tables with {clave}")
        t = cand[0][1:]
        usadas = set()
        for k, valores in filas.items():
            # the exact label wins; otherwise the first one starting like that
            idx = [i for i, f in enumerate(t) if norm(f[0]) == norm(k)] or [i for i, f in enumerate(t) if norm(f[0]).startswith(norm(k)) and i not in usadas]
            if not idx: mal += 1; print(nombre, "row missing", k); continue
            usadas.add(idx[0])
            celdas = t[idx[0]] if nombre == "Table 2" else t[idx[0]][1:]
            nums = re.findall(NUM, " ".join(norm(x) for x in celdas if not x.startswith(("signal", "risk reg", "their", "rule", "day cat"))))
            if len(nums) != len(valores): mal += 1; print(nombre, k, "numbers", nums, "expected", valores); continue
            for x, v in zip(nums, valores):
                if coincide(x, v): bien += 1
                else: mal += 1; print(f"MISMATCH {nombre}, {k}: text says {x}, the cell gives {v:.5f}")
        if len(t) != len(filas): mal += 1; print(f"{nombre}: {len(t)} rows in the manuscript, {len(filas)} checked")
    print(f"\n{bien} of {bien + mal} manuscript figures match their cell.")
    print("No cell in outputs/tablas, check by hand: section 3.10 (validacion_externa/RESULTADO_externa_v2.md),")
    print("R2 of section 3.5 and the glutamine and peak-refinement counts (section 4.6).")
    return 1 if mal else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1:]))
