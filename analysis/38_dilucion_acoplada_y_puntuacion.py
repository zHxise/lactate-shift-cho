"""38 - Two pending items: realistic dilution and the fact that the score of the
     operational question is not a probability.

WHY THIS SCRIPT

A. DILUTION WAS ONLY TESTED UNIFORM AND UP TO 5%.

   The specific rate q = (dL + D*L)/IVCD ignores feed dilution, because the
   feeding regime is not in the dataset. The published sensitivity assumes it
   CONSTANT and goes up to 5% per day. Two objections, both fair:

   1. In an industrial fed-batch daily dilution can exceed 5%.
   2. And it is not constant: feeding is coupled to cell demand, so it grows with
      VCD and is almost nil in the first days. A uniform dilution spreads the
      effect where there is none and removes it from where there is.

   Here both are tested: uniform up to 15% per day, and coupled to VCD with
   D(t) = D_peak * X(t)/max(X), which is the simplest form that respects "one
   feeds when there are cells to feed". In the coupled one D_peak is the dilution
   of the day of maximum VCD, so its average over the culture is considerably
   smaller: it is the honest comparison against a uniform one of the same peak,
   not of the same average, and that is why the average is also reported.

   The day is recomputed with the SAME definition of the manuscript, including
   the adjustment to the raw maximum, and compared against D = 0, which is the
   label.

B. THE SCORE OF SECTION 3.9 IS NOT A PROBABILITY.

   The product of the daily probabilities of not shifting, with the day-4
   measurements frozen, is presented as "the probability that the culture still
   produces lactate on day 7". The manuscript already declares that it is not
   calibrated (slope 0.84, intercept -2.92) and that the thresholds from 5% to
   30% fit between 0.9964 and 0.9815. That is not a minor caveat: the median
   predicted and the observed frequency differ by a large factor, so the quantity
   serves to RANK and not to decide with a nominal threshold. Here that factor is
   measured so it can be written with a number instead of an adjective.

OUTPUT
   outputs/tablas/38_dilucion_acoplada.csv
   outputs/tablas/38_puntuacion_operativa.csv

NOTE. The figures quoted in this header are those that motivated the script,
computed with scikit-learn 1.7.2. The current ones (1.9.1) are in the output
tables and in the README.

Run:  python analysis/38_dilucion_acoplada_y_puntuacion.py

Developed by Arturo Rodriguez.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lactateshift import regularize, smooth  # noqa: E402
from _comun import TABLAS, cargar  # noqa: E402

warnings.filterwarnings("ignore")
tasa = import_module("lactateshift.tasa") if False else None
s11 = import_module("11_definicion_final")

N_CONSEC = 2
CAIDA_MIN = 0.15


def _tasa_mod():
    """The rate module used by script 11, whatever its path."""
    return sys.modules[s11.__module__].tasa if hasattr(s11, "tasa") else s11.tasa


def tasas_D_variable(dias, lac, vcd, D):
    """Same as tasa.tasas, but D can be a vector per interval.

    It is reimplemented here instead of touching the library, because the library is
    covered by the 63 tests and the published label comes from it. A scalar D
    reproduces exactly the library version; it is checked below.
    """
    t = s11.tasa
    d, L = regularize(dias, lac)
    _, X = regularize(dias, vcd)
    L = smooth(L, t.SUAVIZADO)
    dL = np.diff(L)
    L_medio = (L[:-1] + L[1:]) / 2
    ivcd = (X[:-1] + X[1:]) / 2
    Dv = np.full(len(dL), float(D)) if np.isscalar(D) else np.asarray(D, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (dL + Dv * L_medio) / ivcd
    q[~np.isfinite(q) | (ivcd <= 0)] = np.nan
    return d[:-1], q


def dia_shift(dias, lac, vcd, D):
    """The shift day with the manuscript definition, with scalar or vector D."""
    d_ini, q = tasas_D_variable(dias, lac, vcd, D)
    _, L_crudo = regularize(dias, lac)
    L_suave = smooth(L_crudo, s11.tasa.SUAVIZADO)
    for i in range(len(q) - N_CONSEC + 1):
        if not np.any(q[:i] > 0):
            continue
        if np.all(q[i:i + N_CONSEC] < 0):
            pico = bajo = L_suave[i]
            for k in range(i + 1, len(L_suave)):
                if L_suave[k] > pico:
                    break
                bajo = min(bajo, L_suave[k])
            if pico <= 0 or (pico - bajo) / pico < CAIDA_MIN:
                continue
            lo, hi = max(0, i - 1), min(len(L_crudo), i + 2)
            return float(d_ini[0] + lo + int(np.nanargmax(L_crudo[lo:hi])))
    return np.nan


def perfil_acoplado(dias, vcd, d_pico):
    """D(t) per interval, proportional to the interval VCD, with peak d_pico."""
    _, X = regularize(dias, vcd)
    xm = (X[:-1] + X[1:]) / 2
    mx = np.nanmax(xm)
    if not np.isfinite(mx) or mx <= 0:
        return np.zeros(len(xm))
    return d_pico * xm / mx


def parte_a():
    print("=== A. Uniform dilution up to 15% and coupled to VCD ===")
    raw = cargar("Raw Data")
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    validos = et.index[~et["excluir"]]

    series = {}
    for cult, g in raw.sort_values("day").groupby("cult"):
        g = g.dropna(subset=["[Lactate]", "VCD"])
        if len(g) >= 4:
            series[cult] = (g["day"].to_numpy(), g["[Lactate]"].to_numpy(), g["VCD"].to_numpy())

    # Check: with scalar D this must give the published label.
    iguales = sum(
        1 for c in validos if c in series
        and (np.isnan(dia_shift(*series[c], 0.0)) and np.isnan(et.loc[c, "dia_D0.00"])
             or dia_shift(*series[c], 0.0) == et.loc[c, "dia_D0.00"]))
    print(f"  Control: the reimplementation with D = 0 reproduces the published label "
          f"in {iguales} of {len(validos)} cultures.")

    filas = []
    escenarios = [("uniforme", d) for d in (0.02, 0.05, 0.07, 0.10, 0.15)]
    escenarios += [("acoplada_al_vcd", d) for d in (0.05, 0.10, 0.15, 0.20)]
    for forma, d_val in escenarios:
        mismo = dentro = pareados = 0
        difs, promedios = [], []
        for c in validos:
            if c not in series:
                continue
            dias, lac, vcd = series[c]
            if forma == "uniforme":
                D = d_val
            else:
                D = perfil_acoplado(dias, vcd, d_val)
                promedios.append(float(np.nanmean(D)))
            a, b = et.loc[c, "dia_D0.00"], dia_shift(dias, lac, vcd, D)
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            pareados += 1
            difs.append(b - a)
            mismo += int(a == b)
            dentro += int(abs(a - b) <= 1)
        filas.append({
            "forma": forma,
            "dilucion": d_val,
            "dilucion_promedio": round(float(np.mean(promedios)), 4) if promedios else d_val,
            "cultivos_pareados": pareados,
            "mismo_dia": mismo,
            "dentro_de_un_dia": dentro,
            "dif_mediana": float(np.median(difs)),
            "dif_maxima": float(np.max(np.abs(difs))),
        })
        f = filas[-1]
        extra = (f" (promedio {f['dilucion_promedio']:.1%})"
                 if forma == "acoplada_al_vcd" else "")
        print(f"  {forma:16s} peak {d_val:.0%}{extra}: same day {mismo} of {pareados}, "
              f"within one day {dentro} of {pareados}, maximum {f['dif_maxima']:.0f} days")

    out = pd.DataFrame(filas)
    out.to_csv(TABLAS / "38_dilucion_acoplada.csv", index=False)
    u = out[(out.forma == "uniforme") & (out.dilucion == 0.10)].iloc[0]
    a = out[(out.forma == "acoplada_al_vcd") & (out.dilucion == 0.10)].iloc[0]
    print(f"\n  Reading: with the same 10% peak, the VCD-coupled one keeps the day in "
          f"{a['mismo_dia']} of {a['cultivos_pareados']} and the uniform one in "
          f"{u['mismo_dia']} of {u['cultivos_pareados']}. "
          + ("The coupled one is milder, which is expected: its average is smaller and "
             "it concentrates the correction after the VCD peak, which is where lactate "
             "is already falling."
             if a["mismo_dia"] >= u["mismo_dia"] else
             "The coupled one is MORE severe than the uniform one of the same peak, so the "
             "published sensitivity underestimates the effect."))
    return out


def parte_b():
    """The score of 3.9 against the observed frequency."""
    print("\n=== B. The score of section 3.9 is not a probability ===")
    d = pd.read_csv(TABLAS / "28_pregunta_operativa.csv")
    # The CSV does not store the score culture by culture, but it does the threshold
    # of each flagged fraction, and the threshold of fraction 0.50 IS the median of the
    # score: it is the value that leaves half the cultures above.
    um = d[d["fraccion_marcada"].notna()].set_index("fraccion_marcada")["umbral"]
    disc = d[d["detalle"].astype(str).str.startswith("AUC")].iloc[0]
    n, ev = int(disc["n"]), int(disc["eventos"])
    obs = ev / n
    mediana = float(um.loc[0.50])
    fila = {
        "cultivos": n,
        "siguen_produciendo": ev,
        "frecuencia_observada": round(obs, 4),
        "mediana_de_la_puntuacion": round(mediana, 4),
        "cuartil_superior": round(float(um.loc[0.25]), 4),
        "cuartil_inferior": round(float(um.loc[0.75]), 4),
        "rango_intercuartil": round(float(um.loc[0.25] - um.loc[0.75]), 4),
        "factor_mediana_sobre_observada": round(mediana / obs, 2),
    }
    print(f"  {n} cultures, {ev} still produce on day 7: observed frequency {obs:.2f}.")
    print(f"  The score has median {mediana:.4f} and its central half goes from "
          f"{fila['cuartil_inferior']:.4f} to {fila['cuartil_superior']:.4f}, "
          f"that is {fila['rango_intercuartil']:.4f} wide.")
    print(f"  The median is {fila['factor_mediana_sobre_observada']:.2f} times the observed "
          f"frequency. The quantity RANKS well (AUC {disc['valor']:.3f}) and is not a "
          f"probability: read as such it would say that almost all cultures keep "
          f"producing, when {obs:.0%} do.")
    out = pd.DataFrame([fila])
    out.to_csv(TABLAS / "38_puntuacion_operativa.csv", index=False)
    return out


def main() -> None:
    parte_a()
    parte_b()
    print("\nWritten: outputs/tablas/38_dilucion_acoplada.csv, 38_puntuacion_operativa.csv")


if __name__ == "__main__":
    main()
