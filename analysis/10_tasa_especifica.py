"""10 - The shift defined with the specific lactate rate, not with concentration.

Why: defining the shift on lactate concentration is hard to defend, because
concentration mixes the per-cell rate with how many cells there are. In
Gopalakrishnan et al. (2024, COSMIC-dFBA) metabolic changes are characterized
with consumption and secretion rates, not with concentrations.

The idea, with a lactate mass balance in fed-batch:

    dL/dt = q * X - D * L

    L  lactate concentration
    X  viable cell density (VCD)
    q  specific lactate rate (per cell): q > 0 produces, q < 0 consumes
    D  dilution rate from feeding (fed volume / volume / day)

Solving, the per-cell rate over a one-day interval is:

    q = (delta L + D * L_mean) / (integral of X over the interval)

The denominator is the integrated cell density (IVCD) of the interval. Since it
is always positive, WITHOUT dilution (D = 0) the sign of q is the same as that
of delta L: the moment q turns negative coincides with that of the derivative
of concentration. Dilution is what can separate them: if feeding dilutes
lactate, concentration falls even though the cells do not consume it yet.

The problem: the dataset does not give the feeding regime, so D is unknown.
What can be done is a sensitivity analysis: repeat the detection assuming
dilutions from 0 to 5% of volume per day (a generous range for fed-batch) and
see whether the shift day changes. If it does not, the conclusion does not
depend on dilution. If it does, it must be said.

About min-max normalization (x' = (x - min) / range):
- The shape and sign of delta L are preserved (the range is positive).
- The D * L term needs the real L. L' is used, assuming that the real minimum
  of lactate is close to zero (lactate reaches almost 0 in many cultures when
  consumed). The script checks this.
- The magnitude of q stays in relative units: it serves to compare the timing
  of the change, not to give values in pmol/cell/day.

Detection rule with the rate (parallel to the concentration one):
the shift is the start of the first interval in which q < 0 for 2 consecutive
intervals, after there had been net production (q > 0).

Why no magnitude threshold relative to the highest previous production is set:
in the first days VCD is very low, so q comes out inflated (it is divided by
almost nothing). Any "X% of maximum production" threshold is set by that
artefact and removes real shifts. It was tried: with 10%, 21 of 101 shifts were
lost. That is why the main threshold is 0 and the 2% and 5% thresholds are
reported only as sensitivity.

Run:  python analysis/10_tasa_especifica.py

Developed by Arturo Rodriguez.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactateshift import regularize, smooth  # noqa: E402

from _comun import TABLAS, VENTANA, cargar  # noqa: E402

DILUCIONES = [0.0, 0.01, 0.02, 0.03, 0.05]  # fraction of volume per day
N_CONSEC = 2
UMBRAL_RELATIVO = 0.0
UMBRALES_SENSIBILIDAD = [0.02, 0.05]
SUAVIZADO = 3  # same moving average as the concentration definition


def tasas(dias, lac, vcd, D):
    """Specific lactate rate per one-day interval.

    Returns the start day of each interval and q (relative units).
    """
    d, L = regularize(dias, lac)
    _, X = regularize(dias, vcd)
    L = smooth(L, SUAVIZADO)
    dL = np.diff(L)
    L_medio = (L[:-1] + L[1:]) / 2
    ivcd = (X[:-1] + X[1:]) / 2  # trapezoid, 1-day interval
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (dL + D * L_medio) / ivcd
    q[~np.isfinite(q) | (ivcd <= 0)] = np.nan
    return d[:-1], q


def detectar(dias_ini, q, umbral=UMBRAL_RELATIVO):
    """First interval with sustained, non-trivial consumption."""
    for i in range(len(q) - N_CONSEC + 1):
        previo = q[:i]
        if previo.size == 0 or not np.any(previo > 0):
            continue  # there has been no net production yet
        ref = np.nanmax(previo)
        tramo = q[i:i + N_CONSEC]
        if np.all(tramo < 0) and np.all(np.abs(tramo) >= umbral * ref):
            return float(dias_ini[i])
    return np.nan


def main() -> None:
    raw = cargar("Raw Data")
    et = pd.read_csv(TABLAS / "etiquetas_evento.csv", index_col="cult")

    print("=== Assumptions of the normalization ===")
    lac_min = raw.groupby("cult")["[Lactate]"].min()
    print(f"minimum lactate per culture (normalized): median {lac_min.median():.3f}, "
          f"cultures reaching < 0.01: {(lac_min < 0.01).sum()} of {lac_min.notna().sum()}")
    vcd1 = raw[raw["day"] == 1]["VCD"]
    print(f"day-1 VCD (normalized): median {vcd1.median():.3f}  "
          "(the offset of the VCD normalization does not change the sign of q)")

    filas = []
    for cult, g in raw.sort_values("day").groupby("cult"):
        g = g.dropna(subset=["[Lactate]", "VCD"])
        if len(g) < 4:
            continue
        fila = {"cult": cult}
        for D in DILUCIONES:
            dias_ini, q = tasas(g["day"].to_numpy(), g["[Lactate]"].to_numpy(),
                                g["VCD"].to_numpy(), D)
            fila[f"dia_q_D{D:.2f}"] = detectar(dias_ini, q)
        filas.append(fila)
    res = pd.DataFrame(filas).set_index("cult")
    res = res.join(et[["occurred", "day", "excluir"]].rename(
        columns={"occurred": "evento_conc", "day": "dia_conc"}))
    res.to_csv(TABLAS / "shift_por_tasa.csv")

    print("\n=== Shift by specific rate vs by concentration (106 cultures) ===")
    print(f"by concentration (current rule): {int(res['evento_conc'].sum())} with shift")
    # The two agreement columns compare against the CONCENTRATION day, not against
    # D = 0. The sensitivity of the final label to dilution is in script 11.
    resumen = []
    for D in DILUCIONES:
        col = f"dia_q_D{D:.2f}"
        ambos = res["evento_conc"] & res[col].notna()
        dif = (res.loc[ambos, col] - res.loc[ambos, "dia_conc"])
        dentro = res[col] <= VENTANA
        resumen.append({
            "dilucion_por_dia": D,
            "con_shift": int(res[col].notna().sum()),
            "coinciden_en_ocurrencia": int((res[col].notna() == res["evento_conc"]).sum()),
            "mismo_dia_que_concentracion": int((dif == 0).sum()),
            "a_1_dia_de_concentracion": int((dif.abs() <= 1).sum()),
            "dif_mediana": float(dif.median()) if len(dif) else np.nan,
            "shift_dentro_dias_1_4": int(dentro.sum()),
        })
        print(f"\nD = {D:.2f}/day: {int(res[col].notna().sum())} with shift | "
              f"same day as concentration in {int((dif == 0).sum())} of {len(dif)}, "
              f"within ±1 day in {int((dif.abs() <= 1).sum())}")
        print("  difference (rate - concentration):", dif.value_counts().sort_index().to_dict())
    resumen = pd.DataFrame(resumen)

    # Sensitivity to the magnitude threshold (see the note in the docstring)
    print("\n=== Sensitivity to the magnitude threshold ===")
    sens = []
    for u in UMBRALES_SENSIBILIDAD:
        for D in [0.0, 0.02, 0.05]:
            dias = {}
            for cult, g in raw.sort_values("day").groupby("cult"):
                g = g.dropna(subset=["[Lactate]", "VCD"])
                if len(g) < 4:
                    continue
                di, q = tasas(g["day"].to_numpy(), g["[Lactate]"].to_numpy(),
                              g["VCD"].to_numpy(), D)
                dias[cult] = detectar(di, q, u)
            s_ = pd.Series(dias)
            j = et.join(s_.rename("dq"))
            ambos = j["occurred"] & j["dq"].notna()
            dif = (j["dq"] - j["day"])[ambos]
            sens.append({"umbral": u, "dilucion_por_dia": D, "con_shift": int(s_.notna().sum()),
                         "a_1_dia_de_concentracion": int((dif.abs() <= 1).sum()), "comparables": int(ambos.sum())})
    sens = pd.DataFrame(sens)
    sens.to_csv(TABLAS / "shift_por_tasa_umbral.csv", index=False)
    print(sens.to_string(index=False))
    resumen.to_csv(TABLAS / "shift_por_tasa_resumen.csv", index=False)
    print("\n=== Summary ===")
    print(resumen.to_string(index=False))
    print("\nReading: with D = 0 the sign of q is that of the derivative of concentration, "
          "so the differences come from the peak refinement. What matters is "
          "how much the day changes when more dilution is assumed.")


if __name__ == "__main__":
    main()
