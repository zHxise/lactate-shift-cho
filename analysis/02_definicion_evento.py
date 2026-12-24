"""02 - Definition of the lactate shift and sensitivity analysis.

Label: day on which each culture switches from producing to consuming lactate;
those that do not are censored. The rule is in lactateshift.detect.

Decisions:
- The label is computed on 'Raw Data'. The authors' gap-filling (Stineman +
  SVR) uses later points and introduces artificial curvature into the
  derivative. Lactate has only 3% missing in Raw. Gap-Filled is compared at
  the end.
- A shift inside the window (days 1-4) is excluded instead of being marked as
  "no shift", because there is nothing to anticipate there.

Run:  python analysis/02_definicion_evento.py

Developed by Arturo Rodriguez.
"""

from itertools import product

import pandas as pd

from lactateshift import detect_shift_batch
from _comun import TABLAS, VENTANA, cargar

# Frozen parameters of the definition.
SUAVIZADO = 3
N_CONSEC = 2
UMBRAL = 0.30


def etiquetar(df: pd.DataFrame, **kw) -> pd.DataFrame:
    r = detect_shift_batch(df, id_col="cult", day_col="day",
                           value_col="[Lactate]", **kw)
    r["excluir"] = r["occurred"] & (r["day"] <= VENTANA)
    return r


def sensibilidad(df: pd.DataFrame) -> pd.DataFrame:
    """Number of events with different parameter combinations."""
    filas = []
    for v, n, u in product([1, 3, 5], [2, 3], [0.20, 0.30, 0.40, 0.50]):
        e = etiquetar(df, smooth_window=v, n_consecutive=n, drop_threshold=u)
        m = e[~e["excluir"]]
        dias = m.loc[m["occurred"], "day"]
        filas.append({"suavizado": v, "dias_consec": n, "umbral": u,
                      "excluidos": int(e["excluir"].sum()),
                      "n_modelado": len(m), "n_evento": int(m["occurred"].sum()),
                      "censurados": int((~m["occurred"]).sum()),
                      "dia_mediana": dias.median()})
    return pd.DataFrame(filas)


def main() -> None:
    raw = cargar("Raw Data")
    et = etiquetar(raw, smooth_window=SUAVIZADO, n_consecutive=N_CONSEC,
                   drop_threshold=UMBRAL)
    et.to_csv(TABLAS / "etiquetas_evento.csv")

    exc, mod = et[et["excluir"]], et[~et["excluir"]]
    print(f"=== Frozen definition (smoothing={SUAVIZADO}, "
          f"consecutive={N_CONSEC}, threshold={UMBRAL}) ===")
    print(f"total cultures: {len(et)}")
    print(f"excluded for shift within days 1-{VENTANA}: {len(exc)} -> {list(exc.index)}")
    n = int(mod["occurred"].sum())
    print(f"modelling set: {len(mod)} | with event {n} | "
          f"censored {len(mod)-n} -> {list(mod[~mod['occurred']].index)}")

    d = mod.loc[mod["occurred"], "day"]
    print(f"\nevent day: median {d.median():.0f} (p25 {d.quantile(.25):.0f}, "
          f"p75 {d.quantile(.75):.0f}, range {d.min():.0f}-{d.max():.0f})")
    print("distribution:", d.value_counts().sort_index().to_dict())
    print(f"anticipation over the window: median {d.median()-VENTANA:.0f} days; "
          f"{int((d - VENTANA <= 1).sum())}/{len(d)} events only one day after the close")

    print("\n=== Sensitivity to parameters ===")
    sens = sensibilidad(raw)
    sens.to_csv(TABLAS / "sensibilidad_definicion.csv", index=False)
    print(sens.pivot_table(index=["suavizado", "dias_consec"], columns="umbral",
                           values="n_evento").to_string())

    # How much and in which direction refine_peak moves the day in the real data
    sin_ref = etiquetar(raw, smooth_window=SUAVIZADO, n_consecutive=N_CONSEC,
                        drop_threshold=UMBRAL, refine_peak=False)
    ambos = et["occurred"] & sin_ref["occurred"]
    mov = (et.loc[ambos, "day"] - sin_ref.loc[ambos, "day"]).value_counts().sort_index()
    print("\n=== Effect of refine_peak in the real data ===")
    print("day offset (with - without refinement):", mov.to_dict())
    mov.rename_axis("desplazamiento").rename("cultivos").to_csv(TABLAS / "refine_real.csv")

    gap = cargar("Gap-Filled Data")
    et_gap = etiquetar(gap, smooth_window=SUAVIZADO, n_consecutive=N_CONSEC,
                       drop_threshold=UMBRAL)
    comp = et[["occurred", "day"]].join(et_gap[["occurred", "day"]],
                                        lsuffix="_raw", rsuffix="_gap")
    comp.to_csv(TABLAS / "comparacion_raw_gap.csv")
    dif = (comp["day_raw"] - comp["day_gap"]).abs()
    print("\n=== Raw vs Gap-Filled (same rule) ===")
    print(f"with event: raw={int(et['occurred'].sum())} gap={int(et_gap['occurred'].sum())} | "
          f"change class: {int((comp['occurred_raw'] != comp['occurred_gap']).sum())}")
    print(f"difference in day: median {dif.median():.1f}, max {dif.max():.0f}, "
          f"with difference >=2 days: {int((dif >= 2).sum())}")
    print(f"\nTables in {TABLAS}")


if __name__ == "__main__":
    main()
