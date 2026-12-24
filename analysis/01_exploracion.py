"""01 - Exploration of the mmc3.xlsx supplement (Gangadharan et al. 2021).

Describes the file before modelling: durations, missing values, coverage of
days 1-4, imputed fraction and lactate profile.

Run:      python analysis/01_exploracion.py
Outputs:  outputs/tablas/*.csv

Developed by Arturo Rodriguez.
"""

import numpy as np
import pandas as pd

from _comun import TABLAS as OUT, XLSX, cargar

# Lactate and glucose are the axis; VCD to normalize by biomass; glutamine and
# ammonium for glutamine metabolism; pH and osmolality as process conditions.
NUCLEO = ["[Lactate]", "[Glucose]", "VCD", "[Glutamine]", "[NH3]",
          "pH", "Osmolality", "[Glutamate]"]


def describir_series(nombre: str, df: pd.DataFrame) -> pd.DataFrame:
    """Structure summary: number of cultures, durations and gaps."""
    dur = df.groupby("cult")["day"].agg(dia_min="min", dia_max="max", n_filas="count")
    # continuous = one row per day from d1 to the last day
    dur["continuo"] = dur["n_filas"] == dur["dia_max"]
    print(f"\n=== {nombre} ===")
    print(f"rows={len(df)}  cultures={df['cult'].nunique()}  days {df['day'].min():.0f}-{df['day'].max():.0f}")
    print("distribution of duration (last day):")
    print(dur["dia_max"].value_counts().sort_index().to_string())
    print(f"cultures with complete days: {int(dur['continuo'].sum())}/{len(dur)}")
    return dur


def faltantes(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in df.columns if c not in ("Culture ID", "cult", "day")]
    return df[cols].isna().mean().mul(100).round(2).sort_values(ascending=False)


def cobertura_ventana(raw: pd.DataFrame, dias=(1, 4)) -> pd.DataFrame:
    """Days actually measured per culture in the 1-4 window, per variable."""
    v = raw[(raw["day"] >= dias[0]) & (raw["day"] <= dias[1])]
    filas = []
    for c in NUCLEO:
        n = v.groupby("cult")[c].count().reindex(raw["cult"].unique()).fillna(0)
        filas.append({"variable": c, "dias_medidos_media": round(n.mean(), 2),
                      "cultivos_>=3dias": int((n >= 3).sum()),
                      "cultivos_>=2dias": int((n >= 2).sum()),
                      "cultivos_0dias": int((n == 0).sum())})
    return pd.DataFrame(filas)


def fraccion_imputada(raw: pd.DataFrame, gap: pd.DataFrame, dias=(1, 4)) -> pd.DataFrame:
    """Percentage of the 1-4 window that comes from the authors' gap-filling.

    The gap-filling used the whole culture, so a filled value of day 3 may
    contain information from later days.
    """
    m = raw.merge(gap, on=["cult", "day"], suffixes=("_r", "_g"))
    v = m[(m["day"] >= dias[0]) & (m["day"] <= dias[1])]
    filas = []
    for c in NUCLEO:
        filas.append({"variable": c,
                      "pct_imputado_d1_4": round(v[c + "_r"].isna().mean() * 100, 1),
                      "pct_imputado_cultivo_completo": round(m[c + "_r"].isna().mean() * 100, 1)})
    return pd.DataFrame(filas)


def perfil_lactato(gap: pd.DataFrame) -> pd.DataFrame:
    """Lactate peak per culture (descriptive, not the event definition)."""
    filas = []
    for c, d in gap.groupby("cult"):
        s = d["[Lactate]"].values
        dias = d["day"].values
        i = int(np.argmax(s))
        post_min = s[i + 1:].min() if i < len(s) - 1 else np.nan
        filas.append({"cult": c, "duracion": dias[-1], "dia_pico": dias[i],
                      "frac_duracion": dias[i] / dias[-1],
                      "lactato_pico": s[i], "lactato_min_post": post_min,
                      "caida_rel": np.nan if np.isnan(post_min) else (s[i] - post_min) / s[i] if s[i] > 0 else np.nan})
    return pd.DataFrame(filas)


def cruce_hojas() -> None:
    """Check Midpoint/Endpoint (45 rows with cell line and batch). They have no
    Culture ID, so they cannot be linked to the time series.
    """
    mid = pd.read_excel(XLSX, sheet_name="Midpoint Set")
    end = pd.read_excel(XLSX, sheet_name="Endpoint Set")
    mid.columns = [c.strip() for c in mid.columns]
    end.columns = [c.strip() for c in end.columns]
    print("\n=== Midpoint / Endpoint ===")
    print(f"rows: mid={len(mid)} end={len(end)}")
    print("Cell Line:", mid["Cell Line"].value_counts().to_dict())
    print("Batch:", mid["Batch"].value_counts().to_dict())
    print("Anonymized days -> Midpoint Day:", sorted(mid["Midpoint Day"].unique()),
          "| Harvest Day:", sorted(end["Harvest Day"].unique()))
    print("Unique Culture Volume (mid):", sorted(mid["Culture Volume"].unique()))
    print("[mAb] identical between mid and end:", bool(np.allclose(mid["[mAb]"], end["[mAb]"])))


def main() -> None:
    raw = cargar("Raw Data")
    gap = cargar("Gap-Filled Data")

    describir_series("Raw Data", raw).to_csv(OUT / "duracion_raw.csv")
    describir_series("Gap-Filled Data", gap)

    print("\n--- % of missing cells, Raw Data ---")
    nan_raw = faltantes(raw)
    print(nan_raw.to_string())
    nan_raw.to_csv(OUT / "faltantes_raw.csv", header=["pct_nan"])
    print("\nGap-Filled: total missing =", int(faltantes(gap).sum()))

    cob = cobertura_ventana(raw)
    print("\n--- Actual measured coverage on days 1-4 (Raw) ---")
    print(cob.to_string(index=False))
    cob.to_csv(OUT / "cobertura_dias1_4.csv", index=False)

    imp = fraccion_imputada(raw, gap)
    print("\n--- Fraction imputed by gap-filling ---")
    print(imp.to_string(index=False))
    imp.to_csv(OUT / "fraccion_imputada.csv", index=False)

    perf = perfil_lactato(gap)
    perf.to_csv(OUT / "perfil_lactato.csv", index=False)
    print("\n--- Lactate peak (descriptive) ---")
    print(f"peak day: median {perf['dia_pico'].median():.0f} "
          f"(p25 {perf['dia_pico'].quantile(.25):.0f}, p75 {perf['dia_pico'].quantile(.75):.0f})")
    print(f"fraction of duration: median {perf['frac_duracion'].median():.3f}")
    print(f"cultures with peak on day <= 4: {int((perf['dia_pico'] <= 4).sum())}  "
          "(candidates for exclusion: there is nothing to anticipate)")

    # Culture Volume is constant per culture and is used as the group in
    # leave-one-scale-out
    cv = raw.groupby("cult")["Culture Volume"].nunique()
    print("\nCulture Volume constant per culture:", bool((cv == 1).all()))
    escalas = raw.groupby("cult")["Culture Volume"].first().value_counts().sort_index()
    print("cultures per scale (normalized volume):")
    print(escalas.to_string())
    escalas.to_csv(OUT / "cultivos_por_escala.csv", header=["n_cultivos"])

    cruce_hojas()
    print(f"\nTables written to {OUT}")


if __name__ == "__main__":
    main()
