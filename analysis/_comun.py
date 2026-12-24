"""Shared functions to load the case-study dataset.

Developed by Arturo Rodriguez.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
XLSX = RAIZ / "data" / "raw" / "1-s2_0-S0098135421000041-mmc3.xlsx"
TABLAS = RAIZ / "outputs" / "tablas"
FIGURAS = RAIZ / "outputs" / "figuras"
TABLAS.mkdir(parents=True, exist_ok=True)
FIGURAS.mkdir(parents=True, exist_ok=True)

# Observation window: the days the model can see.
VENTANA = 4


def cargar(hoja: str = "Raw Data") -> pd.DataFrame:
    """Read a time-series sheet in long format.

    'Culture ID' comes as 'C12_d7' (culture and day together) and is split into
    two columns. In Gap-Filled the lactate column has a trailing space
    ('[Lactate] '), hence the .strip().
    """
    if not XLSX.exists():
        raise FileNotFoundError(
            f"The dataset is not at {XLSX}.\n"
            "It is supplementary material under Elsevier copyright and is not "
            "distributed with the repository. See data/raw/README.md."
        )
    df = pd.read_excel(XLSX, sheet_name=hoja)
    df.columns = [c.strip() for c in df.columns]
    cid = df["Culture ID"].astype(str)
    df["cult"] = cid.str.extract(r"^(C\d+)_")[0]
    df["day"] = cid.str.extract(r"_d(\d+)$")[0].astype(float)
    return df.sort_values(["cult", "day"]).reset_index(drop=True)


# Predictor variables. They are defined only here so that all scripts use the
# same matrix.
NUCLEO = ["[Lactate]", "[Glucose]", "VCD", "[NH3]", "pH", "[Glutamate]"]
EXTENDIDAS = ["[Glutamine]", "Osmolality"]
COCIENTES = [("[Lactate]", "[Glucose]"), ("[Lactate]", "VCD")]


def _limpiar(c: str) -> str:
    return (c.replace("[", "").replace("]", "").replace("+", "")
             .replace("-", "").replace(" ", "_").lower())


def construir_variables(raw: pd.DataFrame, extendidas: bool = True) -> pd.DataFrame:
    """Matrix of variables of days 1..VENTANA, one row per culture."""
    from lactateshift import early_window_features

    cols = NUCLEO + (EXTENDIDAS if extendidas else [])
    X = early_window_features(raw, id_col="cult", day_col="day",
                              value_cols=cols, window=VENTANA,
                              ratios=COCIENTES, static_cols=["Culture Volume"])
    X = X.rename(columns=_limpiar).rename(columns={"culture_volume": "escala"})

    # Relative biomass growth in the window (first and last measured value). A
    # culture that grows faster exhausts the substrate sooner.
    v = raw[raw["day"] <= VENTANA].sort_values("day").groupby("cult")["VCD"]
    X["vcd_crec_rel"] = v.last() / v.first().replace(0, np.nan)
    return X
