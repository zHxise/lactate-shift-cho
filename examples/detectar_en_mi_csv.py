"""Detect the lactate shift in your own CSV.

Expected format: one row per culture and day, with columns
    culture   culture identifier (text or number)
    day       culture day, integer, starting at 1
    lactate   lactate concentration, in any unit

Usage:
    python examples/detectar_en_mi_csv.py my_data.csv
    python examples/detectar_en_mi_csv.py my_data.csv --smoothing 3 --threshold 0.3

Outputs: a table on screen and in <file>_shift.csv, and one figure per culture
in the folder <file>_figures/.

It also accepts the CSV that Excel saves under a Spanish locale (semicolon
between columns and decimal comma). Column names are case-insensitive.

Developed by Arturo Rodriguez.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from lactateshift import detect_shift_batch, isolated_low_points
from lactateshift.detect import regularize, smooth

COLUMNAS = {"culture", "day", "lactate"}


def leer_csv(ruta: Path) -> pd.DataFrame:
    """Read the CSV. If the header is separated by semicolons, as Excel saves it
    under some locales, read it with that separator and a decimal comma.
    """
    with open(ruta, encoding="utf-8-sig") as f:
        encabezado = f.readline()
    if ";" in encabezado and "," not in encabezado:
        datos = pd.read_csv(ruta, sep=";", decimal=",", encoding="utf-8-sig")
        print("Note: the file uses semicolons and a decimal comma (Excel format in "
              "some locales); it was read that way.\n")
    else:
        datos = pd.read_csv(ruta, encoding="utf-8-sig")
    datos.columns = [str(c).strip().lower() for c in datos.columns]
    return datos


def revisar(datos: pd.DataFrame) -> str | None:
    """Return a message if the data cannot be used, or None.
    Problems within each series (repeated days, etc.) are checked by the detector.
    """
    faltan = COLUMNAS - set(datos.columns)
    if faltan:
        return (f"The CSV is missing columns: {sorted(faltan)}. It needs {sorted(COLUMNAS)}; "
                f"found {list(datos.columns)}.")
    if datos.empty:
        return "The CSV has no data: it only contains the header."
    for col in ("day", "lactate"):
        num = pd.to_numeric(datos[col], errors="coerce")
        malos = datos.index[num.isna() & datos[col].notna()]
        if len(malos):
            i = malos[0]
            return (f"In column {col}, row {i + 2} of the file: "
                    f"'{datos.at[i, col]}' is not a number.")
        datos[col] = num
    if datos["day"].isna().any():
        return f"Row {datos.index[datos['day'].isna()][0] + 2} of the file has no day."
    return None


def _orden_natural(s) -> list:
    # C2 before C10
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def main() -> int:
    ap = argparse.ArgumentParser(description="Detect the lactate shift in a CSV.")
    ap.add_argument("csv", type=Path)
    ap.add_argument("--smoothing", type=int, default=3, help="moving average window (days)")
    ap.add_argument("--threshold", type=float, default=0.30, help="minimum relative drop")
    ap.add_argument("--consecutive", type=int, default=2, help="consecutive days of decline")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()

    if not a.csv.exists():
        print(f"File {a.csv} does not exist")
        return 1
    datos = leer_csv(a.csv)
    problema = revisar(datos)
    if problema:
        print(problema)
        return 1
    negativos = sorted(datos.loc[datos["lactate"] < 0, "culture"].astype(str).unique())
    if negativos:
        # warn only, there may be baseline-subtracted data
        print(f"Warning: there is negative lactate in {', '.join(negativos)}. A concentration "
              "cannot be negative; check those data.\n")

    try:
        r = detect_shift_batch(datos, id_col="culture", day_col="day", value_col="lactate",
                               smooth_window=a.smoothing, drop_threshold=a.threshold,
                               n_consecutive=a.consecutive)
    except ValueError as e:
        print(f"Problem with the data: {e}")
        return 1

    # warning about isolated low points (they can create a false shift)
    aislados = {c: isolated_low_points(g["day"], g["lactate"])
                for c, g in datos.groupby("culture")}
    aislados = {c: d for c, d in aislados.items() if d}
    if aislados:
        detalle = "; ".join(f"{c} (day {', '.join(f'{x:.0f}' for x in d)})"
                            for c, d in sorted(aislados.items(), key=lambda kv: _orden_natural(kv[0])))
        print(f"Warning: very low isolated measurement in {detalle}. If it is a measurement "
              "error, the result for that culture may be wrong: a single point like that "
              "can create a false shift. Check its figure.\n")

    tabla = r[["occurred", "day", "time", "drop_fraction", "reason"]].rename(columns={
        "occurred": "shift_detected", "day": "shift_day",
        "drop_fraction": "relative_drop"})
    for col in ("shift_day", "relative_drop"):
        tabla[col] = pd.to_numeric(tabla[col])
    tabla = tabla.loc[sorted(tabla.index, key=_orden_natural)]
    print(tabla.round(3).to_string())
    n = int(tabla["shift_detected"].sum())
    print(f"\n{n} of {len(tabla)} cultures with a detected shift.")
    salida = a.csv.with_name(a.csv.stem + "_shift.csv")
    tabla.to_csv(salida)
    print(f"Table saved to {salida}")

    if not a.no_figures:
        # matplotlib is optional
        try:
            import matplotlib
        except ImportError:
            print("\nmatplotlib is needed for the figures. Install it with:\n"
                  "    pip install matplotlib\n"
                  "or run the script with --no-figures.")
            return 0
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        carpeta = a.csv.with_name(a.csv.stem + "_figures")
        carpeta.mkdir(exist_ok=True)
        for cult, g in datos.groupby("culture"):
            g = g.sort_values("day")
            dias, lac = regularize(g["day"], g["lactate"])
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.plot(g["day"], g["lactate"], "o", color="0.55", label="measured")
            ax.plot(dias, smooth(lac, a.smoothing), "-", lw=2, label="smoothed")
            fila = r.loc[cult]
            if fila["occurred"]:
                ax.axvline(fila["day"], color="tab:red", ls="--", label=f"shift day {fila['day']:.0f}")
            ax.set_xlabel("day"); ax.set_ylabel("lactate"); ax.set_title(str(cult))
            ax.legend(fontsize=8); fig.tight_layout()
            fig.savefig(carpeta / f"{cult}.png", dpi=110); plt.close(fig)
        print(f"Figures saved to {carpeta}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
