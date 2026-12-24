"""Generates the pipeline diagram of the project (docs/pipeline.png).

Run:  python docs/diagrama_pipeline.py

Developed by Arturo Rodriguez.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SALIDA = Path(__file__).resolve().parent / "pipeline.png"

ETAPAS = [
    "1. Raw data\n\n106 CHO cultures\n5 to 500 L, 9 to 18 days\n24 variables",
    "2. Event detection\n\n3-day smoothing\nlactate derivative\ndrop >= 30%",
    "3. Days 1-4 features\n\nlast value, slope,\nmean, n measured,\nratios (28 features)",
    "4. Models\n\nRidge, Random Forest\nCox\nbaselines (median)",
    "5. Validation\n\nrepeated CV, permutation,\nbootstrap, leave-one-\nscale-out, SHAP",
]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), gridspec_kw={"height_ratios": [1.6, 1]})

# example curve
dias = np.arange(1, 16)
lac = np.where(dias <= 6, 1 - np.exp(-0.35 * dias),
               (1 - np.exp(-0.35 * 6)) * np.exp(-0.28 * (dias - 6)))
ax1.plot(dias, lac, "o-")
ax1.axvspan(1, 4, alpha=0.2, color="green", label="observation window (days 1-4)")
ax1.axvline(6, color="red", ls="--", label="lactate shift (median: day 6)")
ax1.set_xlabel("culture day")
ax1.set_ylabel("lactate (example)")
ax1.set_xticks(dias)
ax1.legend(loc="upper right")
ax1.set_title("Example: the model only uses days 1-4 to predict the shift day")

# pipeline
ax2.axis("off")
ax2.set_xlim(0, len(ETAPAS))
ax2.set_ylim(0, 1)
for i, texto in enumerate(ETAPAS):
    ax2.text(i + 0.5, 0.55, texto, ha="center", va="center", fontsize=9,
             bbox=dict(boxstyle="square,pad=0.6", facecolor="white", edgecolor="black"))
    if i < len(ETAPAS) - 1:
        ax2.annotate("", xy=(i + 1.08, 0.55), xytext=(i + 0.92, 0.55),
                     arrowprops=dict(arrowstyle="->"))

# the figures are read from the analysis outputs
tablas = Path(__file__).resolve().parents[1] / "outputs" / "tablas"
try:
    import pandas as pd
    mae = pd.read_csv(tablas / "baseline_por_escala_mae.csv", index_col=0)["mae"]
    resultado = (f"Random Forest MAE: {mae['rf']:.2f} days; scale median: "
                 f"{mae['escala']:.2f} days")
except FileNotFoundError:
    resultado = "Run the scripts in analysis/ to see the results"
ax2.text(len(ETAPAS) / 2, 0.08, resultado, ha="center", va="center", fontsize=9)

fig.suptitle("Project pipeline")
fig.text(0.99, 0.01, "Developed by Arturo Rodriguez", ha="right", va="bottom", fontsize=7)
fig.tight_layout()
fig.savefig(SALIDA, dpi=120)
print(f"Diagram in {SALIDA}")
