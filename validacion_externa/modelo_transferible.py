"""Modelo de riesgo diario transferible (protocolo PROTOCOLO_externa_v2.md).

Dos modelos, entrenados SOLO con los cultivos de AZ y congelados despues:
  A. solo el dia (referencia)
  B. dia + vcd_rel + dvcd_rel
con vcd_rel = VCD(t) / max VCD(1..t) y dvcd_rel = (VCD(t) - VCD(t-1)) / max VCD(1..t),
calculadas solo con datos hasta el dia t (VCD llevada hacia adelante, sin mirar el futuro).
En AZ la VCD esta normalizada min-max con minimo 0, asi que estos cocientes son
iguales que con las unidades originales.

Marco identico al de los scripts 12 y 15: una fila por cultivo y dia en riesgo
(dia 2 en adelante), dia como indicadores d3..d11 y d12p, imputacion por
mediana, escalado robusto (IQR) y regresion logistica con C = 1.0 (sin ajuste).

Uso:
    python validacion_externa/modelo_transferible.py --prueba     # arma las filas de AZ, no guarda nada
    python validacion_externa/modelo_transferible.py --entrenar   # paso 3: entrena en AZ, guarda y calcula el hash

Desarrollado por Arturo Rodriguez.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from importlib import import_module
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

RAIZ = Path(__file__).resolve().parents[1]
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "analysis"))
warnings.filterwarnings("ignore")

DIA = [f"d{k}" for k in range(3, 12)] + ["d12p"]
VCD = ["vcd_rel", "dvcd_rel"]
MODELOS = {"solo_dia": DIA, "dia_vcd": DIA + VCD}
RUTA_MODELO = AQUI / "modelo_transferible.joblib"
RUTA_JSON = AQUI / "modelo_transferible.json"
RUTA_HASH = AQUI / "MODELO_HASH.txt"


def modelo():
    return Pipeline([("i", SimpleImputer(strategy="median")), ("s", RobustScaler()),
                     ("m", LogisticRegression(C=1.0, max_iter=2000))])


def variables_vcd(vcd_diaria: pd.Series) -> pd.DataFrame:
    """vcd_rel y dvcd_rel por dia, con VCD llevada hacia adelante (indice = dia 1..n)."""
    v = vcd_diaria.ffill()
    mx = v.cummax().replace(0, np.nan)
    return pd.DataFrame({"vcd_rel": v / mx, "dvcd_rel": v.diff() / mx})


def filas_cultivo(cult, vcd_diaria: pd.Series, evento: bool, dia_evento, ultimo_dia: int, grupo=None):
    """Una fila por dia en riesgo (dia 2 hasta el shift o la censura)."""
    X = variables_vcd(vcd_diaria)
    ultimo = int(dia_evento) if evento else int(ultimo_dia)
    filas = []
    for d in range(2, ultimo + 1):
        if d not in X.index:
            break
        fila = X.loc[d].to_dict()
        fila.update({"cult": cult, "dia": d,
                     **{f"d{k}": int(d == k) for k in range(3, 12)}, "d12p": int(d >= 12),
                     "y": int(bool(evento) and d == ultimo), "grupo": grupo})
        filas.append(fila)
    return filas


def filas_az() -> pd.DataFrame:
    from _comun import TABLAS, cargar

    raw = cargar("Raw Data")
    et = pd.read_csv(TABLAS / "etiquetas_evento_tasa.csv", index_col="cult")
    filas = []
    for cult, g in raw.sort_values("day").groupby("cult"):
        if cult not in et.index or et.loc[cult, "excluir"]:
            continue
        g = g.set_index("day")
        dias = np.arange(1, int(g.index.max()) + 1)
        vcd = g["VCD"].reindex(dias)
        evento, dia_ev, tiempo = et.loc[cult, ["evento", "dia", "tiempo"]]
        grupo = round(float(g["Culture Volume"].dropna().iloc[0]), 5)
        filas += filas_cultivo(cult, vcd, bool(evento), dia_ev, int(tiempo), grupo)
    return pd.DataFrame(filas)


def hash_archivo(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def entrenar() -> None:
    c15 = import_module("15_correcciones_auditoria")
    pp = filas_az()
    ajustados = {n: modelo().fit(pp[cols], pp["y"]) for n, cols in MODELOS.items()}

    # --- desempeno interno en AZ (validacion agrupada por cultivo), informativo
    p0 = c15.predicciones_fuera_de_fold(pp, MODELOS["solo_dia"])
    p1 = c15.predicciones_fuera_de_fold(pp, MODELOS["dia_vcd"])
    ic, ic_dif = c15.bootstrap_auc(pp, p0, p1)
    interno = {"filas": int(len(pp)), "cultivos": int(pp["cult"].nunique()), "eventos": int(pp["y"].sum()),
               "auc_solo_dia": float(roc_auc_score(pp["y"], p0)), "auc_dia_vcd": float(roc_auc_score(pp["y"], p1)),
               "brier_solo_dia": float(brier_score_loss(pp["y"], p0)),
               "brier_dia_vcd": float(brier_score_loss(pp["y"], p1)),
               "auc_dia_vcd_ic95": [float(ic[0]), float(ic[1])],
               "mejora_auc_ic95": [float(ic_dif[0]), float(ic_dif[1])]}
    print("AZ, validacion por cultivo:", json.dumps(interno, indent=1))

    joblib.dump({"modelos": ajustados, "columnas": MODELOS}, RUTA_MODELO)
    coef = {n: {"columnas": MODELOS[n],
                "coef": ajustados[n].named_steps["m"].coef_[0].tolist(),
                "intercepto": float(ajustados[n].named_steps["m"].intercept_[0]),
                "mediana_imputacion": ajustados[n].named_steps["i"].statistics_.tolist(),
                "centro_escalado": ajustados[n].named_steps["s"].center_.tolist(),
                "escala_escalado": ajustados[n].named_steps["s"].scale_.tolist()} for n in MODELOS}
    RUTA_JSON.write_text(json.dumps({"entrenamiento_az": interno, "modelos": coef}, indent=1), encoding="utf-8")
    h = hash_archivo(RUTA_MODELO)
    RUTA_HASH.write_text(f"{h}  modelo_transferible.joblib\n", encoding="utf-8")
    print("SHA-256 del modelo:", h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prueba", action="store_true")
    ap.add_argument("--entrenar", action="store_true")
    a = ap.parse_args()
    if a.prueba:
        pp = filas_az()
        print(f"AZ: {len(pp)} filas, {pp['cult'].nunique()} cultivos, {int(pp['y'].sum())} eventos")
        print(pp[VCD].describe().loc[["count", "min", "50%", "max"]].round(3))
        print("faltantes en variables VCD:", int(pp[VCD].isna().sum().sum()))
    elif a.entrenar:
        entrenar()
