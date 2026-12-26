"""
S12_03 - Distribuciones de referencia para el monitoreo del modelo.

Calcula, con el conjunto de ENTRENAMIENTO, la distribucion de referencia de
las puntuaciones del modelo final y de las entradas principales. El backend
compara contra este archivo la distribucion de las solicitudes recibidas
(indice de estabilidad poblacional, PSI) para detectar desvios.

Ejecucion (desde la raiz del repositorio):
    python scripts/S12_03_referencia_monitoreo.py
Salida:
    monitoreo/referencia_monitoreo.json
"""
from pathlib import Path
import os
import json

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

RAIZ = Path(__file__).resolve().parents[1]
DATASET = Path(os.environ.get("S12_DATASET", RAIZ / "datasets" / "S9_dataset_enriquecido_2025.csv"))
INDICES = Path(os.environ.get("S12_INDICES", RAIZ / "datasets" / "S4_02_resultados" / "indices_particion.npz"))
MODELO = RAIZ / "S9_13_resultados_hiperparametros_dl" / "modelo_MLP_Profunda_Dropout_alto_42.keras"
PREPRO = RAIZ / "S9_13_resultados_hiperparametros_dl" / "preprocesador_train.joblib"
SALIDA = RAIZ / "monitoreo" / "referencia_monitoreo.json"
SALIDA.parent.mkdir(exist_ok=True)

CAT = ["COD_GRADO", "GEN_ALU", "COD_DEPE", "RURAL_RBD", "COD_JOR", "COD_REG_RBD", "COD_REG_ALU"]
NUM = ["EDAD_ALU", "PROM_GRAL_2024", "ASISTENCIA_2024", "REPROBADO_2024", "RETIRO_2024", "TIENE_HISTORIAL_2024"]
VARS = CAT + NUM
CONTINUAS = ["EDAD_ALU", "PROM_GRAL_2024", "ASISTENCIA_2024"]
CATEGORICAS_MON = ["COD_GRADO", "COD_DEPE", "TIENE_HISTORIAL_2024"]

df = pd.read_csv(DATASET, sep=";", encoding="utf-8-sig", usecols=VARS + ["RETIRO"], low_memory=False)
with np.load(INDICES) as ix:
    train = ix["train"].copy()
tr = df.iloc[train].copy()
for c in CAT:
    tr[c] = tr[c].astype("string").fillna("SIN_DATO").astype(str)
for c in NUM:
    tr[c] = pd.to_numeric(tr[c], errors="coerce")

pre = joblib.load(PREPRO)
modelo = tf.keras.models.load_model(MODELO, compile=False)
scores = modelo.predict(pre.transform(tr[VARS]).astype(np.float32), batch_size=8192, verbose=0).ravel()


def bins_continuos(x, n=10):
    x = pd.Series(x).dropna()
    cortes = np.unique(np.quantile(x, np.linspace(0, 1, n + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    prop = pd.cut(x, cortes, include_lowest=True).value_counts(normalize=True, sort=False).to_numpy()
    return {"cortes": [None if not np.isfinite(c) else float(c) for c in cortes], "proporciones": prop.tolist()}


ref = {
    "descripcion": "Distribuciones del conjunto de entrenamiento (540.495 registros) para calcular PSI",
    "n_entrenamiento": int(len(tr)),
    "score": bins_continuos(scores),
    "porcentaje_alertas_entrenamiento": float((scores >= 0.78).mean() * 100),
    "score_medio_entrenamiento": float(scores.mean()),
    "continuas": {c: bins_continuos(tr[c]) for c in CONTINUAS},
    "faltantes": {c: float(tr[c].isna().mean()) for c in CONTINUAS},
    "categoricas": {c: tr[c].astype(str).str.replace(r"\.0$", "", regex=True).value_counts(normalize=True).to_dict()
                    for c in CATEGORICAS_MON},
}
SALIDA.write_text(json.dumps(ref, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in ref.items() if k in ("n_entrenamiento", "porcentaje_alertas_entrenamiento",
                                                         "score_medio_entrenamiento")}, indent=2))
print("Referencia guardada en", SALIDA)
