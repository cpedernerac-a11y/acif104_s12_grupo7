"""
S12_02 - SHAP con muestra estratificada y analisis de casos.

Corrige la limitacion de S9_16 (500 registros al azar con solo 3 retiros):
explica 250 estudiantes con retiro y 250 sin retiro del conjunto de prueba,
con el mismo metodo (permutaciones Monte Carlo por variable original,
100 referencias de entrenamiento, 8 permutaciones) y selecciona casos de
verdaderos positivos y falsos negativos con el umbral operativo (0,78).

Ejecucion (desde la raiz del repositorio):
    python scripts/S12_02_shap_estratificado.py
"""
from pathlib import Path
import os
import json

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
DATASET = Path(os.environ.get("S12_DATASET", RAIZ / "datasets" / "S9_dataset_enriquecido_2025.csv"))
INDICES = Path(os.environ.get("S12_INDICES", RAIZ / "datasets" / "S4_02_resultados" / "indices_particion.npz"))
MODELO = Path(os.environ.get("S12_MODELO", RAIZ / "S9_13_resultados_hiperparametros_dl" / "modelo_MLP_Profunda_Dropout_alto_42.keras"))
PREPRO = Path(os.environ.get("S12_PREPRO", RAIZ / "S9_13_resultados_hiperparametros_dl" / "preprocesador_train.joblib"))
OUT = Path(os.environ.get("S12_SALIDA", RAIZ / "resultados" / "S12_02_resultados_shap"))
OUT.mkdir(parents=True, exist_ok=True)

CAT = ["COD_GRADO", "GEN_ALU", "COD_DEPE", "RURAL_RBD", "COD_JOR", "COD_REG_RBD", "COD_REG_ALU"]
NUM = ["EDAD_ALU", "PROM_GRAL_2024", "ASISTENCIA_2024"]
BIN = ["REPROBADO_2024", "RETIRO_2024", "TIENE_HISTORIAL_2024"]
VARS = CAT + NUM + BIN
UMBRAL, N_POR_CLASE, N_REF, NPERM, SEMILLA = 0.78, 250, 100, 8, 42

df = pd.read_csv(DATASET, sep=";", encoding="utf-8-sig", usecols=VARS + ["RETIRO"], low_memory=False)
with np.load(INDICES) as ix:
    train, val, test = (ix[k].copy() for k in ("train", "val", "test"))
assert len(df) == 772136 and len(test) == 115821

rng = np.random.default_rng(SEMILLA)
y_test = df["RETIRO"].to_numpy()[test]
pos = rng.choice(test[y_test == 1], N_POR_CLASE, replace=False)
neg = rng.choice(test[y_test == 0], N_POR_CLASE, replace=False)
bg = df.iloc[rng.choice(train, N_REF, replace=False)].copy()
sample = df.iloc[np.concatenate([pos, neg])].copy()
del df
y = sample.pop("RETIRO").to_numpy(int)
for frame in (bg, sample):
    for c in CAT:
        frame[c] = frame[c].astype("string").fillna("SIN_DATO").astype(str)
    for c in NUM + BIN:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")

pre = joblib.load(PREPRO)
model = tf.keras.models.load_model(MODELO, compile=False)
assert model.count_params() == 18049
b = pre.transform(bg[VARS]).astype(np.float32)
x = pre.transform(sample[VARS]).astype(np.float32)

groups = []
for name in pre.get_feature_names_out():
    suf = name.split("__", 1)[-1]
    if suf.startswith("missingindicator_"):
        suf = suf[len("missingindicator_"):]
    m = [v for v in VARS if suf == v or suf.startswith(v + "_")]
    assert len(m) == 1, (name, m)
    groups.append(VARS.index(m[0]))
masks = np.array(groups)


def predict(a):
    return model.predict(np.asarray(a, dtype=np.float32), batch_size=8192, verbose=0).ravel()


baseline = float(predict(b).mean())
scores = predict(x)
phi = np.zeros((len(x), 13))
for i, row in enumerate(x):
    perms = [rng.permutation(13) for _ in range(NPERM // 2)]
    perms += [p[::-1] for p in perms]
    arr = np.empty((NPERM, 12, N_REF, x.shape[1]), dtype=np.float32)
    for j, p in enumerate(perms):
        cur = b.copy()
        for k, g in enumerate(p[:-1]):
            cur[:, masks == g] = row[masks == g]
            arr[j, k] = cur
    vals = predict(arr.reshape(-1, x.shape[1])).reshape(NPERM, 12, N_REF).mean(axis=2)
    for j, p in enumerate(perms):
        phi[i, p] += np.diff(np.r_[baseline, vals[j], scores[i]]) / NPERM
    if (i + 1) % 50 == 0:
        print(f"Explicaciones: {i + 1}/{len(x)}", flush=True)
err = np.abs(baseline + phi.sum(axis=1) - scores)
assert err.max() < 1e-4

pred = (scores >= UMBRAL).astype(int)
tipo = np.where((y == 1) & (pred == 1), "VP", np.where((y == 1) & (pred == 0), "FN",
                np.where((y == 0) & (pred == 1), "FP", "VN")))

imp = pd.DataFrame({"variable": VARS,
                    "importancia_media_absoluta": np.abs(phi).mean(axis=0),
                    "media_abs_retiro": np.abs(phi[y == 1]).mean(axis=0),
                    "media_abs_sin_retiro": np.abs(phi[y == 0]).mean(axis=0),
                    "contribucion_media_VP": phi[tipo == "VP"].mean(axis=0),
                    "contribucion_media_FN": phi[tipo == "FN"].mean(axis=0)})
imp["grupo"] = ["Historica" if v in NUM[1:] + BIN else "Original" for v in VARS]
imp = imp.sort_values("importancia_media_absoluta", ascending=False)
imp.to_csv(OUT / "01_importancia_global_estratificada.csv", index=False)
imp.groupby("grupo").importancia_media_absoluta.sum().to_csv(OUT / "02_importancia_por_grupo.csv")
pd.Series(tipo).value_counts().to_csv(OUT / "03_tipos_en_muestra.csv")

fig, ax = plt.subplots(figsize=(9, 6))
a = imp.iloc[::-1]
ax.barh(a.variable, a.media_abs_retiro, label="Con retiro (250)", alpha=.85)
ax.barh(a.variable, a.media_abs_sin_retiro, label="Sin retiro (250)", alpha=.6)
ax.set_xlabel("Media de |SHAP| (unidades de puntuacion)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "04_importancia_por_clase.png", dpi=160)
plt.close(fig)

# Casos: VP de mayor puntuacion, VP cercano al umbral, FN mas bajo y FN cercano al umbral.
casos = {}
idx_vp, idx_fn = np.where(tipo == "VP")[0], np.where(tipo == "FN")[0]
casos["VP_alto"] = idx_vp[np.argmax(scores[idx_vp])]
casos["VP_umbral"] = idx_vp[np.argmin(scores[idx_vp])]
casos["FN_bajo"] = idx_fn[np.argmin(scores[idx_fn])]
casos["FN_umbral"] = idx_fn[np.argmax(scores[idx_fn])]
filas = []
for nombre, i in casos.items():
    exp = shap.Explanation(values=phi[i], base_values=baseline, feature_names=VARS,
                           data=sample[VARS].iloc[i].to_numpy())
    shap.plots.waterfall(exp, max_display=8, show=False)
    plt.title(f"{nombre}: puntuacion {scores[i]:.3f}")
    plt.tight_layout()
    plt.savefig(OUT / f"05_caso_{nombre}.png", dpi=160, bbox_inches="tight")
    plt.close()
    fila = {"caso": nombre, "puntuacion": float(scores[i])}
    fila.update(sample[VARS].iloc[i].to_dict())
    top = np.argsort(-np.abs(phi[i]))[:4]
    fila["principales_contribuciones"] = "; ".join(f"{VARS[k]}={phi[i, k]:+.3f}" for k in top)
    filas.append(fila)
pd.DataFrame(filas).to_csv(OUT / "06_casos.csv", index=False)

meta = dict(metodo="SHAP por permutaciones Monte Carlo por variable original", version_shap=shap.__version__,
            semilla=SEMILLA, referencias=N_REF, permutaciones=NPERM, muestra_retiro=N_POR_CLASE,
            muestra_sin_retiro=N_POR_CLASE, baseline=baseline, error_maximo=float(err.max()), umbral=UMBRAL,
            tipos=pd.Series(tipo).value_counts().to_dict())
(OUT / "07_configuracion.json").write_text(json.dumps(meta, indent=2, default=int), encoding="utf-8")
print(imp.to_string(index=False))
print(pd.DataFrame(filas).to_string(index=False))
print(json.dumps(meta, indent=2, default=int))
