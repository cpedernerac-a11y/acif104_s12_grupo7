"""
S12_01 - Tercera arquitectura de Deep Learning: red con embeddings.

Compara, en las mismas condiciones que S9_10 (misma particion, ponderacion
de clases, Adam, early stopping por Average Precision y tres semillas),
una red que representa cada variable categorica con un vector aprendido
(embedding) en lugar de One-Hot Encoding.

Ejecucion (desde la raiz del repositorio):
    python scripts/S12_01_red_embeddings.py

Entradas:
    datasets/S9_dataset_enriquecido_2025.csv
    datasets/S4_02_resultados/indices_particion.npz
Salidas:
    resultados/S12_01_resultados_embeddings/
"""
from pathlib import Path
import os
import json
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             fbeta_score, roc_auc_score, average_precision_score,
                             confusion_matrix)

# ------------------------------------------------------------------ rutas
RAIZ = Path(__file__).resolve().parents[1]
DATASET = Path(os.environ.get("S12_DATASET", RAIZ / "datasets" / "S9_dataset_enriquecido_2025.csv"))
INDICES = Path(os.environ.get("S12_INDICES", RAIZ / "datasets" / "S4_02_resultados" / "indices_particion.npz"))
SALIDA = Path(os.environ.get("S12_SALIDA", RAIZ / "resultados" / "S12_01_resultados_embeddings"))
SALIDA.mkdir(parents=True, exist_ok=True)

SEMILLAS = [42, 123, 2026]
EPOCAS, PACIENCIA, BATCH, LR, DROPOUT, L2, UMBRAL = 40, 7, 1024, 0.0005, 0.30, 0.0001, 0.50

CATEGORICAS = ["COD_GRADO", "GEN_ALU", "COD_DEPE", "RURAL_RBD", "COD_JOR", "COD_REG_RBD", "COD_REG_ALU"]
NUMERICAS = ["EDAD_ALU", "PROM_GRAL_2024", "ASISTENCIA_2024"]
BINARIAS = ["REPROBADO_2024", "RETIRO_2024", "TIENE_HISTORIAL_2024"]

# ------------------------------------------------------------------ datos
df = pd.read_csv(DATASET, sep=";", encoding="utf-8-sig",
                 usecols=CATEGORICAS + NUMERICAS + BINARIAS + ["RETIRO"], low_memory=False)
assert len(df) == 772136 and df["RETIRO"].sum() == 11706

with np.load(INDICES) as ind:
    train, val, test = ind["train"].copy(), ind["val"].copy(), ind["test"].copy()
assert (len(train), len(val), len(test)) == (540495, 115820, 115821)

y = df["RETIRO"].to_numpy(np.int32)
y_train, y_val = y[train], y[val]

# Codificacion entera de categorias ajustada SOLO con entrenamiento (0 = desconocida).
vocab, cat_int = {}, {}
for c in CATEGORICAS:
    valores = df[c].astype("string").fillna("SIN_DATO").astype(str)
    categorias = sorted(valores.iloc[train].unique())
    vocab[c] = {v: i + 1 for i, v in enumerate(categorias)}
    cat_int[c] = valores.map(vocab[c]).fillna(0).astype(np.int32).to_numpy()

num_pipe = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                     ("esc", StandardScaler())])
num = df[NUMERICAS].apply(pd.to_numeric, errors="coerce")
num_pipe.fit(num.iloc[train])
x_num_all = num_pipe.transform(num).astype(np.float32)
bin_all = df[BINARIAS].apply(pd.to_numeric, errors="coerce").fillna(-1).to_numpy(np.float32)
x_dense_all = np.hstack([x_num_all, bin_all])


def entradas(idx):
    d = {f"in_{c}": cat_int[c][idx] for c in CATEGORICAS}
    d["in_densas"] = x_dense_all[idx]
    return d


X_train, X_val = entradas(train), entradas(val)
pesos = {0: len(y_train) / (2 * (y_train == 0).sum()), 1: len(y_train) / (2 * (y_train == 1).sum())}


def dim_embedding(n):
    # Regla habitual: min(10, ceil(n/2)), con minimo 2.
    return int(max(2, min(10, np.ceil(n / 2))))


def crear_modelo():
    reg = tf.keras.regularizers.l2(L2)
    ins, piezas = [], []
    for c in CATEGORICAS:
        n = len(vocab[c]) + 1
        i = tf.keras.layers.Input(shape=(), dtype="int32", name=f"in_{c}")
        e = tf.keras.layers.Embedding(n, dim_embedding(n), name=f"emb_{c}")(i)
        ins.append(i)
        piezas.append(e)
    d = tf.keras.layers.Input(shape=(x_dense_all.shape[1],), name="in_densas")
    ins.append(d)
    piezas.append(d)
    x = tf.keras.layers.Concatenate()(piezas)
    for n in (64, 32):
        x = tf.keras.layers.Dense(n, activation="relu", kernel_regularizer=reg)(x)
        x = tf.keras.layers.Dropout(DROPOUT)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    m = tf.keras.Model(ins, out, name="Red_Embeddings")
    m.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="binary_crossentropy",
              metrics=[tf.keras.metrics.BinaryCrossentropy(name="bce")])
    return m


class APVal(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        s = self.model.predict(X_val, batch_size=8192, verbose=0).ravel()
        logs["val_average_precision"] = average_precision_score(y_val, s)
        print(f"  epoca {epoch + 1}: AP val = {logs['val_average_precision']:.5f}", flush=True)


filas = []
for semilla in SEMILLAS:
    tf.keras.utils.set_random_seed(semilla)
    modelo = crear_modelo()
    t0 = time.perf_counter()
    h = modelo.fit(X_train, y_train.reshape(-1, 1).astype(np.float32), validation_data=(X_val, y_val.reshape(-1, 1).astype(np.float32)), epochs=EPOCAS, batch_size=BATCH,
                   class_weight=pesos, verbose=0,
                   callbacks=[APVal(), tf.keras.callbacks.EarlyStopping(
                       monitor="val_average_precision", mode="max", patience=PACIENCIA,
                       restore_best_weights=True)])
    tiempo = time.perf_counter() - t0
    hist = pd.DataFrame(h.history)
    hist.insert(0, "epoca", np.arange(1, len(hist) + 1))
    hist.to_csv(SALIDA / f"historial_Red_Embeddings_{semilla}.csv", index=False)
    mejor = int(hist["val_average_precision"].idxmax())
    s = modelo.predict(X_val, batch_size=8192, verbose=0).ravel()
    p = (s >= UMBRAL).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, p, labels=[0, 1]).ravel()
    filas.append({
        "modelo": "Red_Embeddings", "semilla": semilla, "parametros": modelo.count_params(),
        "epocas_ejecutadas": len(hist), "mejor_epoca": mejor + 1,
        "bce_train_mejor_epoca": hist.loc[mejor, "bce"], "bce_val_mejor_epoca": hist.loc[mejor, "val_bce"],
        "accuracy": accuracy_score(y_val, p), "precision": precision_score(y_val, p, zero_division=0),
        "recall": recall_score(y_val, p), "f1": f1_score(y_val, p), "f2": fbeta_score(y_val, p, beta=2),
        "roc_auc": roc_auc_score(y_val, s), "pr_auc": average_precision_score(y_val, s),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp), "tiempo_segundos": tiempo,
    })
    print(filas[-1], flush=True)

res = pd.DataFrame(filas)
res.to_csv(SALIDA / "01_resultados_por_semilla.csv", index=False)
res.drop(columns=["modelo", "semilla"]).agg(["mean", "std"]).to_csv(SALIDA / "02_resumen.csv")

with open(SALIDA / "03_configuracion.json", "w", encoding="utf-8") as f:
    json.dump({"semillas": SEMILLAS, "epocas": EPOCAS, "paciencia": PACIENCIA, "batch": BATCH,
               "learning_rate": LR, "dropout": DROPOUT, "l2": L2, "capas_densas": [64, 32],
               "dim_embeddings": {c: dim_embedding(len(vocab[c]) + 1) for c in CATEGORICAS},
               "entradas_densas": int(x_dense_all.shape[1])}, f, indent=2, ensure_ascii=False)

modelo.summary(print_fn=lambda t: open(SALIDA / "arquitectura_Red_Embeddings.txt", "a").write(t + "\n"))
print("Listo:", SALIDA)
