r"""ACIF104 | S4_03: refinamiento de MLP sobre VALIDACION, sin evaluar test.

Requisitos: ejecutar S4_02 primero. En la carpeta del proyecto:
    python -u .\S4_03_ajuste_arquitectura_MLP.py

Compara el modelo S4_02 ponderado guardado contra dos arquitecturas
alternativas, manteniendo los MISMOS índices y preprocesador de S4_02.
Selecciona por Average Precision (PR-AUC sklearn) en validación y busca
un umbral F2 en validación para analizar el compromiso precision/recall.
NO usa etiquetas ni métricas del conjunto de prueba.
"""

import json
import os
import random
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    fbeta_score, f1_score, precision_score, recall_score, roc_auc_score,
)

SEMILLA = 42
DATASET = Path("S4_dataset_preparado_2025.csv")
ANTERIOR = Path("S4_02_resultados")
SALIDA = Path("S4_03_resultados")
BATCH_SIZE = 1024
EPOCAS = 40
PACIENCIA = 7
CATEGORICAS = ["COD_GRADO", "GEN_ALU", "COD_DEPE", "RURAL_RBD",
               "COD_JOR", "COD_REG_RBD", "COD_REG_ALU"]
VARIABLES = CATEGORICAS + ["EDAD_ALU"]


def preparar():
    for ruta in [DATASET, ANTERIOR / "indices_particion.npz",
                 ANTERIOR / "preprocesador_train.joblib",
                 ANTERIOR / "modelo_ponderacion.keras"]:
        if not ruta.exists():
            raise FileNotFoundError(f"Falta {ruta}. Ejecuta primero S4_02.")
    print("Leyendo dataset e índices originales de S4_02...", flush=True)
    df = pd.read_csv(DATASET, sep=";", encoding="utf-8-sig",
                     low_memory=False, usecols=VARIABLES + ["RETIRO"])
    for col in CATEGORICAS:
        df[col] = df[col].astype("string").fillna("SIN_DATO").astype(str)
    df["EDAD_ALU"] = pd.to_numeric(df["EDAD_ALU"], errors="coerce")
    if df["RETIRO"].isna().any() or not set(df["RETIRO"].unique()).issubset({0, 1}):
        raise ValueError("RETIRO debe ser binaria y sin faltantes.")
    indices = np.load(ANTERIOR / "indices_particion.npz")
    train, val, test = (indices[k] for k in ("train", "val", "test"))
    if len(train) + len(val) + len(test) != len(df):
        raise ValueError("Las particiones S4_02 no coinciden con el dataset actual.")
    if len(np.unique(np.concatenate([train, val, test]))) != len(df):
        raise ValueError("Particiones solapadas o incompletas.")
    transformador = joblib.load(ANTERIOR / "preprocesador_train.joblib")
    X_train = transformador.transform(df.iloc[train][VARIABLES]).astype(np.float32)
    X_val = transformador.transform(df.iloc[val][VARIABLES]).astype(np.float32)
    y_train = df["RETIRO"].iloc[train].to_numpy(dtype=np.int32)
    y_val = df["RETIRO"].iloc[val].to_numpy(dtype=np.int32)
    # Nunca se accede a y_test ni se transforma X_test en este experimento.
    print(f"Train={len(train):,} Val={len(val):,} Test reservado={len(test):,} "
          f"Entradas={X_train.shape[1]}", flush=True)
    return X_train, X_val, y_train, y_val


def crear_modelo(entradas, nombre):
    if nombre == "compacta_32_16_l2":
        capas = [
            tf.keras.layers.Dense(32, activation="relu",
                                  kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
            tf.keras.layers.Dense(16, activation="relu",
                                  kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        ]
    elif nombre == "regularizada_64_32_dropout":
        capas = [
            tf.keras.layers.Dense(64, activation="relu",
                                  kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation="relu",
                                  kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
            tf.keras.layers.Dropout(0.2),
        ]
    else:
        raise ValueError(nombre)
    modelo = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(entradas,)),
        *capas,
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
                 tf.keras.metrics.AUC(curve="ROC", name="roc_auc")],
    )
    return modelo


def buscar_umbral_f2(y, proba):
    # Sólo validación. 0.01 a 0.99; se informa también umbral fijo 0.5.
    umbrales = np.round(np.arange(0.01, 1.0, 0.01), 2)
    filas = []
    for u in umbrales:
        pred = (proba >= u).astype(np.int8)
        filas.append({
            "umbral": float(u),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f2": fbeta_score(y, pred, beta=2, zero_division=0),
            "alertas": int(pred.sum()),
        })
    tabla = pd.DataFrame(filas)
    # Desempate: menor número de alertas si F2 coincide.
    mejor = tabla.sort_values(["f2", "alertas"], ascending=[False, True]).iloc[0]
    return float(mejor["umbral"]), tabla


def evaluar(nombre, modelo, X_val, y_val, epocas):
    proba = modelo.predict(X_val, batch_size=4096, verbose=0).ravel()
    umbral, tabla = buscar_umbral_f2(y_val, proba)
    tabla.to_csv(SALIDA / f"umbrales_{nombre}.csv", index=False)
    metricas = {
        "modelo": nombre,
        "epocas_ejecutadas": epocas,
        "pr_auc_val": average_precision_score(y_val, proba),
        "roc_auc_val": roc_auc_score(y_val, proba),
        "umbral_f2_val": umbral,
    }
    for etiqueta, u in [("05", 0.5), ("f2", umbral)]:
        pred = (proba >= u).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        metricas.update({
            f"precision_{etiqueta}": precision_score(y_val, pred, zero_division=0),
            f"recall_{etiqueta}": recall_score(y_val, pred, zero_division=0),
            f"f1_{etiqueta}": f1_score(y_val, pred, zero_division=0),
            f"f2_{etiqueta}": fbeta_score(y_val, pred, beta=2, zero_division=0),
            f"accuracy_{etiqueta}": accuracy_score(y_val, pred),
            f"tn_{etiqueta}": int(tn), f"fp_{etiqueta}": int(fp),
            f"fn_{etiqueta}": int(fn), f"tp_{etiqueta}": int(tp),
        })
    print(pd.Series(metricas).to_string(), flush=True)
    return metricas


def graficar(historial, nombre):
    h = historial.history
    pd.DataFrame(h).assign(epoca=np.arange(1, len(h["loss"]) + 1)).to_csv(
        SALIDA / f"historial_{nombre}.csv", index=False)
    for clave, etiqueta in [("loss", "Pérdida binary cross-entropy"),
                           ("pr_auc", "PR-AUC aproximada (Keras)")]:
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(h[clave]) + 1), h[clave], label="Entrenamiento")
        plt.plot(range(1, len(h["val_" + clave]) + 1),
                 h["val_" + clave], label="Validación")
        plt.xlabel("Época")
        plt.ylabel(etiqueta)
        plt.title(f"{etiqueta} - {nombre}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(SALIDA / f"curva_{clave}_{nombre}.png", dpi=160)
        plt.close()


def main():
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    tf.keras.utils.set_random_seed(SEMILLA)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        print("Aviso: determinismo completo no disponible.")
    SALIDA.mkdir(parents=True, exist_ok=True)
    X_train, X_val, y_train, y_val = preparar()
    clases, conteos = np.unique(y_train, return_counts=True)
    pesos = {int(c): float(len(y_train) / (2 * n)) for c, n in zip(clases, conteos)}
    print("Pesos de clase:", pesos, flush=True)
    resultados = []

    # Baseline ya entrenada en S4_02: no se vuelve a ajustar ni entrenar.
    print("\n--- Evaluando baseline S4_02 (64-32 ponderada) ---", flush=True)
    baseline = tf.keras.models.load_model(ANTERIOR / "modelo_ponderacion.keras")
    resultados.append(evaluar("base_64_32_ponderacion", baseline, X_val, y_val, 13))
    del baseline
    tf.keras.backend.clear_session()

    for nombre in ("compacta_32_16_l2", "regularizada_64_32_dropout"):
        print(f"\n--- Entrenando {nombre} ---", flush=True)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEMILLA)
        modelo = crear_modelo(X_train.shape[1], nombre)
        historial = modelo.fit(
            X_train, y_train,
            class_weight=pesos,
            validation_data=(X_val, y_val),
            epochs=EPOCAS, batch_size=BATCH_SIZE, verbose=2,
            callbacks=[tf.keras.callbacks.EarlyStopping(
                monitor="val_pr_auc", mode="max", patience=PACIENCIA,
                restore_best_weights=True,
            )],
        )
        graficar(historial, nombre)
        modelo.save(SALIDA / f"modelo_{nombre}.keras")
        resultados.append(evaluar(nombre, modelo, X_val, y_val,
                                  len(historial.history["loss"])))
        del modelo

    tabla = pd.DataFrame(resultados).sort_values("pr_auc_val", ascending=False)
    tabla.to_csv(SALIDA / "comparacion_arquitecturas_validacion.csv", index=False)
    ganador = str(tabla.iloc[0]["modelo"])
    config = {
        "dataset": str(DATASET),
        "indices_y_preprocesador": str(ANTERIOR),
        "semilla": SEMILLA,
        "estrategia_balanceo": "ponderacion de clases calculada solo sobre train",
        "arquitecturas": {
            "base_64_32_ponderacion": "64-32 ReLU, Adam 0.001, sin regularizacion; S4_02",
            "compacta_32_16_l2": "32-16 ReLU, L2=1e-4, Adam 0.0005",
            "regularizada_64_32_dropout": "64-32 ReLU, L2=1e-4, dropout=0.2, Adam 0.0005",
        },
        "seleccion": "mayor average_precision_score en validacion",
        "umbral": "F2 en validacion, rejilla 0.01 a 0.99; reportar tambien 0.5",
        "modelo_seleccionado": ganador,
        "conjunto_prueba": "reservado; NO evaluado",
        "tensorflow": tf.__version__,
    }
    (SALIDA / "configuracion_ajuste.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== COMPARACIÓN DE ARQUITECTURAS (VALIDACIÓN) ===", flush=True)
    print(tabla[["modelo", "pr_auc_val", "roc_auc_val", "umbral_f2_val",
                 "precision_f2", "recall_f2", "f2_f2", "fp_f2"]].to_string(index=False))
    print(f"\nModelo seleccionado por PR-AUC: {ganador}")
    print(f"Resultados: {SALIDA.resolve()}")
    print("Test reservado; no se ha evaluado.")


if __name__ == "__main__":
    main()
