"""ACIF104 S6: comparación reproducible en VALIDACIÓN, sin consultar TEST.

Ejecutar desde la carpeta del proyecto:
    python -u .\\S6_02_comparacion_modelos.py

Requiere S4_dataset_preparado_2025.csv y dos archivos de S4_02_resultados:
indices_particion.npz y preprocesador_train.joblib.
"""
from pathlib import Path
import gc
import json
import os
import random

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
import tensorflow as tf

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos
DATASET = BASE / "S4_dataset_preparado_2025.csv"
ORIGEN = BASE / "S4_02_resultados"
SALIDA = BASE / "S6_02_resultados_comparacion"
SEMILLAS = (42, 123, 2026)
CATEGORICAS = ["COD_GRADO", "GEN_ALU", "COD_DEPE", "RURAL_RBD", "COD_JOR", "COD_REG_RBD", "COD_REG_ALU"]
VARIABLES = CATEGORICAS + ["EDAD_ALU"]
MODELOS = ("HistGradientBoosting", "MLP_base_64_32", "MLP_compacta_32_16_L2", "MLP_regularizada_64_32_L2_Dropout")


def preparar():
    for archivo in (DATASET, ORIGEN / "indices_particion.npz", ORIGEN / "preprocesador_train.joblib"):
        if not archivo.is_file():
            raise FileNotFoundError(f"Archivo requerido no encontrado: {archivo}")
    df = pd.read_csv(DATASET, sep=";", encoding="utf-8-sig", low_memory=False, usecols=VARIABLES + ["RETIRO"])
    if len(df) != 772136:
        raise ValueError(f"El dataset tiene {len(df)} filas; se esperaban 772136.")
    for c in CATEGORICAS:
        df[c] = df[c].astype("string").fillna("SIN_DATO").astype(str)
    df["EDAD_ALU"] = pd.to_numeric(df["EDAD_ALU"], errors="coerce")
    if df["RETIRO"].isna().any() or not set(df["RETIRO"].unique()).issubset({0, 1}):
        raise ValueError("La columna RETIRO debe contener exclusivamente 0 y 1.")
    with np.load(ORIGEN / "indices_particion.npz") as indices:
        train, val, test = (indices[k].copy() for k in ("train", "val", "test"))
    juntos = np.concatenate((train, val, test))
    if len(juntos) != len(df) or np.unique(juntos).size != len(df) or juntos.min() < 0 or juntos.max() >= len(df):
        raise ValueError("Índices de partición incompletos, duplicados o fuera de rango.")
    pre = joblib.load(ORIGEN / "preprocesador_train.joblib")
    # Se transforman exclusivamente train y val; test queda aislado.
    x_train = pre.transform(df.iloc[train][VARIABLES]).astype(np.float32)
    x_val = pre.transform(df.iloc[val][VARIABLES]).astype(np.float32)
    y_train = df["RETIRO"].iloc[train].to_numpy(dtype=np.int32)
    y_val = df["RETIRO"].iloc[val].to_numpy(dtype=np.int32)
    if x_train.shape[1] != 51 or x_val.shape[1] != 51:
        raise ValueError(f"Se esperaban 51 características, se obtuvieron {x_train.shape[1]}.")
    print(f"Train={len(train):,}, val={len(val):,}, test reservado={len(test):,}, características={x_train.shape[1]}", flush=True)
    del df, pre
    return x_train, x_val, y_train, y_val


def construir_mlp(nombre, entradas):
    if nombre == "MLP_base_64_32":
        capas = [tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dense(32, activation="relu")]
        lr, epocas, paciencia = 0.001, 25, 5
    elif nombre == "MLP_compacta_32_16_L2":
        capas = [tf.keras.layers.Dense(32, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
                 tf.keras.layers.Dense(16, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))]
        lr, epocas, paciencia = 0.0005, 40, 7
    elif nombre == "MLP_regularizada_64_32_L2_Dropout":
        capas = [tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
                 tf.keras.layers.Dropout(0.2),
                 tf.keras.layers.Dense(32, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
                 tf.keras.layers.Dropout(0.2)]
        lr, epocas, paciencia = 0.0005, 40, 7
    else:
        raise ValueError(nombre)
    modelo = tf.keras.Sequential([tf.keras.layers.Input(shape=(entradas,)), *capas, tf.keras.layers.Dense(1, activation="sigmoid")])
    modelo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss="binary_crossentropy",
                   metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc"), tf.keras.metrics.AUC(curve="ROC", name="roc_auc")])
    return modelo, epocas, paciencia


def guardar_curvas(historia, nombre, semilla):
    datos = pd.DataFrame(historia.history)
    datos.insert(0, "epoca", np.arange(1, len(datos) + 1))
    datos.to_csv(SALIDA / f"historial_{nombre}_semilla_{semilla}.csv", index=False)
    # Una figura por arquitectura (semilla 42), para evidenciar entrenamiento y validación.
    if semilla != 42:
        return
    for metrica, etiqueta in (("loss", "Pérdida binary cross-entropy"), ("pr_auc", "PR-AUC aproximada de Keras")):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(datos["epoca"], datos[metrica], label="Entrenamiento")
        ax.plot(datos["epoca"], datos["val_" + metrica], label="Validación")
        ax.set(xlabel="Época", ylabel=etiqueta, title=f"{etiqueta}: {nombre} (semilla 42)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(SALIDA / f"curva_{metrica}_{nombre}.png", dpi=180)
        plt.close(fig)


def main():
    SALIDA.mkdir(exist_ok=True)
    x_train, x_val, y_train, y_val = preparar()
    n = len(y_train)
    conteos = np.bincount(y_train, minlength=2)
    pesos = {i: float(n / (2 * conteos[i])) for i in (0, 1)}
    sample_weight = np.where(y_train == 0, pesos[0], pesos[1]).astype(np.float32)
    print("Pesos de clase:", pesos, flush=True)
    filas = []
    for semilla in SEMILLAS:
        print(f"\n=== SEMILLA {semilla} ===", flush=True)
        random.seed(semilla)
        np.random.seed(semilla)
        tf.keras.utils.set_random_seed(semilla)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            print("Aviso: determinismo completo no disponible.", flush=True)
        # Configuración de S3: max_iter=100; ponderación como en S3_07.
        print("Entrenando HistGradientBoosting...", flush=True)
        hgb = HistGradientBoostingClassifier(max_iter=100, random_state=semilla)
        hgb.fit(x_train, y_train, sample_weight=sample_weight)
        p = hgb.predict_proba(x_val)[:, 1]
        filas.append({"semilla": semilla, "modelo": "HistGradientBoosting", "pr_auc_val": average_precision_score(y_val, p),
                      "roc_auc_val": roc_auc_score(y_val, p), "epocas": np.nan})
        print(f"HGB PR-AUC={filas[-1]['pr_auc_val']:.6f}", flush=True)
        del hgb, p
        gc.collect()
        pd.DataFrame(filas).to_csv(SALIDA / "resultados_por_semilla.csv", index=False)
        for nombre in MODELOS[1:]:
            print(f"Entrenando {nombre}...", flush=True)
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(semilla)
            modelo, epocas, paciencia = construir_mlp(nombre, x_train.shape[1])
            historia = modelo.fit(x_train, y_train, class_weight=pesos, validation_data=(x_val, y_val),
                                  epochs=epocas, batch_size=1024, verbose=2,
                                  callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max",
                                                                              patience=paciencia, restore_best_weights=True)])
            guardar_curvas(historia, nombre, semilla)
            p = modelo.predict(x_val, batch_size=4096, verbose=0).ravel()
            fila = {"semilla": semilla, "modelo": nombre, "pr_auc_val": average_precision_score(y_val, p),
                    "roc_auc_val": roc_auc_score(y_val, p), "epocas": len(historia.history["loss"])}
            filas.append(fila)
            print(f"{nombre}: PR-AUC={fila['pr_auc_val']:.6f}, ROC-AUC={fila['roc_auc_val']:.6f}", flush=True)
            pd.DataFrame(filas).to_csv(SALIDA / "resultados_por_semilla.csv", index=False)
            del modelo, historia, p
            tf.keras.backend.clear_session()
            gc.collect()

    tabla = pd.DataFrame(filas)
    resumen = tabla.groupby("modelo", sort=False).agg(
        repeticiones=("semilla", "count"), pr_auc_media=("pr_auc_val", "mean"),
        pr_auc_desviacion=("pr_auc_val", "std"), roc_auc_media=("roc_auc_val", "mean"),
        roc_auc_desviacion=("roc_auc_val", "std")
    ).reset_index()
    resumen.to_csv(SALIDA / "resumen_comparacion.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    posiciones = np.arange(len(resumen))
    ax.bar(posiciones, resumen["pr_auc_media"], yerr=resumen["pr_auc_desviacion"].fillna(0), capsize=5)
    ax.set_xticks(posiciones, ["HGB", "MLP base", "MLP compacta", "MLP regularizada"])
    ax.set_ylabel("Average Precision en validación")
    ax.set_title("PR-AUC: media y desviación estándar de tres semillas")
    ax.set_ylim(0, max(resumen["pr_auc_media"] + resumen["pr_auc_desviacion"].fillna(0)) * 1.2)
    fig.tight_layout()
    fig.savefig(SALIDA / "comparacion_prauc_semillas.png", dpi=180)
    plt.close(fig)
    configuracion = {"dataset": DATASET.name, "particion": "S4_02_resultados/indices_particion.npz",
                     "preprocesador": "S4_02_resultados/preprocesador_train.joblib", "semillas": list(SEMILLAS),
                     "test": "NO utilizado", "metricas": "average_precision_score y roc_auc_score de sklearn",
                     "hgb": "max_iter=100; sample_weight balanceado", "mlp": "class_weight balanceado; batch=1024; early stopping val_pr_auc",
                     "baseline": "Adam lr=0.001; epochs=25; paciencia=5",
                     "alternativas": "Adam lr=0.0005; epochs=40; paciencia=7; L2=1e-4; dropout=0.2 solo regularizada",
                     "nota": "Semillas de entrenamiento con partición fija; desviaciones no constituyen pruebas de significancia estadística."}
    (SALIDA / "configuracion.json").write_text(json.dumps(configuracion, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== RESUMEN FINAL (SOLO VALIDACIÓN) ===", flush=True)
    print(resumen.to_string(index=False, float_format=lambda z: f"{z:.6f}"), flush=True)
    print(f"\nResultados: {SALIDA}\nEl conjunto de prueba NO fue utilizado.", flush=True)


if __name__ == "__main__":
    main()
