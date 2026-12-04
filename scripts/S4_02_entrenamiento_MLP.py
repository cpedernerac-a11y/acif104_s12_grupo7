r"""ACIF104 - Semana 4 | Experimento MLP y tres estrategias de balanceo.

Ejecución (PowerShell, desde la carpeta del proyecto):
    python -m pip install numpy pandas scikit-learn matplotlib tensorflow
    python .\S4_02_entrenamiento_MLP.py

IMPORTANTE: este paso NO evalúa el conjunto de prueba. La selección del modelo
se hace únicamente con validación; el test queda reservado para S4_03.
"""

from pathlib import Path
import json
import os
import random

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample
import tensorflow as tf

SEMILLA = 42
ARCHIVO = Path("S4_dataset_preparado_2025.csv")
SALIDA = Path("S4_02_resultados")
EPOCAS = 25
PACIENCIA = 5
BATCH_SIZE = 1024

CATEGORICAS = [
    "COD_GRADO", "GEN_ALU", "COD_DEPE", "RURAL_RBD",
    "COD_JOR", "COD_REG_RBD", "COD_REG_ALU",
]
NUMERICAS = ["EDAD_ALU"]
VARIABLES = CATEGORICAS + NUMERICAS


def fijar_semillas():
    os.environ["PYTHONHASHSEED"] = str(SEMILLA)
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    tf.keras.utils.set_random_seed(SEMILLA)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        print("Aviso: determinismo completo no disponible en este entorno.")


def crear_onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # compatibilidad con versiones antiguas de scikit-learn
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def preparar_datos():
    if not ARCHIVO.exists():
        raise FileNotFoundError(f"No se encuentra {ARCHIVO.resolve()}")

    # Leer únicamente columnas necesarias; evitar cargar las 39 columnas del CSV.
    df = pd.read_csv(
        ARCHIVO, sep=";", encoding="utf-8-sig", low_memory=False,
        usecols=VARIABLES + ["RETIRO"],
    )
    if df["RETIRO"].isna().any() or not set(df["RETIRO"].unique()).issubset({0, 1}):
        raise ValueError("RETIRO debe contener únicamente 0 y 1, sin faltantes.")

    # Tratar los códigos como categorías, no como magnitudes numéricas.
    for col in CATEGORICAS:
        df[col] = df[col].astype("string").fillna("SIN_DATO").astype(str)
    df["EDAD_ALU"] = pd.to_numeric(df["EDAD_ALU"], errors="coerce")

    X = df[VARIABLES]
    y = df["RETIRO"].astype("int8").to_numpy()
    indices = np.arange(len(df))
    idx_train, idx_temp = train_test_split(
        indices, test_size=0.30, random_state=SEMILLA, stratify=y,
    )
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, random_state=SEMILLA, stratify=y[idx_temp],
    )
    # El preprocesamiento se ajusta SOLO sobre train.
    preprocesador = ColumnTransformer([
        ("categoricas", PipelineCategorias(), CATEGORICAS),
        ("edad", PipelineEdad(), NUMERICAS),
    ])
    X_train = preprocesador.fit_transform(X.iloc[idx_train]).astype(np.float32)
    X_val = preprocesador.transform(X.iloc[idx_val]).astype(np.float32)
    y_train = y[idx_train].astype(np.int32)
    y_val = y[idx_val].astype(np.int32)
    y_test = y[idx_test].astype(np.int32)
    del df, X
    return X_train, X_val, y_train, y_val, y_test, idx_train, idx_val, idx_test, preprocesador


def PipelineCategorias():
    from sklearn.pipeline import Pipeline
    return Pipeline([
        ("imputacion", SimpleImputer(strategy="most_frequent")),
        ("onehot", crear_onehot()),
    ])


def PipelineEdad():
    from sklearn.pipeline import Pipeline
    return Pipeline([
        ("imputacion", SimpleImputer(strategy="median")),
        ("escala", StandardScaler()),
    ])


def crear_modelo(n_entradas):
    modelo = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_entradas,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
                 tf.keras.metrics.AUC(curve="ROC", name="roc_auc")],
    )
    return modelo


def umbral_f2(y_real, probabilidades):
    # Umbral optimizado SOLO con validación; beta=2 prioriza recall.
    umbrales = np.round(np.arange(0.01, 0.501, 0.01), 2)
    mejor = (float("-inf"), 0.5)
    for u in umbrales:
        pred = (probabilidades >= u).astype(int)
        p = precision_score(y_real, pred, zero_division=0)
        r = recall_score(y_real, pred, zero_division=0)
        f2 = (5 * p * r / (4 * p + r)) if (4 * p + r) else 0.0
        if f2 > mejor[0]:
            mejor = (f2, float(u))
    return mejor[1], mejor[0]


def main():
    fijar_semillas()
    SALIDA.mkdir(parents=True, exist_ok=True)
    print("Leyendo y preparando los datos...")
    (X_train, X_val, y_train, y_val, y_test,
     idx_train, idx_val, idx_test, preprocesador) = preparar_datos()
    print(f"Train: {len(y_train):,} | Val: {len(y_val):,} | Test reservado: {len(y_test):,}")
    print(f"Entradas después de One-Hot: {X_train.shape[1]}")

    # Persistimos índices y transformador para reproducir exactamente la partición.
    import joblib
    joblib.dump(preprocesador, SALIDA / "preprocesador_train.joblib")
    np.savez_compressed(
        SALIDA / "indices_particion.npz",
        train=idx_train, val=idx_val, test=idx_test,
    )

    clases, conteos = np.unique(y_train, return_counts=True)
    pesos = {int(c): float(len(y_train) / (len(clases) * n)) for c, n in zip(clases, conteos)}
    if len(clases) != 2:
        raise ValueError("El conjunto de entrenamiento no contiene las dos clases.")
    print("Pesos de clase:", pesos)

    resultados = []
    estrategias = ["ponderacion", "oversampling", "undersampling"]
    for estrategia in estrategias:
        print(f"\n--- Entrenando: {estrategia} ---")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEMILLA)
        modelo = crear_modelo(X_train.shape[1])
        x_ent, y_ent = X_train, y_train
        kwargs = {}

        if estrategia == "ponderacion":
            kwargs["class_weight"] = pesos
        elif estrategia == "oversampling":
            # Solo se balancea train. Val/test mantienen la prevalencia real.
            idx0 = np.flatnonzero(y_train == 0)
            idx1 = np.flatnonzero(y_train == 1)
            rng = np.random.default_rng(SEMILLA)
            idx1_extra = rng.choice(idx1, size=len(idx0) - len(idx1), replace=True)
            seleccion = np.concatenate([np.arange(len(y_train)), idx1_extra])
            rng.shuffle(seleccion)
            x_ent, y_ent = X_train[seleccion], y_train[seleccion]
        elif estrategia == "undersampling":
            idx0 = np.flatnonzero(y_train == 0)
            idx1 = np.flatnonzero(y_train == 1)
            rng = np.random.default_rng(SEMILLA)
            seleccion = np.concatenate([rng.choice(idx0, size=len(idx1), replace=False), idx1])
            rng.shuffle(seleccion)
            x_ent, y_ent = X_train[seleccion], y_train[seleccion]

        print(f"Muestras entrenamiento: {len(y_ent):,}; positivos: {int(y_ent.sum()):,}")
        historial = modelo.fit(
            x_ent, y_ent,
            validation_data=(X_val, y_val),
            epochs=EPOCAS, batch_size=BATCH_SIZE, verbose=2,
            callbacks=[tf.keras.callbacks.EarlyStopping(
                monitor="val_pr_auc", mode="max", patience=PACIENCIA,
                restore_best_weights=True,
            )],
            **kwargs,
        )
        pd.DataFrame(historial.history).assign(
            epoca=lambda d: np.arange(1, len(d) + 1)
        ).to_csv(SALIDA / f"historial_{estrategia}.csv", index=False)

        plt.figure(figsize=(8, 5))
        plt.plot(historial.history["loss"], label="Entrenamiento")
        plt.plot(historial.history["val_loss"], label="Validación")
        plt.xlabel("Época")
        plt.ylabel("Binary cross-entropy")
        plt.title(f"Curva de pérdida - {estrategia}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(SALIDA / f"curva_perdida_{estrategia}.png", dpi=160)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.plot(historial.history["pr_auc"], label="Entrenamiento (aprox. Keras)")
        plt.plot(historial.history["val_pr_auc"], label="Validación (aprox. Keras)")
        plt.xlabel("Época")
        plt.ylabel("PR-AUC")
        plt.title(f"Curva PR-AUC - {estrategia}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(SALIDA / f"curva_prauc_{estrategia}.png", dpi=160)
        plt.close()

        probabilidades = modelo.predict(X_val, batch_size=4096, verbose=0).ravel()
        umbral, f2 = umbral_f2(y_val, probabilidades)
        pred = (probabilidades >= umbral).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        fila = {
            "estrategia": estrategia,
            "muestras_entrenamiento": len(y_ent),
            "positivos_entrenamiento": int(y_ent.sum()),
            "epocas_ejecutadas": len(historial.history["loss"]),
            "umbral_validacion": umbral,
            "accuracy_val": accuracy_score(y_val, pred),
            "precision_val": precision_score(y_val, pred, zero_division=0),
            "recall_val": recall_score(y_val, pred, zero_division=0),
            "f1_val": f1_score(y_val, pred, zero_division=0),
            "f2_val": f2,
            "roc_auc_val": roc_auc_score(y_val, probabilidades),
            "pr_auc_val": average_precision_score(y_val, probabilidades),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        }
        resultados.append(fila)
        modelo.save(SALIDA / f"modelo_{estrategia}.keras")
        print(pd.Series(fila).to_string())

    tabla = pd.DataFrame(resultados).sort_values("pr_auc_val", ascending=False)
    tabla.to_csv(SALIDA / "comparacion_balanceo_validacion.csv", index=False)
    ganador = str(tabla.iloc[0]["estrategia"])
    metadatos = {
        "archivo_origen": str(ARCHIVO),
        "semilla": SEMILLA,
        "particion": {"train": int(len(y_train)), "val": int(len(y_val)), "test": int(len(y_test))},
        "positivos": {"train": int(y_train.sum()), "val": int(y_val.sum()), "test_reservado": int(y_test.sum())},
        "variables": VARIABLES,
        "n_entradas_onehot": int(X_train.shape[1]),
        "arquitectura": "Dense(64, relu) -> Dense(32, relu) -> Dense(1, sigmoid)",
        "optimizer": "Adam 0.001", "loss": "binary_crossentropy",
        "epocas_maximas": EPOCAS, "paciencia": PACIENCIA, "batch_size": BATCH_SIZE,
        "criterio_seleccion": "PR-AUC validacion (average_precision_score sklearn)",
        "criterio_umbral": "F2 validacion, umbrales 0.01 a 0.50",
        "estrategia_seleccionada_por_prauc": ganador,
        "version_tensorflow": tf.__version__,
    }
    (SALIDA / "configuracion_experimento.json").write_text(
        json.dumps(metadatos, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== COMPARACIÓN FINAL (SOLO VALIDACIÓN) ===")
    print(tabla[["estrategia", "pr_auc_val", "roc_auc_val", "precision_val", "recall_val", "f1_val", "umbral_validacion"]].to_string(index=False))
    print(f"\nEstrategia mejor por PR-AUC de validación: {ganador}")
    print(f"Archivos guardados en: {SALIDA.resolve()}")
    print("Conjunto de prueba NO evaluado; se reserva para el siguiente paso.")


if __name__ == "__main__":
    main()
