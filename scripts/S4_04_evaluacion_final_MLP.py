r"""ACIF104 - S4_04: evaluación FINAL del MLP en test reservado.

Requiere haber ejecutado S4_02 y S4_03 en la misma carpeta.
Ejecutar en PowerShell:
    python -m py_compile .\S4_04_evaluacion_final_MLP.py
    python -u .\S4_04_evaluacion_final_MLP.py

No entrena modelos ni ajusta el umbral con test. El modelo y el umbral
se leen de los resultados de VALIDACIÓN de S4_03.
"""

import json
import os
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
    ConfusionMatrixDisplay, f1_score, fbeta_score, precision_score,
    recall_score, roc_auc_score, roc_curve, precision_recall_curve,
)

SEMILLA = 42
DATASET = Path("S4_dataset_preparado_2025.csv")
DIR_S402 = Path("S4_02_resultados")
DIR_S403 = Path("S4_03_resultados")
SALIDA = Path("S4_04_resultados")
CATEGORICAS = ["COD_GRADO", "GEN_ALU", "COD_DEPE", "RURAL_RBD",
               "COD_JOR", "COD_REG_RBD", "COD_REG_ALU"]
VARIABLES = CATEGORICAS + ["EDAD_ALU"]
MODELOS = {
    "regularizada_64_32_dropout": DIR_S403 / "modelo_regularizada_64_32_dropout.keras",
    "compacta_32_16_l2": DIR_S403 / "modelo_compacta_32_16_l2.keras",
    "base_64_32_ponderacion": DIR_S402 / "modelo_ponderacion.keras",
}


def cargar_seleccion():
    """Congelar elección del modelo y umbral previamente elegidos en validación."""
    ruta = DIR_S403 / "comparacion_arquitecturas_validacion.csv"
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta {ruta}. Ejecuta primero S4_03.")
    tabla = pd.read_csv(ruta)
    requeridas = {"modelo", "pr_auc_val", "umbral_f2_val"}
    if not requeridas.issubset(tabla.columns):
        raise ValueError(f"Faltan columnas en {ruta}: {requeridas - set(tabla.columns)}")
    if tabla["modelo"].duplicated().any():
        raise ValueError("Modelos duplicados en el resumen de validación.")
    seleccion = tabla.sort_values("pr_auc_val", ascending=False).iloc[0]
    nombre = str(seleccion["modelo"])
    if nombre not in MODELOS:
        raise ValueError(f"Modelo desconocido: {nombre}")
    umbral = float(seleccion["umbral_f2_val"])
    if not 0 < umbral < 1:
        raise ValueError("El umbral validado debe estar entre 0 y 1.")
    # Evitar elegir otro modelo/umbral accidentalmente por discrepancias de archivos.
    config = DIR_S403 / "configuracion_ajuste.json"
    if config.is_file():
        configuracion = json.loads(config.read_text(encoding="utf-8"))
        if configuracion.get("modelo_seleccionado") != nombre:
            raise ValueError("La selección en el JSON no coincide con el CSV de S4_03.")
    return nombre, umbral, float(seleccion["pr_auc_val"])


def cargar_test():
    indices_path = DIR_S402 / "indices_particion.npz"
    preproc_path = DIR_S402 / "preprocesador_train.joblib"
    for ruta in (DATASET, indices_path, preproc_path):
        if not ruta.is_file():
            raise FileNotFoundError(f"Falta {ruta}. Revisa los resultados de S4_02.")

    print("Leyendo datos y particiones originales...", flush=True)
    df = pd.read_csv(DATASET, sep=";", encoding="utf-8-sig",
                     low_memory=False, usecols=VARIABLES + ["RETIRO"])
    for columna in CATEGORICAS:
        df[columna] = df[columna].astype("string").fillna("SIN_DATO").astype(str)
    df["EDAD_ALU"] = pd.to_numeric(df["EDAD_ALU"], errors="coerce")
    if df["RETIRO"].isna().any() or not set(df["RETIRO"].unique()).issubset({0, 1}):
        raise ValueError("La variable RETIRO debe ser binaria y no contener nulos.")

    with np.load(indices_path) as particiones:
        train = particiones["train"].copy()
        val = particiones["val"].copy()
        test = particiones["test"].copy()
    todos = np.concatenate((train, val, test))
    if (len(todos) != len(df) or np.any(todos < 0)
            or np.any(todos >= len(df)) or len(np.unique(todos)) != len(df)):
        raise ValueError("Las particiones no cubren el dataset exactamente una vez.")
    print(f"Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}", flush=True)

    # Solo se aplica el transformador previamente ajustado con train.
    preprocesador = joblib.load(preproc_path)
    X_test = preprocesador.transform(df.iloc[test][VARIABLES]).astype(np.float32)
    y_test = df.iloc[test]["RETIRO"].to_numpy(dtype=np.int32)
    return X_test, y_test


def calcular_metricas(y, probabilidades, umbral):
    pred = (probabilidades >= umbral).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "umbral": float(umbral),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilidades)),
        "pr_auc_average_precision": float(average_precision_score(y, probabilidades)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "alertas": int(tp + fp),
    }


def graficar(y, proba, umbral, resultado):
    pred = (proba >= umbral).astype(np.int32)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=["Sin retiro", "Retiro"]).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Matriz de confusión - test (umbral {umbral:.2f})")
    fig.tight_layout()
    fig.savefig(SALIDA / "matriz_confusion_test.png", dpi=180)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y, proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {resultado['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Azar")
    ax.set(xlabel="Tasa de falsos positivos", ylabel="Sensibilidad (Recall)",
           title="Curva ROC - conjunto de prueba")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SALIDA / "curva_roc_test.png", dpi=180)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y, proba)
    prevalencia = float(np.mean(y))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision,
            label=f"Average Precision = {resultado['pr_auc_average_precision']:.4f}")
    ax.axhline(prevalencia, ls="--", color="gray",
               label=f"Prevalencia = {prevalencia:.4f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Curva Precision-Recall - test",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(SALIDA / "curva_precision_recall_test.png", dpi=180)
    plt.close(fig)


def main():
    np.random.seed(SEMILLA)
    nombre, umbral, pr_auc_val = cargar_seleccion()
    modelo_path = MODELOS[nombre]
    if not modelo_path.is_file():
        raise FileNotFoundError(f"Falta el modelo seleccionado: {modelo_path}")
    print(f"Modelo congelado desde validación: {nombre}", flush=True)
    print(f"PR-AUC validación: {pr_auc_val:.6f} | Umbral F2 validación: {umbral:.2f}", flush=True)

    X_test, y_test = cargar_test()
    print(f"Evaluando test: {len(y_test):,} estudiantes; "
          f"retiros: {int(y_test.sum()):,}; variables One-Hot: {X_test.shape[1]}",
          flush=True)
    modelo = tf.keras.models.load_model(modelo_path)
    if int(modelo.input_shape[-1]) != X_test.shape[1]:
        raise ValueError("La dimensión de entrada del modelo no coincide con el preprocesador.")
    proba = modelo.predict(X_test, batch_size=4096, verbose=0).ravel()
    if not np.isfinite(proba).all() or np.any((proba < 0) | (proba > 1)):
        raise ValueError("El modelo devolvió probabilidades inválidas.")

    # Ambas métricas se reportan con test; no se usa test para seleccionar el umbral.
    resultado = calcular_metricas(y_test, proba, umbral)
    referencia = calcular_metricas(y_test, proba, 0.5)
    SALIDA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"escenario": "umbral_f2_validacion", **resultado},
                  {"escenario": "umbral_fijo_0_5_referencia", **referencia}]).to_csv(
        SALIDA / "metricas_finales_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(confusion_matrix(y_test, (proba >= umbral).astype(int), labels=[0, 1]),
                 index=["Real_sin_retiro", "Real_retiro"],
                 columns=["Pred_sin_retiro", "Pred_retiro"]).to_csv(
        SALIDA / "matriz_confusion_test.csv", encoding="utf-8-sig")
    graficar(y_test, proba, umbral, resultado)

    resumen = {
        "modelo_seleccionado_en_validacion": nombre,
        "modelo_archivo": str(modelo_path),
        "umbral_seleccionado_en_validacion": umbral,
        "pr_auc_validacion": pr_auc_val,
        "n_test": int(len(y_test)),
        "positivos_test": int(y_test.sum()),
        "prevalencia_test": float(y_test.mean()),
        "evaluacion": "Una evaluación final, sin reentrenar ni optimizar sobre test",
        "metricas_test_umbral_validacion": resultado,
        "metricas_test_umbral_0_5_solo_referencia": referencia,
        "version_tensorflow": tf.__version__,
    }
    (SALIDA / "resumen_evaluacion_final.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== RESULTADOS FINALES EN TEST (UMBRAL DE VALIDACIÓN) ===", flush=True)
    for clave, valor in resultado.items():
        print(f"{clave:>27}: {valor}", flush=True)
    print(f"\nResultados guardados en: {SALIDA.resolve()}", flush=True)
    print("No se ha entrenado ni seleccionado nada utilizando el test.", flush=True)


if __name__ == "__main__":
    main()
