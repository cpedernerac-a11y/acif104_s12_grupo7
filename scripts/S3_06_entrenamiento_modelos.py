# ============================================================
# S3_06_entrenamiento_modelos.py
# Construccion y entrenamiento de modelos iniciales
# Etapa 1: modelos base SIN balanceo
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# ------------------------------------------------------------
# 1. CARGAR DATASET
# ------------------------------------------------------------

ARCHIVO = "S3_dataset_objetivo_2025.csv"

print("=" * 70)
print("CARGANDO DATASET")
print("=" * 70)

df = pd.read_csv(
    ARCHIVO,
    sep=";",
    encoding="utf-8-sig",
    low_memory=False
)

print(f"Registros cargados: {len(df):,}")
print()


# ------------------------------------------------------------
# 2. DEFINIR VARIABLES
# ------------------------------------------------------------

variables_predictoras = [
    "COD_GRADO",
    "GEN_ALU",
    "COD_DEPE",
    "RURAL_RBD",
    "COD_JOR",
    "COD_REG_RBD",
    "COD_REG_ALU",
    "EDAD_ALU"
]

variable_objetivo = "RETIRO"

X = df[variables_predictoras].copy()
y = df[variable_objetivo].astype(int).copy()

# Convertir EDAD_ALU a formato numerico.
# Los valores vacios o no numericos se transforman en NaN
# y posteriormente serán tratados mediante la mediana.

X["EDAD_ALU"] = pd.to_numeric(
    X["EDAD_ALU"],
    errors="coerce"
)

print(f"\nValores faltantes en EDAD_ALU: {X['EDAD_ALU'].isna().sum():,}")

print("Variables predictoras:")
for variable in variables_predictoras:
    print(f" - {variable}")

print(f"\nVariable objetivo: {variable_objetivo}")

print("\nDistribucion de RETIRO:")
print(y.value_counts())

print("\nDistribucion porcentual:")
print((y.value_counts(normalize=True) * 100).round(2))
print()


# ------------------------------------------------------------
# 3. DEFINIR VARIABLES CATEGORICAS Y NUMERICAS
# ------------------------------------------------------------

variables_categoricas = [
    "COD_GRADO",
    "GEN_ALU",
    "COD_DEPE",
    "RURAL_RBD",
    "COD_JOR",
    "COD_REG_RBD",
    "COD_REG_ALU"
]

variables_numericas = [
    "EDAD_ALU"
]


# ------------------------------------------------------------
# 4. DIVISION 70 % / 15 % / 15 %
# ------------------------------------------------------------

# Primera division:
# 70 % entrenamiento
# 30 % temporal para validacion + prueba

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Segunda division:
# El 30 % temporal se divide en partes iguales:
# 15 % validacion
# 15 % prueba

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("=" * 70)
print("DIVISION DEL CONJUNTO DE DATOS")
print("=" * 70)

print(f"Entrenamiento : {len(X_train):,} registros "
      f"({len(X_train) / len(X) * 100:.2f} %)")

print(f"Validacion    : {len(X_val):,} registros "
      f"({len(X_val) / len(X) * 100:.2f} %)")

print(f"Prueba        : {len(X_test):,} registros "
      f"({len(X_test) / len(X) * 100:.2f} %)")

print()


# ------------------------------------------------------------
# 5. VERIFICAR ESTRATIFICACION
# ------------------------------------------------------------

def mostrar_distribucion(nombre, y_datos):

    cantidad_retiro = int(y_datos.sum())
    total = len(y_datos)
    porcentaje = cantidad_retiro / total * 100

    print(
        f"{nombre:<15} "
        f"Total: {total:>8,} | "
        f"Retiro: {cantidad_retiro:>6,} | "
        f"{porcentaje:.2f} %"
    )


print("=" * 70)
print("DISTRIBUCION DE LA CLASE RETIRO")
print("=" * 70)

mostrar_distribucion("Entrenamiento", y_train)
mostrar_distribucion("Validacion", y_val)
mostrar_distribucion("Prueba", y_test)

print()


# ------------------------------------------------------------
# 6. PREPROCESAMIENTO
# ------------------------------------------------------------

# Variables categoricas:
# - Imputacion por moda en caso de valores faltantes
# - One-Hot Encoding
#
# Variables numericas:
# - Imputacion mediante mediana
# - Estandarizacion

transformador_categorico = Pipeline(
    steps=[
        (
            "imputacion",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

transformador_numerico = Pipeline(
    steps=[
        (
            "imputacion",
            SimpleImputer(strategy="median")
        ),
        (
            "escalado",
            StandardScaler()
        )
    ]
)

preprocesador = ColumnTransformer(
    transformers=[
        (
            "categoricas",
            transformador_categorico,
            variables_categoricas
        ),
        (
            "numericas",
            transformador_numerico,
            variables_numericas
        )
    ]
)


# ------------------------------------------------------------
# 7. DEFINIR MODELOS BASE
# ------------------------------------------------------------

modelos = {
    "Regresion Logistica": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=100,
        random_state=42
    )
}


# ------------------------------------------------------------
# 8. FUNCION PARA EVALUAR LOS MODELOS
# ------------------------------------------------------------

def evaluar_modelo(nombre, modelo, X_datos, y_datos):

    predicciones = modelo.predict(X_datos)

    probabilidades = modelo.predict_proba(X_datos)[:, 1]

    accuracy = accuracy_score(
        y_datos,
        predicciones
    )

    precision = precision_score(
        y_datos,
        predicciones,
        zero_division=0
    )

    recall = recall_score(
        y_datos,
        predicciones,
        zero_division=0
    )

    f1 = f1_score(
        y_datos,
        predicciones,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_datos,
        probabilidades
    )

    pr_auc = average_precision_score(
        y_datos,
        probabilidades
    )

    matriz = confusion_matrix(
        y_datos,
        predicciones
    )

    print("\n" + "=" * 70)
    print(nombre.upper())
    print("=" * 70)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"PR-AUC   : {pr_auc:.4f}")

    print("\nMatriz de confusion:")
    print(matriz)

    return {
        "Modelo": nombre,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    }


# ------------------------------------------------------------
# 9. ENTRENAMIENTO Y EVALUACION EN VALIDACION
# ------------------------------------------------------------

resultados = []

print("=" * 70)
print("ENTRENAMIENTO DE MODELOS BASE - SIN BALANCEO")
print("=" * 70)

for nombre, algoritmo in modelos.items():

    print(f"\nEntrenando: {nombre}...")

    pipeline = Pipeline(
        steps=[
            (
                "preprocesamiento",
                preprocesador
            ),
            (
                "modelo",
                algoritmo
            )
        ]
    )

    pipeline.fit(
        X_train,
        y_train
    )

    resultado = evaluar_modelo(
        nombre,
        pipeline,
        X_val,
        y_val
    )

    resultados.append(resultado)


# ------------------------------------------------------------
# 10. TABLA RESUMEN
# ------------------------------------------------------------

resultados_df = pd.DataFrame(resultados)

print("\n")
print("=" * 70)
print("RESUMEN DE RESULTADOS - VALIDACION")
print("=" * 70)

print(
    resultados_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ------------------------------------------------------------
# 11. GUARDAR RESULTADOS
# ------------------------------------------------------------

resultados_df.to_csv(
    "S3_resultados_modelos_base.csv",
    index=False
)

print("\nResultados guardados en:")
print("S3_resultados_modelos_base.csv")

print("\nProceso finalizado correctamente.")