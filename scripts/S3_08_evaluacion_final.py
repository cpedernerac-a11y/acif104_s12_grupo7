# ============================================================
# S3_08_evaluacion_final.py
# Evaluacion final del modelo seleccionado
#
# Modelo:
# HistGradientBoosting + ponderacion de clases
#
# El conjunto de prueba se utiliza solamente para
# la evaluacion final.
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier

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
# 1. CONFIGURACION
# ------------------------------------------------------------

ARCHIVO = "S3_dataset_objetivo_2025.csv"
RANDOM_STATE = 42


# ------------------------------------------------------------
# 2. CARGAR DATASET
# ------------------------------------------------------------

print("=" * 75)
print("CARGANDO DATASET")
print("=" * 75)

df = pd.read_csv(
    ARCHIVO,
    sep=";",
    encoding="utf-8-sig",
    low_memory=False
)

print(f"Registros cargados: {len(df):,}")


# ------------------------------------------------------------
# 3. DEFINIR VARIABLES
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

variable_objetivo = "RETIRO"

X = df[variables_predictoras].copy()
y = df[variable_objetivo].astype(int).copy()


# Convertir edad a numerico.
# Valores vacios o no numericos pasan a NaN.

X["EDAD_ALU"] = pd.to_numeric(
    X["EDAD_ALU"],
    errors="coerce"
)

print(
    f"Valores faltantes en EDAD_ALU: "
    f"{X['EDAD_ALU'].isna().sum():,}"
)


# ------------------------------------------------------------
# 4. DIVISION 70 % / 15 % / 15 %
# ------------------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)


print("\n" + "=" * 75)
print("DIVISION DEL CONJUNTO")
print("=" * 75)

print(f"Entrenamiento : {len(X_train):,}")
print(f"Validacion    : {len(X_val):,}")
print(f"Prueba        : {len(X_test):,}")

print(
    f"\nCasos RETIRO en entrenamiento: "
    f"{int(y_train.sum()):,}"
)

print(
    f"Casos RETIRO en validacion: "
    f"{int(y_val.sum()):,}"
)

print(
    f"Casos RETIRO en prueba: "
    f"{int(y_test.sum()):,}"
)


# ------------------------------------------------------------
# 5. PREPROCESAMIENTO
# ------------------------------------------------------------

transformador_categorico = Pipeline(
    steps=[
        (
            "imputacion",
            SimpleImputer(
                strategy="most_frequent"
            )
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
            SimpleImputer(
                strategy="median"
            )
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
# 6. CALCULAR PONDERACION DE CLASES
# ------------------------------------------------------------

cantidad_0 = int(
    (y_train == 0).sum()
)

cantidad_1 = int(
    (y_train == 1).sum()
)

total = len(y_train)

peso_0 = total / (
    2 * cantidad_0
)

peso_1 = total / (
    2 * cantidad_1
)

pesos_entrenamiento = np.where(
    y_train == 0,
    peso_0,
    peso_1
)


print("\n" + "=" * 75)
print("PONDERACION DE CLASES")
print("=" * 75)

print(f"Clase 0 - No retiro : {cantidad_0:,}")
print(f"Clase 1 - Retiro    : {cantidad_1:,}")

print(f"\nPeso clase 0: {peso_0:.4f}")
print(f"Peso clase 1: {peso_1:.4f}")


# ------------------------------------------------------------
# 7. CREAR MODELO FINAL
# ------------------------------------------------------------

modelo = HistGradientBoostingClassifier(
    max_iter=100,
    random_state=RANDOM_STATE
)

pipeline = Pipeline(
    steps=[
        (
            "preprocesamiento",
            preprocesador
        ),
        (
            "modelo",
            modelo
        )
    ]
)


# ------------------------------------------------------------
# 8. ENTRENAMIENTO
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("ENTRENANDO MODELO SELECCIONADO")
print("=" * 75)

print(
    "Modelo: HistGradientBoosting "
    "+ ponderacion de clases"
)

pipeline.fit(
    X_train,
    y_train,
    modelo__sample_weight=pesos_entrenamiento
)

print("Entrenamiento finalizado.")


# ------------------------------------------------------------
# 9. PREDICCIONES SOBRE EL CONJUNTO DE PRUEBA
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("EVALUACION SOBRE CONJUNTO DE PRUEBA")
print("=" * 75)

predicciones = pipeline.predict(
    X_test
)

probabilidades = pipeline.predict_proba(
    X_test
)[:, 1]


# ------------------------------------------------------------
# 10. CALCULAR METRICAS
# ------------------------------------------------------------

accuracy = accuracy_score(
    y_test,
    predicciones
)

precision = precision_score(
    y_test,
    predicciones,
    zero_division=0
)

recall = recall_score(
    y_test,
    predicciones,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predicciones,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    probabilidades
)

pr_auc = average_precision_score(
    y_test,
    probabilidades
)

matriz = confusion_matrix(
    y_test,
    predicciones
)


# ------------------------------------------------------------
# 11. MOSTRAR RESULTADOS
# ------------------------------------------------------------

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")
print(f"PR-AUC   : {pr_auc:.4f}")

print("\nMatriz de confusion:")
print(matriz)


# ------------------------------------------------------------
# 12. INTERPRETAR MATRIZ DE CONFUSION
# ------------------------------------------------------------

tn, fp, fn, tp = matriz.ravel()

print("\n" + "=" * 75)
print("DETALLE DE LA MATRIZ DE CONFUSION")
print("=" * 75)

print(
    f"Verdaderos negativos (TN): "
    f"{tn:,}"
)

print(
    f"Falsos positivos (FP):     "
    f"{fp:,}"
)

print(
    f"Falsos negativos (FN):     "
    f"{fn:,}"
)

print(
    f"Verdaderos positivos (TP): "
    f"{tp:,}"
)

print(
    f"\nRetiros reales en prueba: "
    f"{fn + tp:,}"
)

print(
    f"Retiros detectados: "
    f"{tp:,}"
)

print(
    f"Retiros no detectados: "
    f"{fn:,}"
)


# ------------------------------------------------------------
# 13. GUARDAR RESULTADOS
# ------------------------------------------------------------

resultados = pd.DataFrame(
    [
        {
            "Modelo":
                "HistGradientBoosting",

            "Balanceo":
                "Ponderacion",

            "Accuracy":
                accuracy,

            "Precision":
                precision,

            "Recall":
                recall,

            "F1-score":
                f1,

            "ROC-AUC":
                roc_auc,

            "PR-AUC":
                pr_auc,

            "TN":
                tn,

            "FP":
                fp,

            "FN":
                fn,

            "TP":
                tp
        }
    ]
)

resultados.to_csv(
    "S3_resultado_evaluacion_final.csv",
    index=False,
    encoding="utf-8-sig"
)


# ------------------------------------------------------------
# 14. FINALIZAR
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("RESULTADO GUARDADO")
print("=" * 75)

print(
    "Archivo: "
    "S3_resultado_evaluacion_final.csv"
)

print("\nProceso finalizado correctamente.")