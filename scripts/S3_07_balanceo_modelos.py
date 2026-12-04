# ============================================================
# S3_07_balanceo_modelos.py
# Evaluacion de tecnicas de balanceo
#
# Tecnicas:
# 1. Ponderacion de clases
# 2. Random Oversampling
# 3. Random Undersampling
#
# Modelos:
# - Regresion Logistica
# - Random Forest
# - HistGradientBoosting
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from sklearn.utils import resample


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


# EDAD_ALU puede contener espacios en blanco.
# Los valores no numericos se convierten en NaN.
X["EDAD_ALU"] = pd.to_numeric(
    X["EDAD_ALU"],
    errors="coerce"
)

print(
    f"Valores faltantes en EDAD_ALU: "
    f"{X['EDAD_ALU'].isna().sum():,}"
)

print("\nDistribucion original:")
print(y.value_counts())

print("\nDistribucion porcentual:")
print(
    (y.value_counts(normalize=True) * 100).round(2)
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

print(
    f"Entrenamiento : {len(X_train):,} "
    f"({len(X_train) / len(X) * 100:.2f} %)"
)

print(
    f"Validacion    : {len(X_val):,} "
    f"({len(X_val) / len(X) * 100:.2f} %)"
)

print(
    f"Prueba        : {len(X_test):,} "
    f"({len(X_test) / len(X) * 100:.2f} %)"
)


# ------------------------------------------------------------
# 5. MOSTRAR DISTRIBUCION
# ------------------------------------------------------------

def mostrar_distribucion(nombre, y_datos):

    total = len(y_datos)
    negativos = int((y_datos == 0).sum())
    positivos = int((y_datos == 1).sum())

    porcentaje = positivos / total * 100

    print(
        f"{nombre:<18} "
        f"Total: {total:>8,} | "
        f"No retiro: {negativos:>8,} | "
        f"Retiro: {positivos:>7,} | "
        f"{porcentaje:>6.2f} %"
    )


print("\nDistribucion despues de la division:")

mostrar_distribucion(
    "Entrenamiento",
    y_train
)

mostrar_distribucion(
    "Validacion",
    y_val
)

mostrar_distribucion(
    "Prueba",
    y_test
)


# ------------------------------------------------------------
# 6. FUNCION DE PREPROCESAMIENTO
# ------------------------------------------------------------

def crear_preprocesador():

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

    return ColumnTransformer(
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
# 7. FUNCION PARA RANDOM OVERSAMPLING
# ------------------------------------------------------------

def aplicar_oversampling(X_datos, y_datos):

    datos = X_datos.copy()
    datos["RETIRO"] = y_datos.values

    clase_0 = datos[
        datos["RETIRO"] == 0
    ]

    clase_1 = datos[
        datos["RETIRO"] == 1
    ]

    # Replicar aleatoriamente la clase minoritaria
    # hasta alcanzar el numero de registros de la clase mayoritaria.

    clase_1_aumentada = resample(
        clase_1,
        replace=True,
        n_samples=len(clase_0),
        random_state=RANDOM_STATE
    )

    balanceado = pd.concat(
        [
            clase_0,
            clase_1_aumentada
        ]
    )

    # Mezclar registros
    balanceado = balanceado.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    X_balanceado = balanceado[
        variables_predictoras
    ].copy()

    y_balanceado = balanceado[
        "RETIRO"
    ].astype(int).copy()

    return X_balanceado, y_balanceado


# ------------------------------------------------------------
# 8. FUNCION PARA RANDOM UNDERSAMPLING
# ------------------------------------------------------------

def aplicar_undersampling(X_datos, y_datos):

    datos = X_datos.copy()
    datos["RETIRO"] = y_datos.values

    clase_0 = datos[
        datos["RETIRO"] == 0
    ]

    clase_1 = datos[
        datos["RETIRO"] == 1
    ]

    # Reducir aleatoriamente la clase mayoritaria
    # al mismo numero de registros de la clase minoritaria.

    clase_0_reducida = resample(
        clase_0,
        replace=False,
        n_samples=len(clase_1),
        random_state=RANDOM_STATE
    )

    balanceado = pd.concat(
        [
            clase_0_reducida,
            clase_1
        ]
    )

    # Mezclar registros
    balanceado = balanceado.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    X_balanceado = balanceado[
        variables_predictoras
    ].copy()

    y_balanceado = balanceado[
        "RETIRO"
    ].astype(int).copy()

    return X_balanceado, y_balanceado


# ------------------------------------------------------------
# 9. CREAR CONJUNTOS BALANCEADOS
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("APLICANDO TECNICAS DE BALANCEO")
print("=" * 75)


# Oversampling

X_train_over, y_train_over = aplicar_oversampling(
    X_train,
    y_train
)

mostrar_distribucion(
    "Oversampling",
    y_train_over
)


# Undersampling

X_train_under, y_train_under = aplicar_undersampling(
    X_train,
    y_train
)

mostrar_distribucion(
    "Undersampling",
    y_train_under
)


# Ponderacion de clases:
# No modifica fisicamente los registros.

mostrar_distribucion(
    "Ponderacion",
    y_train
)


# ------------------------------------------------------------
# 10. DEFINIR MODELOS
# ------------------------------------------------------------

def crear_modelos(ponderado=False):

    if ponderado:

        regresion = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )

        random_forest = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    else:

        regresion = LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )

        random_forest = RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    # HistGradientBoosting no utiliza class_weight
    # de la misma manera en todas las versiones.
    # Para ponderacion utilizaremos sample_weight
    # durante el entrenamiento.

    gradient = HistGradientBoostingClassifier(
        max_iter=100,
        random_state=RANDOM_STATE
    )

    return {
        "Regresion Logistica": regresion,
        "Random Forest": random_forest,
        "HistGradientBoosting": gradient
    }


# ------------------------------------------------------------
# 11. FUNCION DE EVALUACION
# ------------------------------------------------------------

def evaluar_modelo(
    tecnica,
    nombre_modelo,
    pipeline,
    X_datos,
    y_datos
):

    predicciones = pipeline.predict(
        X_datos
    )

    probabilidades = pipeline.predict_proba(
        X_datos
    )[:, 1]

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

    print("\n" + "-" * 75)
    print(
        f"{tecnica.upper()} - "
        f"{nombre_modelo.upper()}"
    )
    print("-" * 75)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"PR-AUC   : {pr_auc:.4f}")

    print("\nMatriz de confusion:")
    print(matriz)

    return {
        "Balanceo": tecnica,
        "Modelo": nombre_modelo,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    }


# ------------------------------------------------------------
# 12. ENTRENAMIENTO GENERAL
# ------------------------------------------------------------

resultados = []


def entrenar_grupo(
    tecnica,
    X_entrenamiento,
    y_entrenamiento,
    ponderado=False
):

    modelos = crear_modelos(
        ponderado=ponderado
    )

    for nombre, algoritmo in modelos.items():

        print(
            f"\nEntrenando {nombre} "
            f"con {tecnica}..."
        )

        pipeline = Pipeline(
            steps=[
                (
                    "preprocesamiento",
                    crear_preprocesador()
                ),
                (
                    "modelo",
                    algoritmo
                )
            ]
        )

        # ----------------------------------------------
        # Caso especial:
        # HistGradientBoosting con ponderacion
        # ----------------------------------------------

        if (
            ponderado
            and nombre == "HistGradientBoosting"
        ):

            # Calcular pesos inversamente proporcionales
            # a la frecuencia de las clases.

            cantidad_0 = (
                y_entrenamiento == 0
            ).sum()

            cantidad_1 = (
                y_entrenamiento == 1
            ).sum()

            total = len(
                y_entrenamiento
            )

            peso_0 = (
                total /
                (2 * cantidad_0)
            )

            peso_1 = (
                total /
                (2 * cantidad_1)
            )

            pesos = np.where(
                y_entrenamiento == 0,
                peso_0,
                peso_1
            )

            pipeline.fit(
                X_entrenamiento,
                y_entrenamiento,
                modelo__sample_weight=pesos
            )

        else:

            pipeline.fit(
                X_entrenamiento,
                y_entrenamiento
            )

        resultado = evaluar_modelo(
            tecnica,
            nombre,
            pipeline,
            X_val,
            y_val
        )

        resultados.append(
            resultado
        )


# ------------------------------------------------------------
# 13. TECNICA 1: PONDERACION DE CLASES
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("1. PONDERACION DE CLASES")
print("=" * 75)

entrenar_grupo(
    "Ponderacion",
    X_train,
    y_train,
    ponderado=True
)
# ------------------------------------------------------------
# 14. TECNICA 2: RANDOM OVERSAMPLING
# ------------------------------------------------------------
print("\n" + "=" * 75)
print("2. RANDOM OVERSAMPLING")
print("=" * 75)

entrenar_grupo(
    "Oversampling",
    X_train_over,
    y_train_over,
    ponderado=False
)
# ------------------------------------------------------------
# 15. TECNICA 3: RANDOM UNDERSAMPLING
# ------------------------------------------------------------
print("\n" + "=" * 75)
print("3. RANDOM UNDERSAMPLING")
print("=" * 75)

entrenar_grupo(
    "Undersampling",
    X_train_under,
    y_train_under,
    ponderado=False
)


# ------------------------------------------------------------
# 16. TABLA RESUMEN
# ------------------------------------------------------------

resultados_df = pd.DataFrame(
    resultados
)

print("\n\n" + "=" * 75)
print("RESUMEN GENERAL - CONJUNTO DE VALIDACION")
print("=" * 75)

print(
    resultados_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ------------------------------------------------------------
# 17. ORDENAR POR F1-SCORE
# ------------------------------------------------------------

ranking = resultados_df.sort_values(
    by="F1-score",
    ascending=False
)

print("\n" + "=" * 75)
print("RANKING SEGUN F1-SCORE")
print("=" * 75)

print(
    ranking.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ------------------------------------------------------------
# 18. GUARDAR RESULTADOS
# ------------------------------------------------------------

resultados_df.to_csv(
    "S3_resultados_balanceo.csv",
    index=False,
    encoding="utf-8-sig"
)

ranking.to_csv(
    "S3_ranking_balanceo.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nArchivos generados:")
print(" - S3_resultados_balanceo.csv")
print(" - S3_ranking_balanceo.csv")

print("\nProceso finalizado correctamente.")