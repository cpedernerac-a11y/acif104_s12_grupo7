
from pathlib import Path
import gc
import time
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve
)

# ============================================================
# 1. CONFIGURACION
# ============================================================

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos

DATASET = BASE / "S9_dataset_enriquecido_2025.csv"

INDICES = (
    BASE / "S4_02_resultados"
    / "indices_particion.npz"
)

SALIDA = BASE / "S9_09_resultados_modelos_ml"
SALIDA.mkdir(exist_ok=True)

SEMILLAS = [42, 123, 2026]

UMBRAL = 0.50

TECNICAS = [
    "Sin_balanceo",
    "Ponderacion",
    "Oversampling",
    "Undersampling"
]

CATEGORICAS = [
    "COD_GRADO",
    "GEN_ALU",
    "COD_DEPE",
    "RURAL_RBD",
    "COD_JOR",
    "COD_REG_RBD",
    "COD_REG_ALU"
]

NUMERICAS = [
    "EDAD_ALU",
    "PROM_GRAL_2024",
    "ASISTENCIA_2024"
]

BINARIAS = [
    "REPROBADO_2024",
    "RETIRO_2024",
    "TIENE_HISTORIAL_2024"
]

VARIABLES = CATEGORICAS + NUMERICAS + BINARIAS

# ============================================================
# 2. CARGAR DATASET
# ============================================================

print("=" * 75)
print("COMPARACION DE MODELOS MACHINE LEARNING")
print("=" * 75)

df = pd.read_csv(
    DATASET,
    sep=";",
    encoding="utf-8-sig",
    usecols=VARIABLES + ["RETIRO"],
    low_memory=False
)

assert len(df) == 772136
assert df["RETIRO"].sum() == 11706
assert set(df["RETIRO"].unique()) == {0, 1}

print(f"Estudiantes: {len(df):,}")
print(f"Variables predictivas: {len(VARIABLES)}")

# ============================================================
# 3. RECUPERAR PARTICIONES
# ============================================================

with np.load(INDICES) as indices:

    train = indices["train"].copy()
    val = indices["val"].copy()
    test = indices["test"].copy()

juntos = np.concatenate([train, val, test])

assert len(juntos) == len(df)
assert np.unique(juntos).size == len(df)
assert juntos.min() >= 0
assert juntos.max() < len(df)

y_train = df.iloc[train]["RETIRO"].to_numpy(
    dtype=np.int32
)

y_val = df.iloc[val]["RETIRO"].to_numpy(
    dtype=np.int32
)

assert len(train) == 540495
assert len(val) == 115820
assert len(test) == 115821
assert y_train.sum() == 8194
assert y_val.sum() == 1756

print("\nPARTICIONES")
print(f"Entrenamiento: {len(train):,}")
print(f"Validacion: {len(val):,}")
print(f"Prueba reservada: {len(test):,}")

# ============================================================
# 4. PREPROCESAMIENTO
# ============================================================

for columna in CATEGORICAS:

    df[columna] = (
        df[columna]
        .astype("string")
        .fillna("SIN_DATO")
        .astype(str)
    )

for columna in NUMERICAS + BINARIAS:

    df[columna] = pd.to_numeric(
        df[columna],
        errors="coerce"
    )

preprocesador = ColumnTransformer(
    transformers=[
        (
            "categoricas",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float32
            ),
            CATEGORICAS
        ),
        (
            "numericas",
            Pipeline([
                (
                    "imputacion",
                    SimpleImputer(
                        strategy="median",
                        add_indicator=True
                    )
                ),
                (
                    "escalado",
                    StandardScaler()
                )
            ]),
            NUMERICAS
        ),
        (
            "binarias",
            SimpleImputer(
                strategy="constant",
                fill_value=-1
            ),
            BINARIAS
        )
    ],
    remainder="drop"
)

print("\nAjustando preprocesamiento...")

x_train = preprocesador.fit_transform(
    df.iloc[train][VARIABLES]
).astype(np.float32)

x_val = preprocesador.transform(
    df.iloc[val][VARIABLES]
).astype(np.float32)

assert x_train.shape[1] == 59
assert x_val.shape[1] == 59

print(f"Caracteristicas: {x_train.shape[1]}")

del df, juntos
gc.collect()

# ============================================================
# 5. FUNCION DE BALANCEO
# ============================================================

def aplicar_balanceo(tecnica, semilla):

    rng = np.random.default_rng(semilla)

    clase_0 = np.flatnonzero(y_train == 0)
    clase_1 = np.flatnonzero(y_train == 1)

    if tecnica == "Sin_balanceo":

        return x_train, y_train, None

    if tecnica == "Ponderacion":

        pesos = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )

        return x_train, y_train, pesos

    if tecnica == "Oversampling":

        adicionales = rng.choice(
            clase_1,
            size=len(clase_0) - len(clase_1),
            replace=True
        )

        seleccion = np.concatenate([
            clase_0,
            clase_1,
            adicionales
        ])

    elif tecnica == "Undersampling":

        reducidos = rng.choice(
            clase_0,
            size=len(clase_1),
            replace=False
        )

        seleccion = np.concatenate([
            reducidos,
            clase_1
        ])

    else:

        raise ValueError(
            f"Tecnica desconocida: {tecnica}"
        )

    rng.shuffle(seleccion)

    return (
        x_train[seleccion],
        y_train[seleccion],
        None
    )

# ============================================================
# 6. DEFINIR MODELOS
# ============================================================

def crear_modelos(semilla):

    return {
        "Regresion_Logistica": LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=semilla
        ),

        "Random_Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=5,
            random_state=semilla,
            n_jobs=4
        ),

        "HistGradientBoosting":
            HistGradientBoostingClassifier(
                max_iter=100,
                random_state=semilla,

                # Evita dividir registros duplicados
                # por oversampling entre entrenamiento
                # y validacion interna.
                early_stopping=False
            )
    }

# ============================================================
# 7. FUNCION DE EVALUACION
# ============================================================

def evaluar_modelo(
    modelo,
    nombre,
    tecnica,
    semilla,
    tiempo,
    cantidad_0,
    cantidad_1
):

    scores = modelo.predict_proba(x_val)[:, 1]

    predicciones = (
        scores >= UMBRAL
    ).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predicciones,
        labels=[0, 1]
    ).ravel()

    iteraciones = getattr(
        modelo,
        "n_iter_",
        None
    )

    if iteraciones is not None:

        iteraciones = int(
            np.max(iteraciones)
        )

    resultado = {
        "modelo": nombre,
        "balanceo": tecnica,
        "semilla": semilla,

        "registros_entrenamiento":
            cantidad_0 + cantidad_1,

        "no_retirados_entrenamiento":
            cantidad_0,

        "retirados_entrenamiento":
            cantidad_1,

        "accuracy": accuracy_score(
            y_val, predicciones
        ),

        "precision": precision_score(
            y_val,
            predicciones,
            zero_division=0
        ),

        "recall": recall_score(
            y_val,
            predicciones,
            zero_division=0
        ),

        "f1": f1_score(
            y_val,
            predicciones,
            zero_division=0
        ),

        "f2": fbeta_score(
            y_val,
            predicciones,
            beta=2,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_val, scores
        ),

        "pr_auc": average_precision_score(
            y_val, scores
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),

        "iteraciones": iteraciones,
        "tiempo_segundos": tiempo,
        "umbral": UMBRAL
    }

    return resultado, scores

# ============================================================
# 8. ENTRENAMIENTO GENERAL
# ============================================================

resultados = []
curvas = {}
distribuciones = []

contador = 0

total_experimentos = (
    len(SEMILLAS)
    * len(TECNICAS)
    * 3
)

inicio_general = time.perf_counter()

for semilla in SEMILLAS:

    for tecnica in TECNICAS:

        print("\n" + "=" * 75)
        print(f"SEMILLA: {semilla}")
        print(f"BALANCEO: {tecnica}")
        print("=" * 75)

        x_balanceado, y_balanceado, pesos = (
            aplicar_balanceo(
                tecnica,
                semilla
            )
        )

        cantidad_0 = int(
            (y_balanceado == 0).sum()
        )

        cantidad_1 = int(
            (y_balanceado == 1).sum()
        )

        print(
            f"Registros: {len(y_balanceado):,}"
        )

        print(
            f"No retirados: {cantidad_0:,}"
        )

        print(
            f"Retirados: {cantidad_1:,}"
        )

        distribuciones.append({
            "semilla": semilla,
            "balanceo": tecnica,
            "no_retirados": cantidad_0,
            "retirados": cantidad_1,
            "total": len(y_balanceado)
        })

        modelos = crear_modelos(semilla)

        for nombre in list(modelos):

            modelo = modelos.pop(nombre)

            contador += 1

            print(
                f"\n[{contador}/{total_experimentos}] "
                f"Entrenando {nombre}...",
                flush=True
            )

            inicio = time.perf_counter()

            if pesos is not None:

                modelo.fit(
                    x_balanceado,
                    y_balanceado,
                    sample_weight=pesos
                )

            else:

                modelo.fit(
                    x_balanceado,
                    y_balanceado
                )

            tiempo = (
                time.perf_counter() - inicio
            )

            resultado, scores = evaluar_modelo(
                modelo,
                nombre,
                tecnica,
                semilla,
                tiempo,
                cantidad_0,
                cantidad_1
            )

            resultados.append(resultado)

            print(
                f"PR-AUC: {resultado['pr_auc']:.6f}"
            )

            print(
                f"ROC-AUC: {resultado['roc_auc']:.6f}"
            )

            print(
                f"Precision: {resultado['precision']:.6f}"
            )

            print(
                f"Recall: {resultado['recall']:.6f}"
            )

            print(
                f"F1: {resultado['f1']:.6f}"
            )

            print(
                f"F2: {resultado['f2']:.6f}"
            )

            print(
                f"Tiempo: {tiempo:.2f} segundos",
                flush=True
            )

            if semilla == 42:

                precision, recall, _ = (
                    precision_recall_curve(
                        y_val,
                        scores
                    )
                )

                fpr, tpr, _ = roc_curve(
                    y_val,
                    scores
                )

                curvas[(nombre, tecnica)] = {
                    "precision": precision,
                    "recall": recall,
                    "fpr": fpr,
                    "tpr": tpr,
                    "pr_auc": resultado["pr_auc"],
                    "roc_auc": resultado["roc_auc"]
                }

            # Guardar evidencia progresivamente

            pd.DataFrame(resultados).to_csv(
                SALIDA / "01_resultados_por_semilla.csv",
                index=False,
                encoding="utf-8-sig"
            )

            del modelo, scores
            gc.collect()

        del x_balanceado
        del y_balanceado
        del pesos
        del modelos

        gc.collect()

# ============================================================
# 9. RESUMEN COMPARATIVO
# ============================================================

tabla = pd.DataFrame(resultados)

resumen = tabla.groupby(
    ["modelo", "balanceo"],
    sort=False
).agg(
    repeticiones=("semilla", "count"),

    pr_auc_media=("pr_auc", "mean"),
    pr_auc_desviacion=("pr_auc", "std"),

    roc_auc_media=("roc_auc", "mean"),
    roc_auc_desviacion=("roc_auc", "std"),

    accuracy_media=("accuracy", "mean"),
    precision_media=("precision", "mean"),
    recall_media=("recall", "mean"),

    f1_media=("f1", "mean"),
    f2_media=("f2", "mean"),

    tiempo_medio=("tiempo_segundos", "mean")

).reset_index()

resumen.to_csv(
    SALIDA / "02_resumen_comparacion.csv",
    index=False,
    encoding="utf-8-sig"
)

ranking = resumen.sort_values(
    "pr_auc_media",
    ascending=False
)

ranking.to_csv(
    SALIDA / "03_ranking_modelos.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(distribuciones).to_csv(
    SALIDA / "04_distribucion_balanceo.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 10. GRAFICOS COMPARATIVOS
# ============================================================

metricas = [
    ("pr_auc_media", "Average Precision"),
    ("roc_auc_media", "ROC-AUC"),
    ("recall_media", "Recall"),
    ("precision_media", "Precision"),
    ("f1_media", "F1-score"),
    ("f2_media", "F2-score"),
    ("tiempo_medio", "Tiempo de entrenamiento (s)")
]

for metrica, titulo in metricas:

    comparacion = resumen.pivot(
        index="modelo",
        columns="balanceo",
        values=metrica
    )

    comparacion = comparacion.reindex(
        columns=TECNICAS
    )

    ax = comparacion.plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_title(
        f"Comparacion de modelos: {titulo}"
    )

    ax.set_ylabel(titulo)
    ax.set_xlabel("Modelo")

    if metrica == "pr_auc_media":

        ax.axhline(
            y_val.mean(),
            linestyle="--",
            color="gray",
            label="Referencia por prevalencia"
        )

    ax.legend(title="Balanceo")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        SALIDA / f"grafico_{metrica}.png",
        dpi=180
    )

    plt.close()

# ============================================================
# 11. CURVAS POR MODELO
# ============================================================

for nombre in [
    "Regresion_Logistica",
    "Random_Forest",
    "HistGradientBoosting"
]:

    fig, ax = plt.subplots(figsize=(9, 6))

    for tecnica in TECNICAS:

        datos = curvas[(nombre, tecnica)]

        ax.plot(
            datos["recall"],
            datos["precision"],
            label=(
                f"{tecnica} "
                f"(AP={datos['pr_auc']:.4f})"
            )
        )

    ax.axhline(
        y_val.mean(),
        linestyle="--",
        color="gray",
        label="Referencia por prevalencia"
    )

    ax.set_title(
        f"Precision-Recall: {nombre}"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        SALIDA / f"PR_{nombre}.png",
        dpi=180
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))

    for tecnica in TECNICAS:

        datos = curvas[(nombre, tecnica)]

        ax.plot(
            datos["fpr"],
            datos["tpr"],
            label=(
                f"{tecnica} "
                f"(AUC={datos['roc_auc']:.4f})"
            )
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray"
    )

    ax.set_title(f"Curva ROC: {nombre}")
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        SALIDA / f"ROC_{nombre}.png",
        dpi=180
    )

    plt.close(fig)

# ============================================================
# 12. REGISTRAR CONFIGURACION
# ============================================================

tiempo_total = (
    time.perf_counter() - inicio_general
)

configuracion = {
    "dataset": DATASET.name,
    "escenario": "B_Historico",
    "variables": VARIABLES,
    "caracteristicas_transformadas": 59,
    "semillas": SEMILLAS,
    "tecnicas_balanceo": TECNICAS,
    "umbral_comparativo": UMBRAL,
    "metrica_principal": "Average Precision",
    "particion": str(INDICES.relative_to(BASE)),
    "entrenamiento": len(train),
    "validacion": len(val),
    "prueba_reservada": len(test),
    "test_evaluado_en_este_experimento": False,
    "preprocesamiento": (
        "Ajustado exclusivamente con train "
        "antes del balanceo"
    ),
    "modelos": {
        "Regresion_Logistica": {
            "max_iter": 1000,
            "solver": "lbfgs"
        },
        "Random_Forest": {
            "n_estimators": 100,
            "max_depth": 15,
            "min_samples_leaf": 5,
            "n_jobs": 4
        },
        "HistGradientBoosting": {
            "max_iter": 100,
            "early_stopping": False
        }
    },
    "recursos_computacionales": {
        "procesador": "Intel Core i7-11800H",
        "nucleos": 8,
        "procesadores_logicos": 16,
        "ram_total_gb": 15.67,
        "ram_disponible_previa_gb": 5.98
    },
    "experimentos": len(resultados),
    "tiempo_total_segundos": tiempo_total
}

(SALIDA / "05_configuracion.json").write_text(
    json.dumps(
        configuracion,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

# ============================================================
# 13. RESULTADOS FINALES
# ============================================================

assert len(resultados) == total_experimentos

print("\n" + "=" * 75)
print("RESUMEN COMPARATIVO FINAL")
print("=" * 75)

print(
    ranking.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print(
    f"\nEntrenamientos realizados: {len(resultados)}"
)

print(
    f"Tiempo total: {tiempo_total / 60:.2f} minutos"
)

print(
    f"\nResultados guardados en: {SALIDA}"
)

print(
    "\nEl conjunto de prueba no fue evaluado."
)

print(
    "PROCESO FINALIZADO CORRECTAMENTE"
)
