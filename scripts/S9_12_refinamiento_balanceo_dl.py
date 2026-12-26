from pathlib import Path
import os
import gc
import time
import json

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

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

ANTERIOR = BASE / "S9_10_resultados_modelos_dl"

SALIDA = BASE / "S9_12_resultados_balanceo_dl"
SALIDA.mkdir(exist_ok=True)

SEMILLAS = [42, 123, 2026]

EPOCAS = 40
PACIENCIA = 7
BATCH_SIZE = 1024
LEARNING_RATE = 0.0005
UMBRAL = 0.50

ARQUITECTURAS = [
    "MLP_Profunda"
]

ESTRATEGIAS = [
    "Sin_balanceo",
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

# Limitar paralelismo para controlar recursos.

tf.config.threading.set_intra_op_parallelism_threads(8)
tf.config.threading.set_inter_op_parallelism_threads(2)

# ============================================================
# 2. CARGAR DATASET
# ============================================================

print("=" * 75)
print("REFINAMIENTO DE BALANCEO DEEP LEARNING")
print("=" * 75)

print(f"TensorFlow: {tf.__version__}")
print(f"GPU: {tf.config.list_physical_devices('GPU')}")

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

print("\nRecuperando preprocesamiento original...")

preprocesador = joblib.load(ANTERIOR / "preprocesador_train.joblib")

x_train = preprocesador.transform(
    df.iloc[train][VARIABLES]
).astype(np.float32)

x_val = preprocesador.transform(
    df.iloc[val][VARIABLES]
).astype(np.float32)

assert x_train.shape[1] == 59
assert x_val.shape[1] == 59

assert np.isfinite(x_train).all()
assert np.isfinite(x_val).all()

print(f"Caracteristicas: {x_train.shape[1]}")

joblib.dump(
    preprocesador,
    SALIDA / "preprocesador_train.joblib"
)

del df, juntos
gc.collect()

# ============================================================
# 5. PONDERACION DE CLASES
# ============================================================

clases, cantidades = np.unique(
    y_train,
    return_counts=True
)

pesos = {
    int(clase): float(
        len(y_train) / (2 * cantidad)
    )
    for clase, cantidad
    in zip(clases, cantidades)
}

print("\nPesos de clase:")
print(pesos)


# ============================================================
# 5.1 ESTRATEGIAS DE BALANCEO
# ============================================================

def aplicar_balanceo(x, y, estrategia, semilla):

    rng = np.random.default_rng(semilla)

    negativos = np.flatnonzero(y == 0)
    positivos = np.flatnonzero(y == 1)

    if estrategia == "Sin_balanceo":

        return x, y

    elif estrategia == "Oversampling":

        adicionales = rng.choice(
            positivos,
            size=len(negativos) - len(positivos),
            replace=True
        )

        seleccion = np.concatenate([
            negativos,
            positivos,
            adicionales
        ])

    elif estrategia == "Undersampling":

        negativos_reducidos = rng.choice(
            negativos,
            size=len(positivos),
            replace=False
        )

        seleccion = np.concatenate([
            negativos_reducidos,
            positivos
        ])

    else:

        raise ValueError(
            f"Estrategia desconocida: {estrategia}"
        )

    rng.shuffle(seleccion)

    return x[seleccion], y[seleccion]


# ============================================================
# 6. ARQUITECTURAS
# ============================================================

def crear_modelo(nombre, entradas):

    regularizador = tf.keras.regularizers.l2(
        1e-4
    )

    entrada = tf.keras.layers.Input(
        shape=(entradas,),
        name="entrada"
    )

    # --------------------------------------------------------
    # ARQUITECTURA 1: MLP BASE
    # --------------------------------------------------------

    if nombre == "MLP_Base":

        x = tf.keras.layers.Dense(
            64,
            activation="relu"
        )(entrada)

        x = tf.keras.layers.Dense(
            32,
            activation="relu"
        )(x)

    # --------------------------------------------------------
    # ARQUITECTURA 2: MLP PROFUNDA
    # --------------------------------------------------------

    elif nombre == "MLP_Profunda":

        x = entrada

        for neuronas in [128, 64, 32]:

            x = tf.keras.layers.Dense(
                neuronas,
                activation="relu",
                kernel_regularizer=regularizador
            )(x)

            x = tf.keras.layers.Dropout(
                0.20
            )(x)

    # --------------------------------------------------------
    # ARQUITECTURA 3: RED RESIDUAL
    # --------------------------------------------------------

    elif nombre == "Red_Residual":

        x = tf.keras.layers.Dense(
            64,
            activation="relu",
            kernel_regularizer=regularizador
        )(entrada)

        conexion_residual = x

        x = tf.keras.layers.Dense(
            64,
            activation="relu",
            kernel_regularizer=regularizador
        )(x)

        x = tf.keras.layers.Dense(
            64,
            activation="linear",
            kernel_regularizer=regularizador
        )(x)

        x = tf.keras.layers.Add()([
            x,
            conexion_residual
        ])

        x = tf.keras.layers.Activation(
            "relu"
        )(x)

    else:

        raise ValueError(nombre)

    salida = tf.keras.layers.Dense(
        1,
        activation="sigmoid",
        name="salida"
    )(x)

    modelo = tf.keras.Model(
        inputs=entrada,
        outputs=salida,
        name=nombre
    )

    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),

        loss="binary_crossentropy",

        metrics=[
            tf.keras.metrics.AUC(
                curve="PR",
                name="pr_auc",
                num_thresholds=1000
            ),

            tf.keras.metrics.AUC(
                curve="ROC",
                name="roc_auc",
                num_thresholds=1000
            ),

            tf.keras.metrics.BinaryCrossentropy(
                name="bce"
            )
        ]
    )

    return modelo

# ============================================================
# 7. AVERAGE PRECISION POR EPOCA
# ============================================================

class AveragePrecisionValidacion(
    tf.keras.callbacks.Callback
):

    def __init__(self, x, y):

        super().__init__()

        self.x = x
        self.y = y

    def on_epoch_end(self, epoch, logs=None):

        scores = self.model.predict(
            self.x,
            batch_size=4096,
            verbose=0
        ).ravel()

        ap = average_precision_score(
            self.y,
            scores
        )

        if logs is not None:

            logs["val_average_precision"] = ap

        print(
            f" - val_average_precision: {ap:.6f}",
            flush=True
        )

# ============================================================
# 8. FUNCION DE EVALUACION
# ============================================================

def evaluar(
    modelo,
    nombre,
    semilla,
    historial,
    tiempo,
    estrategia
):

    scores = modelo.predict(
        x_val,
        batch_size=4096,
        verbose=0
    ).ravel()

    predicciones = (
        scores >= UMBRAL
    ).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predicciones,
        labels=[0, 1]
    ).ravel()

    mejor_epoca = int(
        np.argmax(
            historial["val_average_precision"]
        ) + 1
    )

    resultado = {
        "modelo": nombre,
        "balanceo": estrategia,
        "semilla": semilla,

        "parametros": modelo.count_params(),

        "epocas_ejecutadas":
            len(historial["loss"]),

        "mejor_epoca": mejor_epoca,

        "loss_train_mejor_epoca":
            historial["loss"][mejor_epoca - 1],

        "loss_val_mejor_epoca":
            historial["val_loss"][mejor_epoca - 1],

        "bce_train_mejor_epoca":
            historial["bce"][mejor_epoca - 1],

        "bce_val_mejor_epoca":
            historial["val_bce"][mejor_epoca - 1],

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
            y_val,
            scores
        ),

        "pr_auc": average_precision_score(
            y_val,
            scores
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),

        "tiempo_segundos": tiempo,
        "umbral": UMBRAL
    }

    return resultado, scores

# ============================================================
# 9. GUARDAR HISTORIALES Y GRAFICOS
# ============================================================

def guardar_historial(
    historial,
    nombre,
    semilla
):

    identificador = f"{nombre}_{semilla}"

    tabla = pd.DataFrame(historial)

    tabla.insert(
        0,
        "epoca",
        np.arange(1, len(tabla) + 1)
    )

    tabla.to_csv(
        SALIDA / f"historial_{identificador}.csv",
        index=False,
        encoding="utf-8-sig"
    )

    for metrica, titulo in [
        ("loss", "Funcion de perdida"),
        ("bce", "Binary cross-entropy"),
        ("pr_auc", "PR-AUC aproximada"),
        ("roc_auc", "ROC-AUC")
    ]:

        plt.figure(figsize=(9, 5))

        plt.plot(
            tabla["epoca"],
            tabla[metrica],
            label="Entrenamiento"
        )

        plt.plot(
            tabla["epoca"],
            tabla[f"val_{metrica}"],
            label="Validacion"
        )

        plt.xlabel("Epoca")
        plt.ylabel(titulo)

        plt.title(
            f"{titulo}: {identificador}"
        )

        plt.legend()
        plt.grid(alpha=0.2)
        plt.tight_layout()

        plt.savefig(
            SALIDA /
            f"curva_{metrica}_{identificador}.png",
            dpi=180
        )

        plt.close()

    plt.figure(figsize=(9, 5))

    plt.plot(
        tabla["epoca"],
        tabla["val_average_precision"],
        label="Average Precision"
    )

    plt.xlabel("Epoca")
    plt.ylabel("Average Precision")

    plt.title(
        f"Convergencia AP: {identificador}"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        SALIDA /
        f"curva_ap_{identificador}.png",
        dpi=180
    )

    plt.close()

# ============================================================
# 10. ENTRENAMIENTO GENERAL
# ============================================================

referencia = pd.read_csv(ANTERIOR / "01_resultados_por_semilla.csv")
referencia = referencia.loc[(referencia["modelo"] == "MLP_Profunda") & (referencia["balanceo"] == "Ponderacion")].copy()
assert len(referencia) == 3
assert set(referencia["semilla"]) == set(SEMILLAS)
assert (referencia["parametros"] == 18049).all()
assert (referencia["umbral"] == UMBRAL).all()
resultados = referencia.to_dict("records")
curvas = {}
contador = 0

total_experimentos = (
    len(SEMILLAS) * len(ARQUITECTURAS)
)

inicio_general = time.perf_counter()

# Recuperar curvas de referencia sin reentrenar.
modelo_ref = tf.keras.models.load_model(
    ANTERIOR / "modelo_MLP_Profunda_42.keras", compile=False
)
scores_ref = modelo_ref.predict(x_val, batch_size=4096, verbose=0).ravel()
ap_ref = average_precision_score(y_val, scores_ref)
roc_ref = roc_auc_score(y_val, scores_ref)
fila = referencia.loc[referencia["semilla"] == 42].iloc[0]
assert np.isclose(ap_ref, fila["pr_auc"], atol=1e-5)
assert np.isclose(roc_ref, fila["roc_auc"], atol=1e-5)
p_ref, r_ref, _ = precision_recall_curve(y_val, scores_ref)
fpr_ref, tpr_ref, _ = roc_curve(y_val, scores_ref)
curvas["Ponderacion"] = dict(precision=p_ref, recall=r_ref,
    fpr=fpr_ref, tpr=tpr_ref, pr_auc=ap_ref, roc_auc=roc_ref)
del modelo_ref, scores_ref
tf.keras.backend.clear_session()
gc.collect()
print("\nResultados de referencia recuperados: 3")
nombre = "MLP_Profunda"
for semilla in SEMILLAS:

    for estrategia in ESTRATEGIAS:

        identificador = f"{nombre}_{estrategia}"

        contador += 1

        print("\n" + "=" * 75)

        print(
            f"[{contador}/{total_experimentos}] "
            f"{estrategia} - Semilla {semilla}"
        )

        print("=" * 75)

        tf.keras.backend.clear_session()
        gc.collect()

        tf.keras.utils.set_random_seed(
            semilla
        )

        x_balanceado, y_balanceado = aplicar_balanceo(
            x_train, y_train, estrategia, semilla
        )
        print(f"Registros: {len(y_balanceado):,}")
        print(f"No retirados: {(y_balanceado == 0).sum():,}")
        print(f"Retirados: {(y_balanceado == 1).sum():,}")

        modelo = crear_modelo(
            nombre,
            x_train.shape[1]
        )

        print(
            f"Parametros: {modelo.count_params():,}"
        )

        if semilla == 42:

            with open(
                SALIDA / f"arquitectura_{nombre}.txt",
                "w",
                encoding="utf-8"
            ) as archivo:

                modelo.summary(
                    print_fn=lambda linea:
                        archivo.write(linea + "\n")
                )

        callback_ap = (
            AveragePrecisionValidacion(
                x_val,
                y_val
            )
        )

        early_stopping = (
            tf.keras.callbacks.EarlyStopping(
                monitor="val_average_precision",
                mode="max",
                patience=PACIENCIA,
                restore_best_weights=True
            )
        )

        inicio = time.perf_counter()

        historial = modelo.fit(
            x_balanceado,
            y_balanceado.reshape(-1, 1),

            class_weight=None,

            validation_data=(
                x_val,
                y_val.reshape(-1, 1)
            ),

            epochs=EPOCAS,
            batch_size=BATCH_SIZE,

            callbacks=[
                callback_ap,
                early_stopping
            ],

            verbose=2
        )

        tiempo = (
            time.perf_counter() - inicio
        )

        resultado, scores = evaluar(
            modelo,
            nombre,
            semilla,
            historial.history,
            tiempo,
            estrategia
        )

        resultados.append(resultado)

        guardar_historial(
            historial.history,
            identificador,
            semilla
        )

        modelo.save(
            SALIDA /
            f"modelo_{identificador}_{semilla}.keras"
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

            curvas[estrategia] = {
                "precision": precision,
                "recall": recall,
                "fpr": fpr,
                "tpr": tpr,
                "pr_auc": resultado["pr_auc"],
                "roc_auc": resultado["roc_auc"]
            }

        print("\nRESULTADOS DE VALIDACION")

        for metrica in [
            "pr_auc",
            "roc_auc",
            "precision",
            "recall",
            "f1",
            "f2"
        ]:

            print(
                f"{metrica}: "
                f"{resultado[metrica]:.6f}"
            )

        print(
            f"Epocas: "
            f"{resultado['epocas_ejecutadas']}"
        )

        print(
            f"Mejor epoca: "
            f"{resultado['mejor_epoca']}"
        )

        print(
            f"Tiempo: {tiempo:.2f} segundos"
        )

        pd.DataFrame(resultados).to_csv(
            SALIDA / "01_resultados_por_semilla.csv",
            index=False,
            encoding="utf-8-sig"
        )

        del modelo
        del historial
        del scores
        del callback_ap
        del early_stopping
        del x_balanceado, y_balanceado

        tf.keras.backend.clear_session()
        gc.collect()

# ============================================================
# 11. RESUMEN COMPARATIVO
# ============================================================

tabla = pd.DataFrame(resultados)

resumen = tabla.groupby(
    "balanceo",
    sort=False
).agg(
    repeticiones=("semilla", "count"),

    parametros=("parametros", "first"),

    pr_auc_media=("pr_auc", "mean"),
    pr_auc_desviacion=("pr_auc", "std"),

    roc_auc_media=("roc_auc", "mean"),
    roc_auc_desviacion=("roc_auc", "std"),

    accuracy_media=("accuracy", "mean"),
    precision_media=("precision", "mean"),
    recall_media=("recall", "mean"),

    f1_media=("f1", "mean"),
    f2_media=("f2", "mean"),

    epocas_media=("epocas_ejecutadas", "mean"),
    mejor_epoca_media=("mejor_epoca", "mean"),

    bce_train_media=(
        "bce_train_mejor_epoca", "mean"
    ),

    bce_val_media=(
        "bce_val_mejor_epoca", "mean"
    ),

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

# ============================================================
# 12. GRAFICOS COMPARATIVOS
# ============================================================

for metrica, titulo in [
    ("pr_auc_media", "Average Precision"),
    ("roc_auc_media", "ROC-AUC"),
    ("precision_media", "Precision"),
    ("recall_media", "Recall"),
    ("f1_media", "F1-score"),
    ("f2_media", "F2-score"),
    ("tiempo_medio", "Tiempo de entrenamiento (s)"),
    ("parametros", "Parametros del modelo"),
    ("bce_val_media", "Binary cross-entropy validacion")
]:

    plt.figure(figsize=(9, 5))

    plt.bar(
        resumen["balanceo"],
        resumen[metrica]
    )

    if metrica == "pr_auc_media":

        plt.axhline(
            y_val.mean(),
            linestyle="--",
            color="gray",
            label="Referencia por prevalencia"
        )

        plt.legend()

    plt.ylabel(titulo)
    plt.title(f"Comparacion: {titulo}")
    plt.tight_layout()

    plt.savefig(
        SALIDA / f"grafico_{metrica}.png",
        dpi=180
    )

    plt.close()

# ============================================================
# 13. CURVAS PRECISION-RECALL Y ROC
# ============================================================

plt.figure(figsize=(9, 6))

for nombre, datos in curvas.items():

    plt.plot(
        datos["recall"],
        datos["precision"],
        label=(
            f"{nombre} "
            f"(AP={datos['pr_auc']:.4f})"
        )
    )

plt.axhline(
    y_val.mean(),
    linestyle="--",
    color="gray",
    label="Referencia por prevalencia"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Comparacion Precision-Recall - Semilla 42")
plt.legend()
plt.tight_layout()

plt.savefig(
    SALIDA / "04_curvas_precision_recall.png",
    dpi=180
)

plt.close()

plt.figure(figsize=(9, 6))

for nombre, datos in curvas.items():

    plt.plot(
        datos["fpr"],
        datos["tpr"],
        label=(
            f"{nombre} "
            f"(AUC={datos['roc_auc']:.4f})"
        )
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

plt.xlabel("Tasa de falsos positivos")
plt.ylabel("Tasa de verdaderos positivos")
plt.title("Comparacion ROC - Semilla 42")
plt.legend()
plt.tight_layout()

plt.savefig(
    SALIDA / "05_curvas_roc.png",
    dpi=180
)

plt.close()

# ============================================================
# 14. CONFIGURACION EXPERIMENTAL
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
    "arquitecturas": ARQUITECTURAS,

    "detalle_arquitecturas": {
        "MLP_Profunda": "Dense 128-64-32 ReLU, L2=0.0001, Dropout=0.20"
    },

    "epocas_maximas": EPOCAS,
    "paciencia": PACIENCIA,
    "batch_size": BATCH_SIZE,

    "optimizador": "Adam",
    "learning_rate": LEARNING_RATE,
    "funcion_perdida": "binary_crossentropy",

    "balanceo": ["Ponderacion"] + ESTRATEGIAS,
    "referencia": str(ANTERIOR.relative_to(BASE)),
    "entrenamientos_nuevos": total_experimentos,
    "resultados_reutilizados": len(referencia),
    "pesos_clase_solo_referencia": pesos,

    "metrica_seleccion": "Average Precision",
    "early_stopping": "val_average_precision",
    "umbral_comparativo": UMBRAL,

    "particion": str(INDICES.relative_to(BASE)),

    "entrenamiento": len(train),
    "validacion": len(val),
    "prueba_reservada": len(test),

    "test_evaluado_en_este_experimento": False,

    "tensorflow": tf.__version__,

    "gpu_disponible": bool(
        tf.config.list_physical_devices("GPU")
    ),

    "hilos_intra_op": 8,
    "hilos_inter_op": 2,

    "experimentos": len(resultados),
    "tiempo_total_segundos": tiempo_total
}

(SALIDA / "06_configuracion.json").write_text(
    json.dumps(
        configuracion,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

# ============================================================
# 15. RESULTADOS FINALES
# ============================================================

assert len(resultados) == total_experimentos + len(referencia)
assert not tabla.duplicated(["balanceo", "semilla"]).any()
assert (resumen["repeticiones"] == 3).all()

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
    f"\nEntrenamientos nuevos: {total_experimentos}; resultados totales: {len(resultados)}"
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
