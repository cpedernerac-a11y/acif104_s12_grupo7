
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
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve
)

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos

DATASET = BASE / "S9_dataset_enriquecido_2025.csv"

ORIGINAL = BASE / "S4_dataset_preparado_2025.csv"

INDICES = (
    BASE / "S4_02_resultados"
    / "indices_particion.npz"
)

SALIDA = BASE / "S9_08_resultados_comparacion"
SALIDA.mkdir(exist_ok=True)

SEMILLAS = [42, 123, 2026]

CATEGORICAS = [
    "COD_GRADO",
    "GEN_ALU",
    "COD_DEPE",
    "RURAL_RBD",
    "COD_JOR",
    "COD_REG_RBD",
    "COD_REG_ALU"
]

ORIGINALES = CATEGORICAS + ["EDAD_ALU"]

HISTORICAS = [
    "PROM_GRAL_2024",
    "ASISTENCIA_2024",
    "REPROBADO_2024",
    "RETIRO_2024",
    "TIENE_HISTORIAL_2024"
]

ESCENARIOS = {
    "A_Original": ORIGINALES,
    "B_Historico": ORIGINALES + HISTORICAS,
    "C_Historico_ampliado": (
        ORIGINALES + HISTORICAS
        + ["CAMBIO_ESTABLECIMIENTO"]
    )
}

# 1. Cargar datasets

print("Cargando datasets...", flush=True)

df = pd.read_csv(
    DATASET,
    sep=";",
    encoding="utf-8-sig",
    low_memory=False
)

original = pd.read_csv(
    ORIGINAL,
    sep=";",
    encoding="utf-8-sig",
    usecols=ORIGINALES + ["RETIRO"],
    low_memory=False
)

assert len(df) == 772136
assert len(original) == len(df)
assert df["RETIRO"].sum() == 11706
assert set(df["RETIRO"].unique()) == {0, 1}

# 2. Validar correspondencia entre datasets

for columna in ORIGINALES + ["RETIRO"]:

    a = pd.to_numeric(
        df[columna],
        errors="coerce"
    ).to_numpy(dtype=float)

    b = pd.to_numeric(
        original[columna],
        errors="coerce"
    ).to_numpy(dtype=float)

    assert np.array_equal(
        a, b, equal_nan=True
    ), f"Diferencias en columna {columna}"

print(
    "Correspondencia entre datasets validada.",
    flush=True
)

del original
gc.collect()

# 3. Recuperar particiones anteriores

with np.load(INDICES) as indices:
    train = indices["train"].copy()
    val = indices["val"].copy()
    test = indices["test"].copy()

juntos = np.concatenate(
    [train, val, test]
)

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

print("\nPARTICIONES")
print(f"Entrenamiento: {len(train):,}")
print(f"Validacion: {len(val):,}")
print(f"Prueba reservada: {len(test):,}")

print(
    f"Retirados entrenamiento: {y_train.sum():,}"
)

print(
    f"Retirados validacion: {y_val.sum():,}"
)

pesos = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# 4. Preparar variables categoricas

for columna in CATEGORICAS:
    df[columna] = (
        df[columna]
        .astype("string")
        .fillna("SIN_DATO")
        .astype(str)
    )

# 5. Construir preprocesador

def construir_preprocesador(variables):

    categoricas = [
        c for c in variables
        if c in CATEGORICAS
    ]

    numericas = [
        c for c in variables
        if c in [
            "EDAD_ALU",
            "PROM_GRAL_2024",
            "ASISTENCIA_2024"
        ]
    ]

    binarias = [
        c for c in variables
        if c not in categoricas
        and c not in numericas
    ]

    transformadores = []

    if categoricas:

        transformadores.append((
            "categoricas",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float32
            ),
            categoricas
        ))

    if numericas:

        transformadores.append((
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
            numericas
        ))

    if binarias:

        transformadores.append((
            "binarias",
            SimpleImputer(
                strategy="constant",
                fill_value=-1
            ),
            binarias
        ))

    return ColumnTransformer(
        transformadores,
        remainder="drop"
    )

# 6. Entrenar escenarios

resultados = []
curvas = {}

for escenario, variables in ESCENARIOS.items():

    print(
        f"\n{'=' * 60}\n"
        f"ESCENARIO: {escenario}\n"
        f"Variables: {len(variables)}\n"
        f"{'=' * 60}",
        flush=True
    )

    preprocesador = construir_preprocesador(
        variables
    )

    # Ajustar exclusivamente con entrenamiento

    x_train = preprocesador.fit_transform(
        df.iloc[train][variables]
    ).astype(np.float32)

    x_val = preprocesador.transform(
        df.iloc[val][variables]
    ).astype(np.float32)

    print(
        f"Caracteristicas transformadas: "
        f"{x_train.shape[1]}",
        flush=True
    )

    for semilla in SEMILLAS:

        print(
            f"\nEntrenando semilla {semilla}...",
            flush=True
        )

        inicio = time.perf_counter()

        modelo = HistGradientBoostingClassifier(
            max_iter=100,
            random_state=semilla
        )

        modelo.fit(
            x_train,
            y_train,
            sample_weight=pesos
        )

        tiempo = time.perf_counter() - inicio

        probabilidades = modelo.predict_proba(
            x_val
        )[:, 1]

        pr_auc = average_precision_score(
            y_val,
            probabilidades
        )

        roc_auc = roc_auc_score(
            y_val,
            probabilidades
        )

        resultados.append({
            "escenario": escenario,
            "semilla": semilla,
            "variables_originales": len(variables),
            "caracteristicas_transformadas":
                x_train.shape[1],
            "pr_auc_val": pr_auc,
            "roc_auc_val": roc_auc,
            "iteraciones": modelo.n_iter_,
            "tiempo_entrenamiento_segundos": tiempo
        })

        print(
            f"PR-AUC: {pr_auc:.6f}\n"
            f"ROC-AUC: {roc_auc:.6f}\n"
            f"Iteraciones: {modelo.n_iter_}\n"
            f"Tiempo: {tiempo:.2f} segundos",
            flush=True
        )

        if semilla == 42:

            precision, recall, _ = (
                precision_recall_curve(
                    y_val,
                    probabilidades
                )
            )

            curvas[escenario] = (
                recall,
                precision,
                pr_auc
            )

        pd.DataFrame(resultados).to_csv(
            SALIDA / "01_resultados_por_semilla.csv",
            index=False,
            encoding="utf-8-sig"
        )

        del modelo, probabilidades
        gc.collect()

    del x_train, x_val, preprocesador
    gc.collect()

# 7. Resumen comparativo

tabla = pd.DataFrame(resultados)

resumen = tabla.groupby(
    "escenario",
    sort=False
).agg(
    repeticiones=("semilla", "count"),
    pr_auc_media=("pr_auc_val", "mean"),
    pr_auc_desviacion=("pr_auc_val", "std"),
    roc_auc_media=("roc_auc_val", "mean"),
    roc_auc_desviacion=("roc_auc_val", "std"),
    tiempo_medio=(
        "tiempo_entrenamiento_segundos",
        "mean"
    )
).reset_index()

referencia = resumen.loc[
    resumen["escenario"].eq("A_Original"),
    "pr_auc_media"
].iloc[0]

resumen["mejora_absoluta_pr_auc"] = (
    resumen["pr_auc_media"] - referencia
)

resumen["mejora_relativa_porcentaje"] = (
    resumen["mejora_absoluta_pr_auc"]
    / referencia * 100
)

resumen.to_csv(
    SALIDA / "02_resumen_comparacion.csv",
    index=False,
    encoding="utf-8-sig"
)

# 8. Grafico comparativo PR-AUC

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    resumen["escenario"],
    resumen["pr_auc_media"],
    yerr=resumen["pr_auc_desviacion"].fillna(0),
    capsize=5
)

ax.axhline(
    y_val.mean(),
    linestyle="--",
    color="gray",
    label="Referencia por prevalencia"
)

ax.set_title(
    "Comparacion de variables mediante HGB"
)

ax.set_ylabel("Average Precision en validacion")
ax.set_xlabel("Escenario")
ax.legend()

fig.tight_layout()

fig.savefig(
    SALIDA / "03_comparacion_pr_auc.png",
    dpi=180
)

plt.close(fig)

# 9. Grafico comparativo ROC-AUC

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    resumen["escenario"],
    resumen["roc_auc_media"],
    yerr=resumen["roc_auc_desviacion"].fillna(0),
    capsize=5
)

ax.set_ylim(0, 1)

ax.set_title(
    "Comparacion ROC-AUC por escenario"
)

ax.set_ylabel("ROC-AUC en validacion")
ax.set_xlabel("Escenario")

fig.tight_layout()

fig.savefig(
    SALIDA / "04_comparacion_roc_auc.png",
    dpi=180
)

plt.close(fig)

# 10. Curvas Precision-Recall

fig, ax = plt.subplots(figsize=(9, 6))

for escenario, datos in curvas.items():

    recall, precision, ap = datos

    ax.plot(
        recall,
        precision,
        label=f"{escenario} (AP={ap:.4f})"
    )

ax.axhline(
    y_val.mean(),
    linestyle="--",
    color="gray",
    label="Referencia por prevalencia"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Curvas Precision-Recall: semilla 42")
ax.legend()

fig.tight_layout()

fig.savefig(
    SALIDA / "05_curvas_precision_recall.png",
    dpi=180
)

plt.close(fig)

# 11. Registrar configuracion experimental

configuracion = {
    "dataset": DATASET.name,
    "modelo": "HistGradientBoostingClassifier",
    "max_iter": 100,
    "semillas": SEMILLAS,
    "escenarios": ESCENARIOS,
    "balanceo": "Ponderacion de clases",
    "particion": str(INDICES.relative_to(BASE)),
    "entrenamiento": len(train),
    "validacion": len(val),
    "prueba_reservada": len(test),
    "test_evaluado_en_este_experimento": False,
    "imputacion_numerica": "Mediana de train",
    "indicadores_faltantes_numericos": True,
    "imputacion_binaria": -1,
    "metrica_principal": "Average Precision",
    "metrica_secundaria": "ROC-AUC",
    "escenario_C": "Experimental, sujeto a validacion temporal"
}

(SALIDA / "06_configuracion.json").write_text(
    json.dumps(
        configuracion,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

# 12. Mostrar resultados finales

print("\nRESUMEN COMPARATIVO FINAL")

print(
    resumen.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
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
