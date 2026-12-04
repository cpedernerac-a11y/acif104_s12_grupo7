import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# APRENDIZAJE DE MÁQUINAS - FASE 2
# Análisis exploratorio de datos
# ============================================================

ARCHIVO = Path(
    "S3_dataset_objetivo_2025.csv"
)

CARPETA_GRAFICOS = Path(
    "graficos_s3"
)

CARPETA_GRAFICOS.mkdir(
    exist_ok=True
)

df = pd.read_csv(
    ARCHIVO,
    sep=";",
    encoding="utf-8",
    low_memory=False
)

print("=" * 75)
print("ANÁLISIS EXPLORATORIO DE DATOS")
print("=" * 75)

print(f"\nRegistros analizados: {len(df):,}")


# ============================================================
# 1. ESTADÍSTICAS DESCRIPTIVAS
# ============================================================

print("\n" + "=" * 75)
print("1. ESTADÍSTICAS DESCRIPTIVAS")
print("=" * 75)

edad = pd.to_numeric(
    df["EDAD_ALU"],
    errors="coerce"
)

print("\nEDAD_ALU:")
print(
    edad.describe().to_string()
)

variables_categoricas = [
    "COD_GRADO",
    "GEN_ALU",
    "COD_DEPE",
    "RURAL_RBD",
    "COD_JOR",
    "COD_REG_RBD",
    "COD_REG_ALU"
]

for columna in variables_categoricas:

    print(f"\n{columna}:")

    print(
        df[columna]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )


# ============================================================
# 2. DISTRIBUCIÓN DE LA VARIABLE OBJETIVO
# ============================================================

print("\n" + "=" * 75)
print("2. DISTRIBUCIÓN DE RETIRO")
print("=" * 75)

distribucion = (
    df["RETIRO"]
    .value_counts()
    .sort_index()
)

porcentajes = (
    df["RETIRO"]
    .value_counts(normalize=True)
    .sort_index()
    * 100
)

for clase in distribucion.index:

    nombre = (
        "No retiro"
        if clase == 0
        else "Retiro"
    )

    print(
        f"{nombre:12}: "
        f"{distribucion[clase]:,} "
        f"({porcentajes[clase]:.2f}%)"
    )


# ============================================================
# GRÁFICO 1 - VARIABLE OBJETIVO
# ============================================================

plt.figure(figsize=(7, 5))

plt.bar(
    ["No retiro", "Retiro"],
    [
        distribucion.get(0, 0),
        distribucion.get(1, 0)
    ]
)

plt.title(
    "Distribución de la variable objetivo"
)

plt.ylabel(
    "Cantidad de estudiantes"
)

plt.tight_layout()

plt.savefig(
    CARPETA_GRAFICOS /
    "01_distribucion_retiro.png",
    dpi=300
)

plt.close()


# ============================================================
# 3. TASA DE RETIRO POR VARIABLES CATEGÓRICAS
# ============================================================

print("\n" + "=" * 75)
print("3. TASA DE RETIRO POR VARIABLE")
print("=" * 75)

variables_analisis = [
    "COD_GRADO",
    "GEN_ALU",
    "COD_DEPE",
    "RURAL_RBD",
    "COD_JOR",
    "COD_REG_RBD",
    "COD_REG_ALU"
]

for columna in variables_analisis:

    resumen = (
        df.groupby(columna)["RETIRO"]
        .agg(
            estudiantes="count",
            retiros="sum",
            tasa_retiro="mean"
        )
        .reset_index()
    )

    resumen["tasa_retiro"] *= 100

    print(
        f"\n--- {columna} ---"
    )

    print(
        resumen.to_string(
            index=False,
            formatters={
                "tasa_retiro":
                lambda x: f"{x:.2f}%"
            }
        )
    )


# ============================================================
# 4. TASA DE RETIRO SEGÚN EDAD
# ============================================================

print("\n" + "=" * 75)
print("4. TASA DE RETIRO SEGÚN EDAD")
print("=" * 75)

df["EDAD_NUM"] = pd.to_numeric(
    df["EDAD_ALU"],
    errors="coerce"
)

retiro_edad = (
    df.groupby("EDAD_NUM")["RETIRO"]
    .agg(
        estudiantes="count",
        retiros="sum",
        tasa_retiro="mean"
    )
    .reset_index()
)

retiro_edad["tasa_retiro"] *= 100

print(
    retiro_edad.to_string(
        index=False,
        formatters={
            "tasa_retiro":
            lambda x: f"{x:.2f}%"
        }
    )
)


# ============================================================
# GRÁFICO 2 - TASA DE RETIRO POR GRADO
# ============================================================

retiro_grado = (
    df.groupby("COD_GRADO")["RETIRO"]
    .mean()
    * 100
)

plt.figure(figsize=(7, 5))

retiro_grado.plot(
    kind="bar"
)

plt.title(
    "Tasa de retiro según grado"
)

plt.xlabel(
    "Grado"
)

plt.ylabel(
    "Tasa de retiro (%)"
)

plt.xticks(
    rotation=0
)

plt.tight_layout()

plt.savefig(
    CARPETA_GRAFICOS /
    "02_retiro_grado.png",
    dpi=300
)

plt.close()


# ============================================================
# GRÁFICO 3 - TASA DE RETIRO SEGÚN EDAD
# ============================================================

# Para evitar que edades extremadamente poco frecuentes
# distorsionen la visualización, se muestran edades de 13 a 20.

grafico_edad = retiro_edad[
    retiro_edad["EDAD_NUM"].between(
        13,
        20
    )
]

plt.figure(figsize=(8, 5))

plt.plot(
    grafico_edad["EDAD_NUM"],
    grafico_edad["tasa_retiro"],
    marker="o"
)

plt.title(
    "Tasa de retiro según edad"
)

plt.xlabel(
    "Edad"
)

plt.ylabel(
    "Tasa de retiro (%)"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    CARPETA_GRAFICOS /
    "03_retiro_edad.png",
    dpi=300
)

plt.close()


print("\n" + "=" * 75)
print("GRÁFICOS GENERADOS")
print("=" * 75)

print(
    "01_distribucion_retiro.png"
)

print(
    "02_retiro_grado.png"
)

print(
    "03_retiro_edad.png"
)

print("\nANÁLISIS FINALIZADO")