import pandas as pd
from pathlib import Path

# ============================================================
# APRENDIZAJE DE MÁQUINAS - FASE 2
# Diagnóstico previo a la depuración
# ============================================================

ARCHIVO = Path(
    "S3_dataset_media_hc_2025.csv"
)

print("=" * 75)
print("DIAGNÓSTICO PREVIO A LA DEPURACIÓN")
print("=" * 75)

df = pd.read_csv(
    ARCHIVO,
    sep=";",
    encoding="utf-8",
    low_memory=False
)

print(f"\nRegistros analizados: {len(df):,}")


# ============================================================
# 1. EDAD_ALU
# ============================================================

print("\n" + "=" * 75)
print("1. REVISIÓN DE EDAD_ALU")
print("=" * 75)

edad = pd.to_numeric(
    df["EDAD_ALU"],
    errors="coerce"
)

print(f"Valores no válidos: {edad.isna().sum():,}")

print("\nDistribución completa de edades:")
print(
    edad.value_counts(dropna=False)
    .sort_index()
    .to_string()
)

Q1 = edad.quantile(0.25)
Q3 = edad.quantile(0.75)
IQR = Q3 - Q1

limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR

outliers = (
    (edad < limite_inferior) |
    (edad > limite_superior)
)

print(f"\nQ1              : {Q1}")
print(f"Q3              : {Q3}")
print(f"IQR             : {IQR}")
print(f"Límite inferior : {limite_inferior}")
print(f"Límite superior : {limite_superior}")
print(f"Outliers         : {outliers.sum():,}")
print(f"Porcentaje       : {outliers.mean() * 100:.4f}%")


# ============================================================
# 2. SIT_FIN_R
# ============================================================

print("\n" + "=" * 75)
print("2. REVISIÓN DE SIT_FIN_R")
print("=" * 75)

situacion = (
    df["SIT_FIN_R"]
    .fillna("")
    .astype(str)
    .str.strip()
)

print(
    situacion
    .value_counts(dropna=False)
    .sort_index()
    .to_string()
)

print(
    f"\nRegistros sin situación final: "
    f"{situacion.eq('').sum():,}"
)


# ============================================================
# 3. GEN_ALU
# ============================================================

print("\n" + "=" * 75)
print("3. REVISIÓN DE GEN_ALU")
print("=" * 75)

print(
    df["GEN_ALU"]
    .value_counts(dropna=False)
    .sort_index()
    .to_string()
)


# ============================================================
# 4. MRUN REPETIDOS
# ============================================================

print("\n" + "=" * 75)
print("4. ANÁLISIS DE MRUN REPETIDOS")
print("=" * 75)

duplicados = df[
    df.duplicated(
        subset=["MRUN"],
        keep=False
    )
].copy()

print(
    f"Registros asociados a MRUN repetidos : "
    f"{len(duplicados):,}"
)

print(
    f"Cantidad de MRUN repetidos distintos : "
    f"{duplicados['MRUN'].nunique():,}"
)

frecuencia = (
    duplicados["MRUN"]
    .value_counts()
)

print("\nCantidad de registros por MRUN repetido:")

print(
    frecuencia
    .value_counts()
    .sort_index()
    .to_string()
)


# ============================================================
# 5. ¿SON FILAS EXACTAMENTE DUPLICADAS?
# ============================================================

print("\n" + "=" * 75)
print("5. DUPLICADOS EXACTOS")
print("=" * 75)

duplicados_exactos = df.duplicated(
    keep="first"
).sum()

print(
    f"Filas exactamente duplicadas: "
    f"{duplicados_exactos:,}"
)


# ============================================================
# 6. DIFERENCIAS ENTRE REGISTROS DEL MISMO MRUN
# ============================================================

print("\n" + "=" * 75)
print("6. VARIABLES QUE CAMBIAN EN MRUN REPETIDOS")
print("=" * 75)

columnas_revision = [
    "RBD",
    "COD_GRADO",
    "COD_JOR",
    "COD_REG_RBD",
    "COD_COM_RBD",
    "SIT_FIN_R"
]

for columna in columnas_revision:

    cambios = (
        duplicados
        .groupby("MRUN")[columna]
        .nunique(dropna=False)
        .gt(1)
        .sum()
    )

    print(
        f"{columna:15}: "
        f"{cambios:,} MRUN con valores diferentes"
    )


print("\n" + "=" * 75)
print("DIAGNÓSTICO FINALIZADO")
print("=" * 75)