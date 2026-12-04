import pandas as pd
from pathlib import Path
from collections import Counter

# ============================================================
# APRENDIZAJE DE MÁQUINAS - FASE 2
# Evaluación de calidad del dataset original
# ============================================================

ARCHIVO = Path(
    "20260210_Rendimiento_2025_20260202_WEB.csv"
)

CHUNK_SIZE = 100_000

# ------------------------------------------------------------
# Variables categóricas utilizadas para revisar consistencia
# ------------------------------------------------------------

COLUMNAS_CATEGORICAS = [
    "COD_ENSE",
    "COD_ENSE2",
    "COD_GRADO",
    "COD_JOR",
    "GEN_ALU",
    "COD_DEPE",
    "RURAL_RBD",
    "SIT_FIN_R"
]

# ============================================================
# ACUMULADORES
# ============================================================

total_registros = 0

# Completitud
nulos = Counter()
valores_vacios = Counter()

# Consistencia
categorias = {
    columna: Counter()
    for columna in COLUMNAS_CATEGORICAS
}

# Outliers
edades = []

# Duplicidad
mruns = []

print("=" * 75)
print("EVALUACIÓN DE CALIDAD DEL DATASET ORIGINAL")
print("=" * 75)

# ============================================================
# LECTURA DEL DATASET ORIGINAL
# ============================================================

for numero, chunk in enumerate(
    pd.read_csv(
        ARCHIVO,
        sep=";",
        encoding="utf-8",
        chunksize=CHUNK_SIZE,
        low_memory=False
    ),
    start=1
):

    total_registros += len(chunk)

    # ========================================================
    # 1. COMPLETITUD
    # ========================================================

    for columna in chunk.columns:

        # Valores nulos reconocidos por pandas
        nulos[columna] += chunk[columna].isna().sum()

        # Detectar también cadenas vacías
        if (
            pd.api.types.is_object_dtype(chunk[columna])
            or pd.api.types.is_string_dtype(chunk[columna])
        ):
            vacios = (
                chunk[columna]
                .fillna("")
                .astype(str)
                .str.strip()
                .eq("")
                .sum()
            )

            valores_vacios[columna] += vacios

    # ========================================================
    # 2. CONSISTENCIA DE VARIABLES CATEGÓRICAS
    # ========================================================

    for columna in COLUMNAS_CATEGORICAS:

        valores = (
            chunk[columna]
            .fillna("NULO")
            .astype(str)
            .str.strip()
        )

        categorias[columna].update(valores)

    # ========================================================
    # 3. EDAD PARA REVISIÓN DE OUTLIERS
    # ========================================================

    edad = pd.to_numeric(
        chunk["EDAD_ALU"],
        errors="coerce"
    )

    edades.extend(
        edad.dropna().tolist()
    )

    # ========================================================
    # 4. MRUN PARA REVISIÓN DE DUPLICIDAD
    # ========================================================

    mruns.extend(
        chunk["MRUN"]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )

    print(
        f"Bloque {numero:02d} | "
        f"Procesados: {total_registros:,}"
    )


# ============================================================
# RESULTADOS
# ============================================================

# ============================================================
# 1. COMPLETITUD
# ============================================================

print("\n" + "=" * 75)
print("1. COMPLETITUD")
print("=" * 75)

for columna in nulos:

    faltantes = max(
        nulos[columna],
        valores_vacios[columna]
    )

    porcentaje = (
        faltantes / total_registros * 100
    )

    if faltantes > 0:

        print(
            f"{columna:25} "
            f"{faltantes:>12,} "
            f"{porcentaje:>8.2f}%"
        )


# ============================================================
# 2. CONSISTENCIA
# ============================================================

print("\n" + "=" * 75)
print("2. CONSISTENCIA - VALORES OBSERVADOS")
print("=" * 75)

for columna, contador in categorias.items():

    print(f"\n{columna}")

    for valor, cantidad in sorted(
        contador.items(),
        key=lambda x: str(x[0])
    ):

        print(
            f"  {repr(valor):15} "
            f"{cantidad:>12,}"
        )


# ============================================================
# 3. OUTLIERS - EDAD_ALU
# ============================================================

print("\n" + "=" * 75)
print("3. OUTLIERS - EDAD_ALU")
print("=" * 75)

edad = pd.Series(
    edades,
    dtype="float64"
)

print(
    edad.describe().to_string()
)

Q1 = edad.quantile(0.25)
Q3 = edad.quantile(0.75)

IQR = Q3 - Q1

limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR

outliers = edad[
    (edad < limite_inferior)
    |
    (edad > limite_superior)
]

print(f"\nQ1              : {Q1}")
print(f"Q3              : {Q3}")
print(f"IQR             : {IQR}")
print(f"Límite inferior : {limite_inferior}")
print(f"Límite superior : {limite_superior}")

print(
    f"\nCantidad outliers: "
    f"{len(outliers):,}"
)

print(
    f"Porcentaje       : "
    f"{len(outliers) / len(edad) * 100:.2f}%"
)

print(
    "\nEdades detectadas como outliers:"
)

print(
    outliers
    .value_counts()
    .sort_index()
    .to_string()
)


# ============================================================
# 4. REVISIÓN DE DUPLICIDAD - MRUN
# ============================================================

print("\n" + "=" * 75)
print("4. REVISIÓN DE DUPLICIDAD - MRUN")
print("=" * 75)

mrun = pd.Series(
    mruns,
    dtype="string"
)

estudiantes_unicos = mrun.nunique()

registros_repetidos = (
    mrun.duplicated().sum()
)

frecuencia_mrun = (
    mrun.value_counts()
)

estudiantes_multiples = (
    frecuencia_mrun > 1
).sum()

print(
    f"Registros con MRUN        : "
    f"{len(mrun):,}"
)

print(
    f"MRUN únicos               : "
    f"{estudiantes_unicos:,}"
)

print(
    f"Registros repetidos MRUN  : "
    f"{registros_repetidos:,}"
)

print(
    f"MRUN con más de 1 registro: "
    f"{estudiantes_multiples:,}"
)


# ============================================================
# RESUMEN
# ============================================================

print("\n" + "=" * 75)
print(
    f"TOTAL DE REGISTROS ANALIZADOS: "
    f"{total_registros:,}"
)
print("=" * 75)

print("\nANÁLISIS FINALIZADO")