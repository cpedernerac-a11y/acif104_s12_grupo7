import pandas as pd
from pathlib import Path

# ============================================================
# APRENDIZAJE DE MÁQUINAS - FASE 2
# Preparación y depuración del conjunto de datos
# ============================================================

ARCHIVO_ENTRADA = Path(
    "20260210_Rendimiento_2025_20260202_WEB.csv"
)

ARCHIVO_SALIDA = Path(
    "S3_dataset_media_hc_2025.csv"
)

CHUNK_SIZE = 100_000

datos_filtrados = []

total_original = 0
total_seleccionado = 0

print("=" * 75)
print("PREPARACIÓN DEL CONJUNTO DE DATOS")
print("=" * 75)

# ============================================================
# 1. DELIMITACIÓN DE LA POBLACIÓN
# ============================================================

for numero, chunk in enumerate(
    pd.read_csv(
        ARCHIVO_ENTRADA,
        sep=";",
        encoding="utf-8",
        chunksize=CHUNK_SIZE,
        low_memory=False
    ),
    start=1
):

    total_original += len(chunk)

    # --------------------------------------------------------
    # Enseñanza Media Humanístico-Científica para jóvenes
    # Grados 1° a 4°
    # --------------------------------------------------------

    filtro = (
        (chunk["COD_ENSE2"] == 5)
        &
        (chunk["COD_ENSE"] == 310)
        &
        (chunk["COD_GRADO"].isin([1, 2, 3, 4]))
    )

    seleccion = chunk.loc[filtro].copy()

    total_seleccionado += len(seleccion)

    if not seleccion.empty:
        datos_filtrados.append(seleccion)

    print(
        f"Bloque {numero:02d} | "
        f"Originales: {total_original:,} | "
        f"Seleccionados: {total_seleccionado:,}"
    )


# ============================================================
# UNIR POBLACIÓN SELECCIONADA
# ============================================================

df = pd.concat(
    datos_filtrados,
    ignore_index=True
)

print("\n" + "=" * 75)
print("1. RESULTADO DE LA DELIMITACIÓN")
print("=" * 75)

print(f"Registros dataset original : {total_original:,}")
print(f"Registros población HC     : {len(df):,}")

porcentaje = (
    len(df) / total_original * 100
)

print(
    f"Porcentaje seleccionado    : "
    f"{porcentaje:.2f}%"
)


# ============================================================
# 2. COMPROBACIÓN DE LOS FILTROS
# ============================================================

print("\n" + "=" * 75)
print("2. COMPROBACIÓN DE LA POBLACIÓN")
print("=" * 75)

print("\nCOD_ENSE2:")
print(
    df["COD_ENSE2"]
    .value_counts(dropna=False)
    .sort_index()
)

print("\nCOD_ENSE:")
print(
    df["COD_ENSE"]
    .value_counts(dropna=False)
    .sort_index()
)

print("\nCOD_GRADO:")
print(
    df["COD_GRADO"]
    .value_counts(dropna=False)
    .sort_index()
)


# ============================================================
# 3. CALIDAD DENTRO DE LA POBLACIÓN SELECCIONADA
# ============================================================

print("\n" + "=" * 75)
print("3. CALIDAD DE LA POBLACIÓN SELECCIONADA")
print("=" * 75)

# ------------------------------------------------------------
# EDAD
# ------------------------------------------------------------

edad = pd.to_numeric(
    df["EDAD_ALU"],
    errors="coerce"
)

print("\nEDAD_ALU:")
print(edad.describe().to_string())

print(
    f"\nEDAD_ALU sin valor válido: "
    f"{edad.isna().sum():,}"
)


# ------------------------------------------------------------
# SITUACIÓN FINAL
# ------------------------------------------------------------

print("\nSIT_FIN_R:")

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
    f"\nSIT_FIN_R vacío: "
    f"{situacion.eq('').sum():,}"
)


# ------------------------------------------------------------
# GÉNERO
# ------------------------------------------------------------

print("\nGEN_ALU:")

print(
    df["GEN_ALU"]
    .value_counts(dropna=False)
    .sort_index()
    .to_string()
)


# ------------------------------------------------------------
# DUPLICIDAD POR MRUN
# ------------------------------------------------------------

mrun = (
    df["MRUN"]
    .astype("string")
    .str.strip()
)

print("\nMRUN:")

print(
    f"Registros con MRUN        : "
    f"{mrun.notna().sum():,}"
)

print(
    f"MRUN únicos               : "
    f"{mrun.nunique():,}"
)

print(
    f"Registros repetidos MRUN  : "
    f"{mrun.duplicated().sum():,}"
)

frecuencia = mrun.value_counts()

print(
    f"MRUN con más de 1 registro: "
    f"{(frecuencia > 1).sum():,}"
)


# ============================================================
# 4. GUARDAR DATASET DELIMITADO
# ============================================================

df.to_csv(
    ARCHIVO_SALIDA,
    sep=";",
    index=False,
    encoding="utf-8"
)

print("\n" + "=" * 75)
print("DATASET DELIMITADO GUARDADO")
print("=" * 75)

print(f"Archivo: {ARCHIVO_SALIDA}")
print(f"Registros: {len(df):,}")

print("\nPROCESO FINALIZADO")