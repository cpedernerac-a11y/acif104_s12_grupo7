import pandas as pd
from pathlib import Path

# ============================================================
# APRENDIZAJE DE MÁQUINAS - FASE 2
# Depuración de la variable objetivo
# ============================================================

ARCHIVO_ENTRADA = Path(
    "S3_dataset_media_hc_2025.csv"
)

ARCHIVO_SALIDA = Path(
    "S3_dataset_objetivo_2025.csv"
)

print("=" * 75)
print("DEPURACIÓN DE LA VARIABLE OBJETIVO")
print("=" * 75)

df = pd.read_csv(
    ARCHIVO_ENTRADA,
    sep=";",
    encoding="utf-8",
    low_memory=False
)

print(f"\nRegistros iniciales: {len(df):,}")

# ============================================================
# 1. NORMALIZAR SIT_FIN_R
# ============================================================

df["SIT_FIN_R"] = (
    df["SIT_FIN_R"]
    .fillna("")
    .astype(str)
    .str.strip()
)

print("\nSituación final antes de depurar:")

print(
    df["SIT_FIN_R"]
    .value_counts(dropna=False)
    .sort_index()
    .to_string()
)

# ============================================================
# 2. CONSERVAR SITUACIONES ÚTILES PARA EL OBJETIVO
# ============================================================

df_modelo = df[
    df["SIT_FIN_R"].isin(["P", "R", "Y"])
].copy()

eliminados = len(df) - len(df_modelo)

print("\n" + "=" * 75)
print("RESULTADO DE LA DEPURACIÓN")
print("=" * 75)

print(f"Registros iniciales : {len(df):,}")
print(f"Registros excluidos : {eliminados:,}")
print(f"Registros restantes : {len(df_modelo):,}")

# ============================================================
# 3. CREAR VARIABLE OBJETIVO
# ============================================================

df_modelo["RETIRO"] = (
    df_modelo["SIT_FIN_R"] == "Y"
).astype(int)

print("\nVariable objetivo RETIRO:")

print(
    df_modelo["RETIRO"]
    .value_counts()
    .sort_index()
    .to_string()
)

# ============================================================
# 4. COMPROBAR MRUN DESPUÉS DE LA DEPURACIÓN
# ============================================================

print("\n" + "=" * 75)
print("REVISIÓN DE MRUN")
print("=" * 75)

mrun = (
    df_modelo["MRUN"]
    .astype("string")
    .str.strip()
)

print(f"Registros             : {len(df_modelo):,}")
print(f"MRUN únicos           : {mrun.nunique():,}")
print(
    f"Registros repetidos   : "
    f"{mrun.duplicated().sum():,}"
)

frecuencia = mrun.value_counts()

print(
    f"MRUN con más de 1 fila: "
    f"{(frecuencia > 1).sum():,}"
)

# ============================================================
# 5. SITUACIÓN FINAL DE LOS MRUN REPETIDOS
# ============================================================

repetidos = df_modelo[
    df_modelo.duplicated(
        subset=["MRUN"],
        keep=False
    )
].copy()

if len(repetidos) > 0:

    situaciones_por_mrun = (
        repetidos
        .groupby("MRUN")["SIT_FIN_R"]
        .nunique()
    )

    print(
        "\nMRUN repetidos con más de una "
        "situación final:"
    )

    print(
        f"{(situaciones_por_mrun > 1).sum():,}"
    )

# ============================================================
# 6. CONSERVAR UNA OBSERVACIÓN POR ESTUDIANTE
# ============================================================

registros_antes = len(df_modelo)

df_modelo = (
    df_modelo
    .drop_duplicates(
        subset=["MRUN"],
        keep="first"
    )
    .copy()
)

eliminados_mrun = (
    registros_antes - len(df_modelo)
)

print("\n" + "=" * 75)
print("DEPURACIÓN FINAL POR MRUN")
print("=" * 75)

print(
    f"Registros antes       : "
    f"{registros_antes:,}"
)

print(
    f"Registros eliminados  : "
    f"{eliminados_mrun:,}"
)

print(
    f"Estudiantes finales   : "
    f"{len(df_modelo):,}"
)

print(
    f"MRUN únicos finales   : "
    f"{df_modelo['MRUN'].nunique():,}"
)

print("\nVariable objetivo final:")

print(
    df_modelo["RETIRO"]
    .value_counts()
    .sort_index()
    .to_string()
)

# ============================================================
# 6. GUARDAR RESULTADO
# ============================================================

df_modelo.to_csv(
    ARCHIVO_SALIDA,
    sep=";",
    index=False,
    encoding="utf-8"
)

print("\n" + "=" * 75)
print("ARCHIVO GUARDADO")
print("=" * 75)

print(f"Archivo   : {ARCHIVO_SALIDA}")
print(f"Registros : {len(df_modelo):,}")

print("\nPROCESO FINALIZADO")