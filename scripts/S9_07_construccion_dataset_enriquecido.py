
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos

ARCHIVO_2024 = (
    BASE / "20250212_Rendimiento_2024_20250131_WEB.csv"
)

ARCHIVO_2025 = (
    BASE / "S4_dataset_preparado_2025.csv"
)

SALIDA = BASE / "S9_07_resultados_dataset"
SALIDA.mkdir(exist_ok=True)

ARCHIVO_FINAL = (
    BASE / "S9_dataset_enriquecido_2025.csv"
)

VARIABLES_ORIGINALES = [
    "COD_REG_RBD",
    "COD_DEPE",
    "RURAL_RBD",
    "COD_GRADO",
    "COD_JOR",
    "GEN_ALU",
    "EDAD_ALU",
    "COD_REG_ALU"
]

VARIABLES_HISTORICAS = [
    "PROM_GRAL_2024",
    "ASISTENCIA_2024",
    "REPROBADO_2024",
    "RETIRO_2024",
    "CAMBIO_ESTABLECIMIENTO",
    "TIENE_HISTORIAL_2024"
]

# 1. Cargar poblacion definitiva 2025

print("Cargando poblacion 2025...")

actual = pd.read_csv(
    ARCHIVO_2025,
    sep=";",
    encoding="utf-8-sig",
    dtype=str,
    keep_default_na=False
)

for columna in actual.columns:
    actual[columna] = actual[columna].str.strip()

assert len(actual) == 772136
assert actual["MRUN"].is_unique
assert actual["MRUN"].ne("").all()

identificadores = set(actual["MRUN"])

# 2. Recuperar antecedentes 2024

columnas = [
    "AGNO",
    "MRUN",
    "FEC_NAC_ALU",
    "RBD",
    "PROM_GRAL",
    "ASISTENCIA",
    "SIT_FIN_R"
]

bloques = []

print("\nRecuperando antecedentes 2024...")

for numero, chunk in enumerate(
    pd.read_csv(
        ARCHIVO_2024,
        sep=";",
        encoding="utf-8-sig",
        usecols=columnas,
        dtype=str,
        keep_default_na=False,
        chunksize=100000
    ),
    start=1
):

    for columna in chunk.columns:
        chunk[columna] = chunk[columna].str.strip()

    seleccion = chunk.loc[
        chunk["MRUN"].isin(identificadores)
        & chunk["AGNO"].eq("2024")
    ].copy()

    if not seleccion.empty:
        bloques.append(seleccion)

    print(f"Bloque {numero:02d} procesado")

historico = pd.concat(
    bloques,
    ignore_index=True
)

# 3. Validar identidad

historico = historico.merge(
    actual[["MRUN", "FEC_NAC_ALU"]],
    on="MRUN",
    how="inner",
    suffixes=("_2024", "_2025"),
    validate="many_to_one"
)

fecha_2024 = pd.to_datetime(
    historico["FEC_NAC_ALU_2024"],
    format="%Y%m",
    errors="coerce"
)

fecha_2025 = pd.to_datetime(
    historico["FEC_NAC_ALU_2025"],
    format="%Y%m",
    errors="coerce"
)

inconsistentes = set(
    historico.loc[
        fecha_2024.isna()
        | fecha_2025.isna()
        | fecha_2024.ne(fecha_2025),
        "MRUN"
    ]
)

historico = historico.loc[
    ~historico["MRUN"].isin(inconsistentes)
].copy()

# 4. Seleccionar situaciones finales validas

historico = historico.loc[
    historico["SIT_FIN_R"].isin(
        ["P", "R", "Y"]
    )
].copy()

# 5. Excluir antecedentes ambiguos

frecuencia = historico["MRUN"].value_counts()

mrun_unicos = frecuencia.index[
    frecuencia.eq(1)
]

historico = historico.loc[
    historico["MRUN"].isin(mrun_unicos)
].copy()

assert historico["MRUN"].is_unique
assert len(historico) == 754418

# 6. Construir variables historicas

historico["PROM_GRAL_2024"] = pd.to_numeric(
    historico["PROM_GRAL"].str.replace(
        ",", ".", regex=False
    ),
    errors="coerce"
)

historico["ASISTENCIA_2024"] = pd.to_numeric(
    historico["ASISTENCIA"],
    errors="coerce"
)

historico["REPROBADO_2024"] = (
    historico["SIT_FIN_R"].eq("R")
).astype(int)

historico["RETIRO_2024"] = (
    historico["SIT_FIN_R"].eq("Y")
).astype(int)

historico["TIENE_HISTORIAL_2024"] = 1

# 7. Tratamiento de valores especiales

promedio_invalido = (
    ~historico["PROM_GRAL_2024"].between(1, 7)
)

asistencia_invalida = (
    ~historico["ASISTENCIA_2024"].between(0, 100)
)

historico.loc[
    promedio_invalido,
    "PROM_GRAL_2024"
] = np.nan

historico.loc[
    asistencia_invalida,
    "ASISTENCIA_2024"
] = np.nan

# Los resultados academicos de estudiantes
# retirados no representan necesariamente
# su rendimiento efectivo.

retirados_2024 = historico["RETIRO_2024"].eq(1)

historico.loc[
    retirados_2024,
    ["PROM_GRAL_2024", "ASISTENCIA_2024"]
] = np.nan

historico = historico.rename(
    columns={"RBD": "RBD_2024"}
)

# 8. Vincular poblacion 2025 con historial

columnas_historial = [
    "MRUN",
    "RBD_2024",
    "PROM_GRAL_2024",
    "ASISTENCIA_2024",
    "REPROBADO_2024",
    "RETIRO_2024",
    "TIENE_HISTORIAL_2024"
]

dataset = actual.merge(
    historico[columnas_historial],
    on="MRUN",
    how="left",
    validate="one_to_one",
    sort=False
)

dataset["TIENE_HISTORIAL_2024"] = (
    dataset["TIENE_HISTORIAL_2024"]
    .fillna(0)
    .astype(int)
)

# 9. Identificar cambio de establecimiento

rbd_2025 = pd.to_numeric(
    dataset["RBD"],
    errors="coerce"
)

rbd_2024 = pd.to_numeric(
    dataset["RBD_2024"],
    errors="coerce"
)

comparables = (
    dataset["TIENE_HISTORIAL_2024"].eq(1)
    & rbd_2025.notna()
    & rbd_2024.notna()
    & rbd_2025.gt(0)
    & rbd_2024.gt(0)
)

dataset["CAMBIO_ESTABLECIMIENTO"] = np.nan

dataset.loc[
    comparables,
    "CAMBIO_ESTABLECIMIENTO"
] = (
    rbd_2025[comparables]
    != rbd_2024[comparables]
).astype(int)

# 10. Preparar dataset final

columnas_finales = (
    VARIABLES_ORIGINALES
    + VARIABLES_HISTORICAS
    + ["RETIRO"]
)

final = dataset[columnas_finales].copy()

for columna in columnas_finales:
    final[columna] = pd.to_numeric(
        final[columna],
        errors="coerce"
    )

# 11. Validaciones finales

assert len(final) == 772136
assert len(final.columns) == 15
assert final["RETIRO"].notna().all()
assert set(final["RETIRO"].unique()) == {0, 1}
assert final["RETIRO"].sum() == 11706

assert (
    final["TIENE_HISTORIAL_2024"].sum()
    == 754418
)

assert dataset["MRUN"].equals(actual["MRUN"])

assert final["RETIRO"].equals(
    pd.to_numeric(actual["RETIRO"])
)

sin_historial = (
    final["TIENE_HISTORIAL_2024"].eq(0)
)

assert final.loc[
    sin_historial,
    [
        "PROM_GRAL_2024",
        "ASISTENCIA_2024",
        "REPROBADO_2024",
        "RETIRO_2024",
        "CAMBIO_ESTABLECIMIENTO"
    ]
].isna().all().all()

# 12. Guardar dataset enriquecido

final.to_csv(
    ARCHIVO_FINAL,
    sep=";",
    index=False,
    encoding="utf-8-sig"
)

# 13. Resumen general

resumen = pd.DataFrame([
    ("Total estudiantes", len(final)),
    ("Variables originales", 8),
    ("Variables historicas", 6),
    ("Variables predictivas", 14),
    ("Variables objetivo", 1),
    ("No retirados", final["RETIRO"].eq(0).sum()),
    ("Retirados", final["RETIRO"].eq(1).sum()),
    (
        "Con historial valido",
        final["TIENE_HISTORIAL_2024"].sum()
    ),
    (
        "Sin historial valido",
        sin_historial.sum()
    ),
    (
        "Reprobados 2024",
        final["REPROBADO_2024"].eq(1).sum()
    ),
    (
        "Retirados 2024",
        final["RETIRO_2024"].eq(1).sum()
    ),
    (
        "Cambio establecimiento",
        final["CAMBIO_ESTABLECIMIENTO"].eq(1).sum()
    )
], columns=["indicador", "cantidad"])

resumen.to_csv(
    SALIDA / "01_resumen_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)

# 14. Completitud de variables

completitud = pd.DataFrame({
    "variable": final.columns,
    "tipo_dato": final.dtypes.astype(str).values,
    "valores_validos": final.notna().sum().values,
    "valores_faltantes": final.isna().sum().values,
    "porcentaje_faltantes": (
        final.isna().mean().values * 100
    ),
    "valores_unicos": final.nunique().values
})

completitud.to_csv(
    SALIDA / "02_completitud_variables.csv",
    index=False,
    encoding="utf-8-sig"
)

# 15. Estadisticas de variables historicas

estadisticas = final[
    VARIABLES_HISTORICAS
].describe().T

estadisticas.to_csv(
    SALIDA / "03_estadisticas_historicas.csv",
    encoding="utf-8-sig"
)

# 16. Tasas de retiro por indicadores historicos

resultados = []

indicadores = [
    "REPROBADO_2024",
    "RETIRO_2024",
    "CAMBIO_ESTABLECIMIENTO",
    "TIENE_HISTORIAL_2024"
]

for variable in indicadores:

    temporal = final.groupby(
        variable,
        dropna=False
    )["RETIRO"].agg(
        estudiantes="size",
        retirados="sum",
        tasa_retiro="mean"
    ).reset_index()

    temporal = temporal.rename(
        columns={variable: "valor"}
    )

    temporal["variable"] = variable
    temporal["tasa_retiro"] *= 100

    resultados.append(temporal)

tasas = pd.concat(
    resultados,
    ignore_index=True
)

tasas = tasas[
    [
        "variable",
        "valor",
        "estudiantes",
        "retirados",
        "tasa_retiro"
    ]
]

tasas.to_csv(
    SALIDA / "04_tasas_retiro_historicas.csv",
    index=False,
    encoding="utf-8-sig"
)

# 17. Mostrar resultados

print("\nRESUMEN DATASET ENRIQUECIDO")
print(resumen.to_string(index=False))

print("\nCOMPLETITUD DE VARIABLES")
print(completitud.to_string(index=False))

print("\nESTADISTICAS HISTORICAS")
print(estadisticas.to_string())

print("\nTASAS DE RETIRO")
print(tasas.to_string(index=False))

print(f"\nDataset generado: {ARCHIVO_FINAL}")
print(f"Resultados guardados en: {SALIDA}")
print("\nPROCESO FINALIZADO CORRECTAMENTE")
