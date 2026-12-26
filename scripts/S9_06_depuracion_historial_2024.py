
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos

ARCHIVO_2024 = (
    BASE / "20250212_Rendimiento_2024_20250131_WEB.csv"
)

ARCHIVO_2025 = (
    BASE / "S4_dataset_preparado_2025.csv"
)

SALIDA = BASE / "S9_06_resultados_depuracion_historial"
SALIDA.mkdir(exist_ok=True)

# 1. Cargar poblacion definitiva 2025

print("Cargando poblacion 2025...")

actual = pd.read_csv(
    ARCHIVO_2025,
    sep=";",
    encoding="utf-8-sig",
    usecols=[
        "MRUN",
        "FEC_NAC_ALU",
        "RETIRO"
    ],
    dtype=str,
    keep_default_na=False
)

for columna in actual.columns:
    actual[columna] = actual[columna].str.strip()

assert len(actual) == 772136
assert actual["MRUN"].is_unique

identificadores = set(actual["MRUN"])

# 2. Recuperar antecedentes historicos

columnas = [
    "AGNO",
    "MRUN",
    "FEC_NAC_ALU",
    "RBD",
    "COD_ENSE",
    "COD_GRADO",
    "PROM_GRAL",
    "ASISTENCIA",
    "SIT_FIN_R",
    "ESTADO_ESTAB"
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

# 3. Comprobar fechas de nacimiento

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

identidad_inconsistente = (
    fecha_2024.isna()
    | fecha_2025.isna()
    | fecha_2024.ne(fecha_2025)
)

mrun_inconsistentes = set(
    historico.loc[
        identidad_inconsistente,
        "MRUN"
    ]
)

historial_original = set(historico["MRUN"])

validado = historico.loc[
    ~historico["MRUN"].isin(
        mrun_inconsistentes
    )
].copy()

# 4. Conservar situaciones finales validas

validos = validado.loc[
    validado["SIT_FIN_R"].isin(
        ["P", "R", "Y"]
    )
].copy()

# 5. Diagnosticar registros multiples

grupos = validos.groupby("MRUN").agg(
    registros=("MRUN", "size"),
    situaciones=("SIT_FIN_R", "nunique"),
    establecimientos=("RBD", "nunique"),
    grados=("COD_GRADO", "nunique"),
    tipos_ensenanza=("COD_ENSE", "nunique"),
    promedios=("PROM_GRAL", "nunique"),
    asistencias=("ASISTENCIA", "nunique")
)

multiples = grupos.loc[
    grupos["registros"] > 1
]

conflictos = multiples.loc[
    multiples["situaciones"] > 1
]

# 6. Identificar registros no ambiguos

mrun_unicos = grupos.index[
    grupos["registros"] == 1
]

historial_unico = validos.loc[
    validos["MRUN"].isin(mrun_unicos)
].copy()

# 7. Resumen de depuracion

resumen = pd.DataFrame([
    (
        "Estudiantes poblacion 2025",
        len(actual)
    ),
    (
        "Estudiantes con historial original",
        len(historial_original)
    ),
    (
        "Estudiantes sin historial original",
        len(actual) - len(historial_original)
    ),
    (
        "Estudiantes con identidad inconsistente",
        len(mrun_inconsistentes)
    ),
    (
        "Estudiantes con historial validado",
        validado["MRUN"].nunique()
    ),
    (
        "Estudiantes sin situacion final valida",
        validado["MRUN"].nunique()
        - validos["MRUN"].nunique()
    ),
    (
        "Estudiantes con situacion final valida",
        len(grupos)
    ),
    (
        "Estudiantes con un registro valido",
        len(mrun_unicos)
    ),
    (
        "Estudiantes con multiples registros validos",
        len(multiples)
    ),
    (
        "Multiples con situaciones diferentes",
        len(conflictos)
    ),
    (
        "Multiples con establecimientos diferentes",
        (multiples["establecimientos"] > 1).sum()
    ),
    (
        "Multiples con grados diferentes",
        (multiples["grados"] > 1).sum()
    ),
    (
        "Multiples con tipos de ensenanza diferentes",
        (multiples["tipos_ensenanza"] > 1).sum()
    ),
    (
        "Multiples con promedios diferentes",
        (multiples["promedios"] > 1).sum()
    ),
    (
        "Multiples con asistencias diferentes",
        (multiples["asistencias"] > 1).sum()
    )
], columns=["indicador", "cantidad"])

resumen.to_csv(
    SALIDA / "01_resumen_depuracion.csv",
    index=False,
    encoding="utf-8-sig"
)

# 8. Revisar calidad de antecedentes numericos

historial_unico["PROM_NUM"] = pd.to_numeric(
    historial_unico["PROM_GRAL"].str.replace(
        ",", ".", regex=False
    ),
    errors="coerce"
)

historial_unico["ASIST_NUM"] = pd.to_numeric(
    historial_unico["ASISTENCIA"],
    errors="coerce"
)

historial_unico["PROM_CERO"] = (
    historial_unico["PROM_NUM"].eq(0)
)

historial_unico["ASIST_CERO"] = (
    historial_unico["ASIST_NUM"].eq(0)
)

historial_unico["PROM_FALTANTE"] = (
    historial_unico["PROM_NUM"].isna()
)

historial_unico["ASIST_FALTANTE"] = (
    historial_unico["ASIST_NUM"].isna()
)

calidad = historial_unico.groupby(
    "SIT_FIN_R"
).agg(
    registros=("MRUN", "size"),
    promedio_medio=("PROM_NUM", "mean"),
    asistencia_media=("ASIST_NUM", "mean"),
    promedio_cero=("PROM_CERO", "sum"),
    asistencia_cero=("ASIST_CERO", "sum"),
    promedio_faltante=("PROM_FALTANTE", "sum"),
    asistencia_faltante=("ASIST_FALTANTE", "sum")
)

calidad.to_csv(
    SALIDA / "02_calidad_antecedentes.csv",
    encoding="utf-8-sig"
)

# 9. Distribucion de tipos de ensenanza

ensenanza = historial_unico[
    "COD_ENSE"
].value_counts().sort_index()

ensenanza.to_csv(
    SALIDA / "03_tipos_ensenanza_2024.csv",
    encoding="utf-8-sig"
)

# 10. Cobertura utilizable segun retiro 2025

actual["HISTORIAL_UNICO_VALIDO"] = (
    actual["MRUN"].isin(mrun_unicos)
).astype(int)

cobertura = actual.groupby("RETIRO").agg(
    estudiantes=("MRUN", "size"),
    historial_unico_valido=(
        "HISTORIAL_UNICO_VALIDO", "sum"
    )
)

cobertura["porcentaje_cobertura"] = (
    cobertura["historial_unico_valido"]
    / cobertura["estudiantes"] * 100
)

cobertura.to_csv(
    SALIDA / "04_cobertura_segun_retiro.csv",
    encoding="utf-8-sig"
)

# 11. Mostrar resultados

print("\nRESUMEN DE DEPURACION")
print(resumen.to_string(index=False))

print("\nCALIDAD DE ANTECEDENTES")
print(calidad.to_string())

print("\nTIPOS DE ENSENANZA 2024")
print(ensenanza.to_string())

print("\nCOBERTURA SEGUN RETIRO 2025")
print(cobertura.to_string())

print(f"\nArchivos generados en: {SALIDA}")
print("ANALISIS FINALIZADO CORRECTAMENTE")
