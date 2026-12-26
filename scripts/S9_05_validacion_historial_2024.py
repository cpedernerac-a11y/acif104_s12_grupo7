
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos

ARCHIVO_2024 = (
    BASE / "20250212_Rendimiento_2024_20250131_WEB.csv"
)

ARCHIVO_2025 = (
    BASE / "S4_dataset_preparado_2025.csv"
)

SALIDA = BASE / "S9_05_resultados_historial"
SALIDA.mkdir(exist_ok=True)

COLUMNAS_2024 = [
    "AGNO",
    "MRUN",
    "RBD",
    "COD_ENSE",
    "COD_GRADO",
    "GEN_ALU",
    "FEC_NAC_ALU",
    "EDAD_ALU",
    "PROM_GRAL",
    "ASISTENCIA",
    "SIT_FIN_R",
    "ESTADO_ESTAB"
]

COLUMNAS_2025 = [
    "MRUN",
    "FEC_NAC_ALU",
    "GEN_ALU",
    "COD_GRADO",
    "RETIRO"
]

# 1. Cargar población definitiva 2025

print("Cargando poblacion 2025...")

actual = pd.read_csv(
    ARCHIVO_2025,
    sep=";",
    encoding="utf-8-sig",
    usecols=COLUMNAS_2025,
    dtype=str,
    keep_default_na=False
)

for columna in actual.columns:
    actual[columna] = actual[columna].str.strip()

assert len(actual) == 772136
assert actual["MRUN"].is_unique
assert actual["MRUN"].ne("").all()

identificadores = set(actual["MRUN"])

# 2. Buscar antecedentes en 2024

print("\nBuscando antecedentes historicos...")

bloques = []
total_2024 = 0
total_coincidentes = 0

for numero, chunk in enumerate(
    pd.read_csv(
        ARCHIVO_2024,
        sep=";",
        encoding="utf-8-sig",
        usecols=COLUMNAS_2024,
        dtype=str,
        keep_default_na=False,
        chunksize=100000
    ),
    start=1
):

    total_2024 += len(chunk)

    for columna in chunk.columns:
        chunk[columna] = chunk[columna].str.strip()

    seleccion = chunk.loc[
        chunk["MRUN"].isin(identificadores)
        & chunk["AGNO"].eq("2024")
    ].copy()

    total_coincidentes += len(seleccion)

    if not seleccion.empty:
        bloques.append(seleccion)

    print(
        f"Bloque {numero:02d} | "
        f"Procesados: {total_2024:,} | "
        f"Coincidencias: {total_coincidentes:,}"
    )

if not bloques:
    raise ValueError(
        "No se encontraron coincidencias entre ambos años."
    )

historico = pd.concat(
    bloques,
    ignore_index=True
)

# 3. Validar cobertura histórica

frecuencia = historico["MRUN"].value_counts()

con_historial = actual["MRUN"].isin(
    frecuencia.index
)

resumen = pd.DataFrame([{
    "registros_originales_2024": total_2024,
    "estudiantes_2025": len(actual),
    "registros_historicos_encontrados":
        len(historico),
    "estudiantes_con_historial":
        con_historial.sum(),
    "estudiantes_sin_historial":
        (~con_historial).sum(),
    "porcentaje_cobertura":
        con_historial.mean() * 100,
    "estudiantes_con_un_registro":
        (frecuencia == 1).sum(),
    "estudiantes_con_multiples_registros":
        (frecuencia > 1).sum(),
    "maximo_registros_historicos":
        frecuencia.max()
}])

resumen.to_csv(
    SALIDA / "01_cobertura_historial.csv",
    index=False,
    encoding="utf-8-sig"
)

# 4. Comprobar consistencia de identidad

vinculados = historico.merge(
    actual[
        ["MRUN", "FEC_NAC_ALU", "GEN_ALU"]
    ],
    on="MRUN",
    how="inner",
    suffixes=("_2024", "_2025"),
    validate="many_to_one"
)

fecha_2024 = pd.to_datetime(
    vinculados["FEC_NAC_ALU_2024"],
    format="%Y%m",
    errors="coerce"
)

fecha_2025 = pd.to_datetime(
    vinculados["FEC_NAC_ALU_2025"],
    format="%Y%m",
    errors="coerce"
)

fecha_comparable = (
    fecha_2024.notna()
    & fecha_2025.notna()
)

fecha_coincide = (
    fecha_comparable
    & fecha_2024.eq(fecha_2025)
)

fecha_distinta = (
    fecha_comparable
    & fecha_2024.ne(fecha_2025)
)

genero_coincide = (
    vinculados["GEN_ALU_2024"]
    == vinculados["GEN_ALU_2025"]
)

identidad = pd.DataFrame([{
    "registros_vinculados": len(vinculados),
    "fechas_comparables":
        fecha_comparable.sum(),
    "fechas_nacimiento_coincidentes":
        fecha_coincide.sum(),
    "fechas_nacimiento_distintas":
        fecha_distinta.sum(),
    "fechas_no_comparables":
        (~fecha_comparable).sum(),
    "mrun_con_diferencias_nacimiento":
        vinculados.loc[
            fecha_distinta, "MRUN"
        ].nunique(),
    "genero_coincidente":
        genero_coincide.sum(),
    "genero_distinto":
        (~genero_coincide).sum(),
    "porcentaje_coincidencia_nacimiento":
        fecha_coincide.sum()
        / max(fecha_comparable.sum(), 1) * 100
}])

identidad.to_csv(
    SALIDA / "02_validacion_identidad.csv",
    index=False,
    encoding="utf-8-sig"
)

# 5. Distribución de situaciones finales 2024

situaciones = (
    historico["SIT_FIN_R"]
    .value_counts()
    .rename_axis("situacion_final")
    .reset_index(name="registros")
)

situaciones["porcentaje"] = (
    situaciones["registros"]
    / len(historico) * 100
)

situaciones.to_csv(
    SALIDA / "03_situaciones_historicas.csv",
    index=False,
    encoding="utf-8-sig"
)

# 6. Diagnóstico de múltiples registros

grupos = historico.groupby("MRUN").agg(
    registros=("MRUN", "size"),
    situaciones=("SIT_FIN_R", "nunique"),
    establecimientos=("RBD", "nunique"),
    grados=("COD_GRADO", "nunique"),
    tipos_ensenanza=("COD_ENSE", "nunique")
)

multiples = grupos[
    grupos["registros"] > 1
]

diagnostico = pd.DataFrame([{
    "estudiantes_multiples":
        len(multiples),
    "situaciones_finales_distintas":
        (multiples["situaciones"] > 1).sum(),
    "establecimientos_distintos":
        (multiples["establecimientos"] > 1).sum(),
    "grados_distintos":
        (multiples["grados"] > 1).sum(),
    "tipos_ensenanza_distintos":
        (multiples["tipos_ensenanza"] > 1).sum()
}])

diagnostico.to_csv(
    SALIDA / "04_multiplicidad_historial.csv",
    index=False,
    encoding="utf-8-sig"
)

# 7. Cobertura según grado actual

actual["TIENE_HISTORIAL"] = (
    con_historial.astype(int)
)

cobertura_grado = actual.groupby(
    "COD_GRADO"
).agg(
    estudiantes=("MRUN", "size"),
    con_historial=("TIENE_HISTORIAL", "sum")
)

cobertura_grado["sin_historial"] = (
    cobertura_grado["estudiantes"]
    - cobertura_grado["con_historial"]
)

cobertura_grado["porcentaje_cobertura"] = (
    cobertura_grado["con_historial"]
    / cobertura_grado["estudiantes"] * 100
)

cobertura_grado.to_csv(
    SALIDA / "05_cobertura_por_grado.csv",
    encoding="utf-8-sig"
)

# 8. Mostrar resultados

print("\nCOBERTURA HISTORICA")
print(resumen.to_string(index=False))

print("\nVALIDACION DE IDENTIDAD")
print(identidad.to_string(index=False))

print("\nSITUACIONES FINALES 2024")
print(situaciones.to_string(index=False))

print("\nMULTIPLICIDAD HISTORICA")
print(diagnostico.to_string(index=False))

print("\nCOBERTURA POR GRADO")
print(cobertura_grado.to_string())

print(f"\nArchivos generados en: {SALIDA}")
print("ANALISIS FINALIZADO CORRECTAMENTE")
