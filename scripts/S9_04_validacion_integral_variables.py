
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos
ENTRADA = BASE / "S4_dataset_preparado_2025.csv"
SALIDA = BASE / "S9_04_resultados_validacion"
SALIDA.mkdir(exist_ok=True)

print("Cargando dataset definitivo...")

df = pd.read_csv(
    ENTRADA,
    sep=";",
    encoding="utf-8-sig",
    dtype=str,
    keep_default_na=False
)

for columna in df.columns:
    df[columna] = df[columna].str.strip()

total = len(df)

assert total == 772136
assert df["MRUN"].nunique() == total

print(f"Registros: {total:,}")

# 1. Correspondencia entre variables relacionadas

pares = [
    ("RBD", "NOM_RBD"),
    ("RBD", "DGV_RBD"),
    ("RBD", "COD_REG_RBD"),
    ("RBD", "COD_COM_RBD"),
    ("RBD", "COD_DEPE"),
    ("RBD", "RURAL_RBD"),
    ("COD_REG_RBD", "NOM_REG_RBD_A"),
    ("COD_COM_RBD", "NOM_COM_RBD"),
    ("COD_DEPROV_RBD", "NOM_DEPROV_RBD"),
    ("COD_COM_ALU", "NOM_COM_ALU"),
    ("COD_DEPE", "COD_DEPE2"),
    ("COD_PRO_RBD", "COD_REG_RBD"),
    ("COD_COM_RBD", "COD_PRO_RBD"),
    ("COD_COM_ALU", "COD_REG_ALU"),
    ("COD_ENSE", "COD_ENSE2")
]

resultados = []

for codigo, relacionado in pares:

    grupos = df.groupby(codigo)[relacionado].nunique()

    inconsistentes = grupos[grupos > 1]

    afectados = df[codigo].isin(
        inconsistentes.index
    ).sum()

    resultados.append({
        "variable_base": codigo,
        "variable_relacionada": relacionado,
        "valores_base": len(grupos),
        "grupos_con_multiples_valores":
            len(inconsistentes),
        "registros_en_grupos_afectados": afectados
    })

correspondencia = pd.DataFrame(resultados)

correspondencia.to_csv(
    SALIDA / "01_correspondencia_variables.csv",
    index=False,
    encoding="utf-8-sig"
)

# 2. Validar dependencia agrupada

mapa_dependencia = {
    "1": "1",
    "2": "1",
    "3": "2",
    "4": "3",
    "5": "4",
    "6": "5"
}

dependencia_esperada = df["COD_DEPE"].map(
    mapa_dependencia
)

error_dependencia = (
    dependencia_esperada != df["COD_DEPE2"]
)

# 3. Validar fecha de nacimiento y edad

fecha = df["FEC_NAC_ALU"]

fecha_valida = pd.to_datetime(
    fecha,
    format="%Y%m",
    errors="coerce"
)

edad_registrada = pd.to_numeric(
    df["EDAD_ALU"],
    errors="coerce"
)

edad_calculada = (
    2025 - fecha_valida.dt.year
    - (fecha_valida.dt.month > 6).astype(int)
)

comparables = (
    fecha_valida.notna()
    & edad_registrada.notna()
)

diferencia = (
    edad_registrada - edad_calculada
).abs()

# 4. Validar variables constantes

constantes = []

for columna in df.columns:

    if df[columna].nunique() == 1:

        constantes.append({
            "variable": columna,
            "valor": df[columna].iloc[0]
        })

tabla_constantes = pd.DataFrame(constantes)

tabla_constantes.to_csv(
    SALIDA / "02_variables_constantes.csv",
    index=False,
    encoding="utf-8-sig"
)

# 5. Revisar aplicabilidad de NOMBRE_SLEP

es_slep = df["COD_DEPE"].eq("6")
nombre_vacio = df["NOMBRE_SLEP"].eq("")

tabla_slep = pd.crosstab(
    df["COD_DEPE"],
    nombre_vacio
)

tabla_slep.to_csv(
    SALIDA / "03_aplicabilidad_slep.csv",
    encoding="utf-8-sig"
)

# 6. Validaciones adicionales

validaciones = pd.DataFrame([
    {
        "validacion": "Dependencia agrupada inconsistente",
        "registros": error_dependencia.sum()
    },
    {
        "validacion": "Fecha nacimiento no interpretable",
        "registros": fecha_valida.isna().sum()
    },
    {
        "validacion": "Fecha nacimiento y edad comparables",
        "registros": comparables.sum()
    },
    {
        "validacion": "Diferencia edad mayor a cero",
        "registros": (
            comparables & (diferencia > 0)
        ).sum()
    },
    {
        "validacion": "Diferencia edad mayor a un año",
        "registros": (
            comparables & (diferencia > 1)
        ).sum()
    },
    {
        "validacion": "Dependencia SLEP sin nombre",
        "registros": (
            es_slep & nombre_vacio
        ).sum()
    },
    {
        "validacion": "Otra dependencia con nombre SLEP",
        "registros": (
            ~es_slep & ~nombre_vacio
        ).sum()
    },
    {
        "validacion": "Establecimientos no funcionando",
        "registros": df["ESTADO_ESTAB"].ne("1").sum()
    },
    {
        "validacion": "Grado fuera de rango HC",
        "registros": (
            ~df["COD_GRADO"].isin(["1", "2", "3", "4"])
        ).sum()
    }
])

validaciones.to_csv(
    SALIDA / "04_validaciones_adicionales.csv",
    index=False,
    encoding="utf-8-sig"
)

# 7. Analizar posible fuga de información

df["PROM_NUM"] = pd.to_numeric(
    df["PROM_GRAL"].str.replace(
        ",", ".", regex=False
    ),
    errors="coerce"
)

df["ASIST_NUM"] = pd.to_numeric(
    df["ASISTENCIA"],
    errors="coerce"
)

df["PROM_CERO"] = df["PROM_NUM"].eq(0)
df["ASIST_CERO"] = df["ASIST_NUM"].eq(0)

relacion = df.groupby("RETIRO").agg(
    registros=("RETIRO", "size"),
    promedio_general=("PROM_NUM", "mean"),
    asistencia_media=("ASIST_NUM", "mean"),
    promedio_cero=("PROM_CERO", "sum"),
    asistencia_cero=("ASIST_CERO", "sum")
).reset_index()

relacion["porcentaje_promedio_cero"] = (
    relacion["promedio_cero"]
    / relacion["registros"] * 100
)

relacion["porcentaje_asistencia_cero"] = (
    relacion["asistencia_cero"]
    / relacion["registros"] * 100
)

relacion.to_csv(
    SALIDA / "05_analisis_fuga_informacion.csv",
    index=False,
    encoding="utf-8-sig"
)

situacion = pd.crosstab(
    df["SIT_FIN"],
    df["RETIRO"]
)

situacion.to_csv(
    SALIDA / "06_situacion_final_retiro.csv",
    encoding="utf-8-sig"
)

# 8. Mostrar resultados

print("\nCORRESPONDENCIA ENTRE VARIABLES")
print(correspondencia.to_string(index=False))

print("\nVARIABLES CONSTANTES")
print(tabla_constantes.to_string(index=False))

print("\nAPLICABILIDAD SLEP")
print(tabla_slep.to_string())

print("\nVALIDACIONES ADICIONALES")
print(validaciones.to_string(index=False))

print("\nANALISIS DE FUGA DE INFORMACION")
print(relacion.to_string(index=False))

print("\nSITUACION FINAL Y RETIRO")
print(situacion.to_string())

print(f"\nArchivos generados en: {SALIDA}")
print("ANALISIS FINALIZADO CORRECTAMENTE")
