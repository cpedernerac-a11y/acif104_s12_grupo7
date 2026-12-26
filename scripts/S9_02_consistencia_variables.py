
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos
ENTRADA = BASE / "20260210_Rendimiento_2025_20260202_WEB.csv"
SALIDA = BASE / "S9_02_resultados_consistencia"
SALIDA.mkdir(exist_ok=True)

print("Cargando dataset original...")

df = pd.read_csv(
    ENTRADA,
    sep=";",
    encoding="utf-8-sig",
    dtype=str,
    keep_default_na=False
)

total = len(df)

# 1. Normalizar espacios
for columna in df.columns:
    df[columna] = df[columna].str.strip()

# 2. Detectar valores especiales
resumen = []

for columna in df.columns:

    serie = df[columna]

    vacios = serie.eq("").sum()
    puntos = serie.eq(".").sum()
    ceros = serie.isin(["0", "0,0", "0.0"]).sum()
    missing = serie.str.upper().eq("MISSING").sum()

    resumen.append({
        "variable": columna,
        "vacios": vacios,
        "puntos": puntos,
        "ceros": ceros,
        "missing": missing
    })

especiales = pd.DataFrame(resumen)

especiales.to_csv(
    SALIDA / "01_valores_especiales.csv",
    index=False,
    encoding="utf-8-sig"
)

# 3. Distribución de variables
distribuciones = []

for columna in df.columns:

    # No exportar identificadores individuales
    if columna == "MRUN":
        continue

    frecuencias = df[columna].value_counts()

    for valor, cantidad in frecuencias.items():

        distribuciones.append({
            "variable": columna,
            "valor": valor,
            "frecuencia": cantidad,
            "porcentaje": cantidad / total * 100
        })

pd.DataFrame(distribuciones).to_csv(
    SALIDA / "02_distribucion_variables.csv",
    index=False,
    encoding="utf-8-sig"
)

# 4. Validación de categorías según MINEDUC
reglas = {
    "AGNO": ["2025"],
    "COD_DEPE": ["1", "2", "3", "4", "5", "6"],
    "COD_DEPE2": ["1", "2", "3", "4", "5"],
    "RURAL_RBD": ["0", "1"],
    "ESTADO_ESTAB": ["1", "2", "3", "4"],
    "COD_JOR": ["1", "2", "3", "4"],
    "COD_TIP_CUR": [str(i) for i in range(7)],
    "COD_DES_CUR": ["0", "1", "2", "3"],
    "GEN_ALU": ["0", "1", "2", "3"],
    "COD_REG_RBD": [str(i) for i in range(1, 17)],
    "COD_REG_ALU": [str(i) for i in range(17)],
    "COD_ENSE2": [str(i) for i in range(2, 9)],
    "COD_ENSE": [
        "110", "165", "167", "211", "212",
        "213", "214", "215", "216", "217",
        "218", "219", "299", "310", "363",
        "410", "463", "510", "563", "610",
        "663", "710", "763", "810", "863",
        "910", "963"
    ],
    "COD_RAMA": [
        "0", "400", "500", "600",
        "700", "800", "900"
    ],
    "SIT_FIN": ["P", "R", "Y", ""],
    "SIT_FIN_R": ["P", "R", "Y", "T", ""]
}

validaciones = []

for columna, permitidos in reglas.items():

    invalidos = df.loc[
        ~df[columna].isin(permitidos),
        columna
    ]

    validaciones.append({
        "variable": columna,
        "registros_fuera_catalogo": len(invalidos),
        "porcentaje": len(invalidos) / total * 100,
        "valores_fuera_catalogo": ", ".join(
            sorted(invalidos.unique())
        )
    })

consistencia = pd.DataFrame(validaciones)

consistencia.to_csv(
    SALIDA / "03_validacion_categorias.csv",
    index=False,
    encoding="utf-8-sig"
)

# 5. Estadísticas de variables cuantitativas
estadisticas = []

for columna in ["EDAD_ALU", "PROM_GRAL", "ASISTENCIA"]:

    valores = pd.to_numeric(
        df[columna].str.replace(",", ".", regex=False),
        errors="coerce"
    )

    q1 = valores.quantile(0.25)
    q3 = valores.quantile(0.75)
    iqr = q3 - q1

    inferior = q1 - 1.5 * iqr
    superior = q3 + 1.5 * iqr

    atipicos = valores.notna() & (
        (valores < inferior) |
        (valores > superior)
    )

    estadisticas.append({
        "variable": columna,
        "registros_numericos": valores.notna().sum(),
        "no_convertibles": valores.isna().sum(),
        "minimo": valores.min(),
        "maximo": valores.max(),
        "media": valores.mean(),
        "mediana": valores.median(),
        "desviacion_estandar": valores.std(),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "limite_inferior": inferior,
        "limite_superior": superior,
        "atipicos_iqr": atipicos.sum()
    })

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        valores.dropna(),
        bins=40,
        edgecolor="white"
    )

    ax.set_title(f"Distribución de {columna}")
    ax.set_xlabel(columna)
    ax.set_ylabel("Frecuencia")

    fig.tight_layout()

    fig.savefig(
        SALIDA / f"distribucion_{columna}.png",
        dpi=200
    )

    plt.close(fig)

tabla_numerica = pd.DataFrame(estadisticas)

tabla_numerica.to_csv(
    SALIDA / "04_estadisticas_numericas.csv",
    index=False,
    encoding="utf-8-sig"
)

# 6. Multiplicidad de registros por estudiante
frecuencia_mrun = df.loc[
    df["MRUN"].ne(""), "MRUN"
].value_counts()

duplicidad = pd.DataFrame([{
    "registros_totales": total,
    "mrun_unicos": len(frecuencia_mrun),
    "mrun_vacios": df["MRUN"].eq("").sum(),
    "registros_adicionales_por_mrun":
        (frecuencia_mrun - 1).sum(),
    "estudiantes_con_multiples_registros":
        (frecuencia_mrun > 1).sum(),
    "maximo_registros_por_estudiante":
        frecuencia_mrun.max()
}])

duplicidad.to_csv(
    SALIDA / "05_duplicidad_mrun.csv",
    index=False,
    encoding="utf-8-sig"
)

# 7. Mostrar resultados
print("\nVALORES ESPECIALES")
print(especiales.to_string(index=False))

print("\nVALIDACION DE CATEGORIAS")
print(consistencia.to_string(index=False))

print("\nESTADISTICAS NUMERICAS")
print(tabla_numerica.to_string(index=False))

print("\nDUPLICIDAD MRUN")
print(duplicidad.to_string(index=False))

print(f"\nArchivos generados en: {SALIDA}")
print("ANALISIS FINALIZADO CORRECTAMENTE")
