
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Rutas de entrada y salida
BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos
ENTRADA = BASE / "20260210_Rendimiento_2025_20260202_WEB.csv"
SALIDA = BASE / "S9_01_resultados_EDA"
SALIDA.mkdir(exist_ok=True)

if not ENTRADA.exists():
    raise FileNotFoundError(f"No existe: {ENTRADA}")

# Cargar el dataset original sin modificarlo
print("Cargando dataset original...")

for encoding in ["utf-8-sig", "latin-1"]:
    try:
        df = pd.read_csv(
            ENTRADA,
            sep=";",
            encoding=encoding,
            low_memory=False
        )
        break
    except UnicodeDecodeError:
        continue

total = len(df)

print(f"\nTotal de registros: {total:,}")
print(f"Total de variables: {len(df.columns)}")
print(f"Codificación: {encoding}")

# 1. Análisis de completitud de todas las variables
resumen = []

for columna in df.columns:
    serie = df[columna]

    faltantes = serie.isna().sum()
    unicos = serie.nunique(dropna=True)

    resumen.append({
        "variable": columna,
        "tipo_dato": str(serie.dtype),
        "registros": total,
        "valores_validos": total - faltantes,
        "valores_faltantes": faltantes,
        "porcentaje_faltante": round(
            faltantes / total * 100, 4
        ),
        "valores_unicos": unicos
    })

tabla = pd.DataFrame(resumen)

tabla.to_csv(
    SALIDA / "01_completitud_variables.csv",
    index=False,
    encoding="utf-8-sig"
)

# 2. Identificar registros duplicados exactos
duplicados = int(df.duplicated().sum())

resumen_general = pd.DataFrame([{
    "total_registros": total,
    "total_variables": len(df.columns),
    "duplicados_exactos": duplicados,
    "porcentaje_duplicados": round(
        duplicados / total * 100, 4
    )
}])

resumen_general.to_csv(
    SALIDA / "02_resumen_general.csv",
    index=False,
    encoding="utf-8-sig"
)

# 3. Gráfico de valores faltantes
orden = tabla.sort_values("porcentaje_faltante")

fig, ax = plt.subplots(figsize=(12, 11))

ax.barh(
    orden["variable"],
    orden["porcentaje_faltante"],
    color="steelblue"
)

ax.set_xlabel("Valores faltantes (%)")
ax.set_ylabel("Variable")
ax.set_title("Completitud del dataset original MINEDUC 2025")
ax.grid(axis="x", alpha=0.25)

fig.tight_layout()

fig.savefig(
    SALIDA / "03_completitud_variables.png",
    dpi=200
)

plt.close(fig)

# 4. Mostrar resultados
print("\nRESUMEN GENERAL")
print(resumen_general.to_string(index=False))

print("\nANÁLISIS DE TODAS LAS VARIABLES")
print(tabla.to_string(index=False))

print(f"\nArchivos generados en: {SALIDA}")
print("\nAnálisis finalizado correctamente.")
