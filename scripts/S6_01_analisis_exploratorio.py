
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos
ENTRADA = BASE / "S4_dataset_preparado_2025.csv"
SALIDA = BASE / "S6_01_resultados_EDA"
SALIDA.mkdir(exist_ok=True)

VARIABLES = [
    "COD_GRADO", "GEN_ALU", "COD_DEPE", "RURAL_RBD",
    "COD_JOR", "COD_REG_RBD", "COD_REG_ALU", "EDAD_ALU"
]
OBJETIVO = "RETIRO"

if not ENTRADA.exists():
    raise FileNotFoundError(f"No existe: {ENTRADA}")

# Leer el conjunto preparado sin modificarlo.
df = pd.read_csv(ENTRADA, sep=None, engine="python",
                 encoding="utf-8-sig", low_memory=False) if False else None

# Detectar el separador de manera controlada.
with open(ENTRADA, "r", encoding="utf-8-sig") as f:
    encabezado = f.readline()
separador = ";" if encabezado.count(";") > encabezado.count(",") else ","

df = pd.read_csv(ENTRADA, sep=separador, encoding="utf-8-sig",
                 low_memory=False)

requeridas = VARIABLES + [OBJETIVO]
faltan = [c for c in requeridas if c not in df.columns]
if faltan:
    raise ValueError(f"Faltan columnas: {faltan}")

df[OBJETIVO] = pd.to_numeric(df[OBJETIVO], errors="raise")
if not df[OBJETIVO].isin([0, 1]).all():
    raise ValueError("RETIRO contiene valores distintos de 0 y 1")

edad = pd.to_numeric(df["EDAD_ALU"], errors="coerce")
total = len(df)

print(f"Registros: {total:,}")
print("Distribución RETIRO:")
print(df[OBJETIVO].value_counts().sort_index())

if total != 772136:
    print("ADVERTENCIA: cantidad diferente de 772.136.")

# 1. Tabla de variables y completitud
completitud = pd.DataFrame({
    "variable": requeridas,
    "tipo": [str(df[c].dtype) for c in requeridas],
    "faltantes": [int(df[c].isna().sum()) for c in requeridas],
    "porcentaje_faltante": [
        round(df[c].isna().mean() * 100, 4) for c in requeridas
    ],
    "valores_unicos": [int(df[c].nunique(dropna=True)) for c in requeridas]
})
completitud.to_csv(
    SALIDA / "tabla_completitud.csv", index=False, encoding="utf-8-sig"
)

# 2. Estadísticas de edad
estadisticas = edad.describe().to_frame(name="EDAD_ALU")
estadisticas.to_csv(
    SALIDA / "estadisticas_edad.csv", encoding="utf-8-sig"
)

q1, q3 = edad.quantile([0.25, 0.75])
iqr = q3 - q1
limite_inferior = q1 - 1.5 * iqr
limite_superior = q3 + 1.5 * iqr
atipicos = edad.notna() & (
    (edad < limite_inferior) | (edad > limite_superior)
)

resumen = pd.DataFrame([{
    "registros": total,
    "sin_retiro": int((df[OBJETIVO] == 0).sum()),
    "con_retiro": int((df[OBJETIVO] == 1).sum()),
    "edad_faltante": int(edad.isna().sum()),
    "edad_minima": edad.min(),
    "edad_maxima": edad.max(),
    "q1": q1,
    "q3": q3,
    "limite_iqr_inferior": limite_inferior,
    "limite_iqr_superior": limite_superior,
    "edades_atipicas_iqr": int(atipicos.sum())
}])
resumen.to_csv(
    SALIDA / "resumen_calidad.csv", index=False, encoding="utf-8-sig"
)

# 3. Distribución de RETIRO
conteos = df[OBJETIVO].value_counts().reindex([0, 1], fill_value=0)
fig, ax = plt.subplots(figsize=(8, 5))
barras = ax.bar(["Sin retiro", "Con retiro"], conteos.values)
for barra, cantidad in zip(barras, conteos.values):
    ax.annotate(
        f"{cantidad:,}\n({cantidad / total * 100:.2f}%)",
        (barra.get_x() + barra.get_width() / 2, barra.get_height()),
        ha="center", va="bottom", fontsize=10
    )
ax.set_ylim(0, max(conteos.values) * 1.18)
ax.set_ylabel("Cantidad de estudiantes")
ax.set_title("Distribución del retiro escolar registrado")
fig.tight_layout()
fig.savefig(SALIDA / "01_distribucion_retiro.png", dpi=180)
plt.close(fig)

# 4. Porcentaje de valores faltantes
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(completitud["variable"], completitud["porcentaje_faltante"])
ax.set_ylabel("Valores faltantes (%)")
ax.set_title("Completitud de las variables utilizadas")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(SALIDA / "02_completitud.png", dpi=180)
plt.close(fig)

# 5. Distribución de edades y valores atípicos IQR
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(edad.dropna(), bins=np.arange(
    np.floor(edad.min()) - 0.5,
    np.ceil(edad.max()) + 1.5, 1
), edgecolor="white")
ax.axvline(limite_inferior, linestyle="--", label="Límite IQR inferior")
ax.axvline(limite_superior, linestyle="--", label="Límite IQR superior")
ax.set_xlabel("Edad (años)")
ax.set_ylabel("Cantidad de estudiantes")
ax.set_title("Distribución de edades y límites IQR")
ax.legend()
fig.tight_layout()
fig.savefig(SALIDA / "03_edades_iqr.png", dpi=180)
plt.close(fig)

# 6. Tasa de retiro por grado
por_grado = df.groupby("COD_GRADO")[OBJETIVO].agg(
    cantidad="size", retiros="sum", tasa_retiro="mean"
).reset_index()
por_grado["tasa_retiro"] *= 100
por_grado.to_csv(
    SALIDA / "retiro_por_grado.csv", index=False, encoding="utf-8-sig"
)

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(por_grado["COD_GRADO"].astype(str), por_grado["tasa_retiro"])
ax.set_xlabel("Grado")
ax.set_ylabel("Tasa de retiro (%)")
ax.set_title("Tasa de retiro registrado por grado")
fig.tight_layout()
fig.savefig(SALIDA / "04_retiro_por_grado.png", dpi=180)
plt.close(fig)

# 7. Tasa de retiro por edad
temporal = pd.DataFrame({"edad": edad, "RETIRO": df[OBJETIVO]})
por_edad = temporal.dropna().groupby("edad")["RETIRO"].agg(
    cantidad="size", retiros="sum", tasa_retiro="mean"
).reset_index()
por_edad["tasa_retiro"] *= 100
por_edad.to_csv(
    SALIDA / "retiro_por_edad.csv", index=False, encoding="utf-8-sig"
)

# Mostrar edades con al menos 100 estudiantes para evitar
# interpretar tasas inestables de grupos muy pequeños.
visible = por_edad[por_edad["cantidad"] >= 100]
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(visible["edad"], visible["tasa_retiro"], marker="o")
ax.set_xlabel("Edad (años)")
ax.set_ylabel("Tasa de retiro (%)")
ax.set_title("Tasa de retiro por edad (grupos con al menos 100 casos)")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(SALIDA / "05_retiro_por_edad.png", dpi=180)
plt.close(fig)

print("\nCalidad de datos:")
print(resumen.to_string(index=False))
print("\nCompletitud:")
print(completitud.to_string(index=False))
print(f"\nArchivos generados en: {SALIDA}")
