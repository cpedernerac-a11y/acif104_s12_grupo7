
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos
ENTRADA = BASE / "S3_dataset_media_hc_2025.csv"
SALIDA = BASE / "S9_03_resultados_poblacion"
SALIDA.mkdir(exist_ok=True)

print("Cargando población objetivo...")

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

print(f"\nRegistros iniciales: {total:,}")
print(f"Variables originales: {len(df.columns)}")

# 1. Distribución de situación final
situacion = df["SIT_FIN_R"].value_counts()

print("\nSITUACION FINAL")
print(situacion.to_string())

situacion.to_csv(
    SALIDA / "01_situacion_final.csv",
    encoding="utf-8-sig"
)

# 2. Completitud de las 38 variables
resumen = []

for columna in df.columns:

    serie = df[columna]

    resumen.append({
        "variable": columna,
        "registros": total,
        "vacios": serie.eq("").sum(),
        "puntos": serie.eq(".").sum(),
        "ceros": serie.isin(
            ["0", "0,0", "0.0"]
        ).sum(),
        "valores_unicos": serie.nunique(),
        "porcentaje_vacios":
            serie.eq("").mean() * 100
    })

completitud = pd.DataFrame(resumen)

completitud.to_csv(
    SALIDA / "02_completitud_poblacion.csv",
    index=False,
    encoding="utf-8-sig"
)

# 3. Estado de los establecimientos
estado = pd.crosstab(
    df["ESTADO_ESTAB"],
    df["SIT_FIN_R"]
)

estado.to_csv(
    SALIDA / "03_estado_establecimientos.csv",
    encoding="utf-8-sig"
)

print("\nESTADO DE ESTABLECIMIENTOS")
print(estado.to_string())

# 4. Conservar situaciones P, R e Y
modelo = df.loc[
    df["SIT_FIN_R"].isin(["P", "R", "Y"])
].copy()

modelo["RETIRO"] = (
    modelo["SIT_FIN_R"] == "Y"
).astype(int)

# 5. Revisar multiplicidad y conflictos
grupos = modelo.groupby("MRUN").agg(
    registros=("MRUN", "size"),
    situaciones=("SIT_FIN_R", "nunique"),
    objetivos=("RETIRO", "nunique"),
    establecimientos=("RBD", "nunique"),
    grados=("COD_GRADO", "nunique")
)

multiples = grupos[grupos["registros"] > 1]

diagnostico = pd.DataFrame([{
    "registros_iniciales": total,
    "excluidos_por_situacion":
        total - len(modelo),
    "registros_validos": len(modelo),
    "mrun_unicos": len(grupos),
    "registros_adicionales":
        len(modelo) - len(grupos),
    "mrun_multiples": len(multiples),
    "conflictos_situacion_final":
        (multiples["situaciones"] > 1).sum(),
    "conflictos_objetivo_retiro":
        (multiples["objetivos"] > 1).sum(),
    "multiples_establecimientos":
        (multiples["establecimientos"] > 1).sum(),
    "multiples_grados":
        (multiples["grados"] > 1).sum()
}])

diagnostico.to_csv(
    SALIDA / "04_diagnostico_mrun.csv",
    index=False,
    encoding="utf-8-sig"
)

# 6. Reproducir criterio anterior
unicos = modelo.drop_duplicates(
    subset=["MRUN"],
    keep="first"
).copy()

# 7. Distribución de las variables categóricas
distribuciones = []

for columna in df.columns:

    # Evitar exportar identificadores individuales
    if columna == "MRUN":
        continue

    frecuencias = unicos[columna].value_counts()

    for valor, cantidad in frecuencias.items():

        distribuciones.append({
            "variable": columna,
            "valor": valor,
            "frecuencia": cantidad,
            "porcentaje":
                cantidad / len(unicos) * 100
        })

pd.DataFrame(distribuciones).to_csv(
    SALIDA / "05_distribuciones_poblacion.csv",
    index=False,
    encoding="utf-8-sig"
)

# 8. Estadísticas numéricas
estadisticas = []

for columna in [
    "EDAD_ALU", "PROM_GRAL", "ASISTENCIA"
]:

    valores = pd.to_numeric(
        unicos[columna].str.replace(
            ",", ".", regex=False
        ),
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
        "numericos": valores.notna().sum(),
        "faltantes_o_no_convertibles":
            valores.isna().sum(),
        "minimo": valores.min(),
        "maximo": valores.max(),
        "media": valores.mean(),
        "mediana": valores.median(),
        "desviacion_estandar": valores.std(),
        "q1": q1,
        "q3": q3,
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

    ax.axvline(
        inferior,
        linestyle="--",
        label="Límite inferior IQR"
    )

    ax.axvline(
        superior,
        linestyle="--",
        label="Límite superior IQR"
    )

    ax.set_title(
        f"Distribución de {columna} - Población HC"
    )

    ax.set_xlabel(columna)
    ax.set_ylabel("Frecuencia")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        SALIDA / f"distribucion_{columna}.png",
        dpi=200
    )

    plt.close(fig)

tabla_numerica = pd.DataFrame(estadisticas)

tabla_numerica.to_csv(
    SALIDA / "06_estadisticas_numericas.csv",
    index=False,
    encoding="utf-8-sig"
)

# 9. Resumen de la población
resumen_final = pd.DataFrame([{
    "registros_poblacion_hc": total,
    "registros_con_objetivo_valido": len(modelo),
    "estudiantes_unicos": len(unicos),
    "sin_retiro": (unicos["RETIRO"] == 0).sum(),
    "con_retiro": (unicos["RETIRO"] == 1).sum(),
    "porcentaje_retiro":
        unicos["RETIRO"].mean() * 100
}])

resumen_final.to_csv(
    SALIDA / "07_resumen_poblacion.csv",
    index=False,
    encoding="utf-8-sig"
)

# 10. Mostrar resultados
print("\nCOMPLETITUD DE LAS VARIABLES")
print(completitud.to_string(index=False))

print("\nDIAGNOSTICO MRUN")
print(diagnostico.to_string(index=False))

print("\nESTADISTICAS NUMERICAS")
print(tabla_numerica.to_string(index=False))

print("\nRESUMEN FINAL")
print(resumen_final.to_string(index=False))

print(f"\nArchivos generados en: {SALIDA}")
print("ANALISIS FINALIZADO CORRECTAMENTE")
