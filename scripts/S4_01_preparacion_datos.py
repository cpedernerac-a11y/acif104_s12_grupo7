"""ACIF104 S4 - Preparación reproducible previa al entrenamiento.
Ejecutar: python S4_01_preparacion_datos.py
Requiere S3_dataset_objetivo_2025.csv en la misma carpeta.
"""
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos
ENTRADA = BASE / 'S3_dataset_objetivo_2025.csv'
SALIDA = BASE / 'S4_dataset_preparado_2025.csv'
REPORTE = BASE / 'S4_01_resumen_depuracion.csv'

if not ENTRADA.exists():
    raise FileNotFoundError(f'Copie el archivo original en: {ENTRADA}')

df = pd.read_csv(ENTRADA, sep=';', encoding='utf-8-sig', low_memory=False)
assert len(df) == 772139, 'La cantidad inicial difiere de la base revisada.'
assert set(df['RETIRO'].astype(int).unique()) == {0, 1}

edad = pd.to_numeric(df['EDAD_ALU'], errors='coerce')
excluir = edad.isin([6, 7])
filtrado = df.loc[~excluir].copy()
filtrado['EDAD_ALU'] = edad.loc[~excluir]

# No imputar antes de dividir entrenamiento/validación/prueba:
# la mediana debe aprenderse SOLO del conjunto de entrenamiento.
filtrado.to_csv(SALIDA, sep=';', index=False, encoding='utf-8-sig')

resumen = [
    ('Registros iniciales', len(df)),
    ('Retiro inicial (1)', int((df['RETIRO'].astype(int) == 1).sum())),
    ('No retiro inicial (0)', int((df['RETIRO'].astype(int) == 0).sum())),
    ('Edad 6 o 7 excluida', int(excluir.sum())),
    ('Retiros excluidos', int(df.loc[excluir, 'RETIRO'].astype(int).sum())),
    ('Registros finales', len(filtrado)),
    ('Retiro final (1)', int((filtrado['RETIRO'].astype(int) == 1).sum())),
    ('No retiro final (0)', int((filtrado['RETIRO'].astype(int) == 0).sum())),
    ('Edad menor a 13 conservada', int((filtrado['EDAD_ALU'] < 13).sum())),
    ('Edad mayor a 21 conservada', int((filtrado['EDAD_ALU'] > 21).sum())),
    ('Edad faltante conservada', int(filtrado['EDAD_ALU'].isna().sum())),
    ('GEN_ALU codigo 0 conservado', int((filtrado['GEN_ALU'].astype(str).str.strip() == '0').sum())),
    ('Porcentaje retiro final', round(100 * filtrado['RETIRO'].astype(int).mean(), 5)),
]
pd.DataFrame(resumen, columns=['Indicador', 'Valor']).to_csv(REPORTE, index=False, encoding='utf-8-sig')
for indicador, valor in resumen:
    print(f'{indicador}: {valor}')
print(f'\nDataset generado: {SALIDA.name}\nReporte generado: {REPORTE.name}')
