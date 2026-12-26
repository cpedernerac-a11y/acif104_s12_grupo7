# Sistema de alerta temprana de retiro escolar

**Universidad Andrés Bello · Aprendizaje de Máquinas (ACIF104) · Entrega final · Semana 12 · Grupo 7 (trabajo individual: Cristian Pedernera)**

## 1. Descripción

Prototipo académico para identificar estudiantes de enseñanza media humanístico-científica de niños y jóvenes en Chile con puntuaciones elevadas de riesgo de retiro escolar durante 2025. La variable objetivo `RETIRO` distingue los registros retirados (1) de los promovidos o reprobados (0). No equivale a medir la desvinculación interanual.

El sistema utiliza antecedentes de 2024 y variables de contexto de 2025. Su finalidad es apoyar la revisión humana, no automatizar decisiones educativas. La puntuación no es una probabilidad calibrada.

## 2. Arquitectura

```mermaid
flowchart TD
    U[Usuario] --> F[Frontend Streamlit]
    F <-->|HTTP REST / JSON| B[Backend FastAPI]
    B --> V[Validación Pydantic]
    V --> P[Preprocesador ajustado]
    P --> M[MLP profunda]
    M --> R[Puntuación y umbral 0.78]
    B --> S[Explicación SHAP aproximada]
    B --> O[Monitoreo persistente SQLite + PSI]
```

El frontend no carga el modelo. El backend centraliza la validación, transformación de variables, inferencia, explicaciones y monitoreo.

## 3. Organización del repositorio

```text
acif104_s12_grupo7/
├── backend/main.py
├── frontend/app.py
├── datasets/                         # Carpeta de trabajo de datos (no se publica)
├── monitoreo/                        # Referencia de entrenamiento y registro SQLite
├── scripts/                          # Semanas 3, 4, 6, 9 y 12
├── resultados/                       # Evidencias agregadas seleccionadas
├── S9_13_resultados_hiperparametros_dl/
│   ├── modelo_MLP_Profunda_Dropout_alto_42.keras
│   └── preprocesador_train.joblib
├── S9_14_resultados_umbral/
│   └── 03_configuracion.json
├── tests/                            # Pruebas funcionales
├── requirements.txt
├── .gitignore
└── README.md
```

Se conservan las rutas originales de los artefactos de inferencia para mantener la compatibilidad con el backend.

## 4. Instalación y ejecución

Entorno de referencia: Windows, Python 3.13, CPU. No se requiere GPU. Ejecutar en PowerShell:

```powershell
git clone https://github.com/cpedernerac-a11y/acif104_s9_equipo7.git
cd acif104_s9_equipo7
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Si PowerShell bloquea la activación, se puede ejecutar `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` en esa terminal antes de activar el entorno.

**Terminal 1:** desde la raíz del repositorio, con el entorno activo:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2:** desde la misma raíz, activar el mismo entorno y ejecutar:

```powershell
python -m streamlit run .\frontend\app.py --server.address 127.0.0.1
```

Abrir http://127.0.0.1:8501. Mantener ambas terminales abiertas. La documentación interactiva de la API está en http://127.0.0.1:8000/docs. Para detener los servicios, utilizar Ctrl+C.

## 5. API REST

| Método | Ruta | Función |
|---|---|---|
| GET | `/health` | Disponibilidad del modelo y umbral |
| GET | `/catalogo` | Categorías admitidas por el preprocesador |
| POST | `/predict` | Puntuación y alerta |
| POST | `/explain` | Contribuciones individuales aproximadas |
| GET | `/monitor` | Indicadores operacionales persistentes y desvíos (PSI) de puntuaciones y entradas |

Ejemplo de prueba con un perfil ficticio (PowerShell):

```powershell
$body = @{
    COD_GRADO = 2
    GEN_ALU = 1
    COD_DEPE = 3
    RURAL_RBD = 0
    COD_JOR = 3
    COD_REG_RBD = 13
    COD_REG_ALU = 13
    EDAD_ALU = 16
    PROM_GRAL_2024 = 4.2
    ASISTENCIA_2024 = 65
    REPROBADO_2024 = 1
    RETIRO_2024 = 0
    TIENE_HISTORIAL_2024 = 1
} | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/predict' -Method Post -ContentType 'application/json' -Body $body
```

Resultado observado en el entorno original: puntuación aproximada 0.9074, umbral 0.78 y alerta verdadera. Una asistencia superior a 100 debe rechazarse. No utilizar información personal real en las pruebas.

## 6. Datos y metodología

Fuente: [Datos Abiertos MINEDUC](https://datosabiertos.mineduc.cl/), bases de rendimiento por estudiante 2024 y 2025. Archivos utilizados: `20250212_Rendimiento_2024_20250131_WEB.csv` y `20260210_Rendimiento_2025_20260202_WEB.csv`.

Se seleccionaron 772.136 registros, con 11.706 retiros. Se incorporó historial válido de 2024 para 754.418 registros. Se excluyeron como predictores las notas y asistencia finales de 2025 y las variables que revelan directamente el objetivo.

| Partición | Registros | Retiros |
|---|---:|---:|
| Entrenamiento | 540.495 | 8.194 |
| Validación | 115.820 | 1.756 |
| Prueba | 115.821 | 1.756 |

Variables originales: COD_GRADO, GEN_ALU, COD_DEPE, RURAL_RBD, COD_JOR, COD_REG_RBD, COD_REG_ALU, EDAD_ALU. Variables históricas: PROM_GRAL_2024, ASISTENCIA_2024, REPROBADO_2024, RETIRO_2024, TIENE_HISTORIAL_2024.

El preprocesamiento se ajusta exclusivamente con entrenamiento: codificación one-hot, imputación y escalado según el tipo de variable. Las 13 variables producen 59 entradas transformadas.

Se compararon regresión logística, Random Forest e HistGradientBoosting; y arquitecturas neuronales de tres familias: redes densas (MLP base y MLP profunda), red residual y red con embeddings para las variables categóricas (`scripts/S12_01_red_embeddings.py`, PR-AUC 0.1308 ± 0.0013). Se analizaron ausencia de balanceo, ponderación de clases, sobremuestreo y submuestreo. Las comparaciones utilizaron las semillas 42, 123 y 2026 sobre la misma partición.

### Modelo seleccionado

MLP profunda con capas densas de 128, 64 y 32 unidades ReLU, regularización L2 de 0.0001, dropout de 0.30 y salida sigmoide. Total: 18.049 parámetros. Optimizador Adam (0.0005), lote 1024, máximo 40 épocas, paciencia 7 y ponderación de clases. Se seleccionó la configuración por Average Precision media de validación (0.133675); la diferencia respecto de la referencia es pequeña y no demuestra superioridad estadística. Se conservó la semilla 42 para el modelo desplegado. El umbral 0.78 se seleccionó maximizando F2 en validación.

## 7. Resultados

Evaluación en la partición de prueba, sin reajustar el umbral:

| Métrica | Semana 6 | Final (S9/S12) |
|---|---:|---:|
| Average Precision (PR-AUC en archivos) | 0.068185 | 0.138707 |
| ROC-AUC | 0.745957 | 0.841496 |
| Accuracy | 0.948515 | 0.932214 |
| Precision | 0.089080 | 0.110444 |
| Recall | 0.259681 | 0.492027 |
| F1 | 0.132655 | 0.180395 |
| F2 | 0.187762 | 0.290968 |
| Verdaderos positivos | 456 | 864 |
| Falsos positivos | 4.663 | 6.959 |
| Falsos negativos | 1.300 | 892 |
| Verdaderos negativos | 109.402 | 107.106 |

La mejora en detección implica más alertas y mayor carga de revisión. La partición de prueba ya había sido utilizada en la fase anterior, por lo que no constituye una evaluación externa completamente independiente.

## 8. Explicabilidad y monitoreo

`scripts/S12_02_shap_estratificado.py` explica una muestra estratificada del conjunto de prueba (250 retiros y 250 no retiros), con 100 referencias empíricas de entrenamiento y ocho permutaciones por caso, y analiza verdaderos positivos y falsos negativos con el umbral 0.78. Reemplaza al análisis de S9_16, cuya muestra aleatoria contenía solo tres retiros. Con la muestra estratificada, el promedio y la asistencia de 2024 son las variables de mayor contribución. Las contribuciones explican la salida del modelo, no relaciones causales.

La aplicación utiliza 100 perfiles sintéticos de referencia para las explicaciones individuales, sin distribuir registros reales.

**Monitoreo persistente.** El backend guarda cada solicitud (endpoint, estado y latencia) y cada predicción (puntuación, alerta y seis entradas no identificatorias) en `monitoreo/monitoreo.sqlite`, por lo que los indicadores se conservan al reiniciar el servicio. `/monitor` compara la distribución de las puntuaciones y de las entradas principales con la del entrenamiento (`monitoreo/referencia_monitoreo.json`, generada por `scripts/S12_03_referencia_monitoreo.py`) mediante el índice de estabilidad poblacional (PSI): menor a 0.10 estable, 0.10–0.25 desvío moderado y mayor a 0.25 desvío significativo. Se calcula desde 30 predicciones. La ruta de la base se puede cambiar con la variable de entorno `MONITOREO_DB`.

## 9. Reproducibilidad y orden de ejecución

La aplicación de inferencia no necesita las bases MINEDUC ni reentrenar: basta con los artefactos de `S9_13_resultados_hiperparametros_dl/`, `S9_14_resultados_umbral/` y `monitoreo/referencia_monitoreo.json`.

Para repetir los experimentos, la carpeta `datasets/` funciona como carpeta de trabajo de datos: todos los scripts leen y escriben ahí sus archivos intermedios.

1. Descargar desde Datos Abiertos MINEDUC las bases 2024 y 2025 y copiarlas en `datasets/` con sus nombres originales.
2. Scripts de las semanas 3 y 4 (preparación, primeros modelos y partición): ejecutarlos con `datasets/` como directorio de trabajo, en orden numérico:
   ```powershell
   cd datasets
   python ..\scripts\S3_01_calidad_dataset_original.py   # ... hasta S3_08
   python ..\scripts\S4_01_preparacion_datos.py           # ... hasta S4_04 (genera S4_02_resultados\indices_particion.npz)
   cd ..
   ```
3. Scripts de las semanas 6, 9 y 12, desde la raíz del repositorio y en orden numérico: `S6_01` → `S6_02` → `S9_01` … `S9_16` → `S12_01` → `S12_02` → `S12_03`. Cada uno resuelve sus rutas respecto del repositorio, por lo que se puede ejecutar desde cualquier carpeta.
4. Copiar en `resultados/` las evidencias que se quieran publicar.
5. Ejecutar las pruebas con el backend levantado: `python -m unittest discover -s tests -v` (siete pruebas).

Los datos de estudiantes, los índices de partición y los modelos experimentales no se publican (ver `.gitignore`).

## 10. Limitaciones y privacidad

- Prototipo retrospectivo: debe verificarse la disponibilidad temporal de los predictores en una aplicación prospectiva.
- Puntuaciones no calibradas; no constituyen diagnóstico ni decisión automática.
- Requiere validación temporal externa, evaluación de equidad y revisión de la capacidad de atención de alertas.
- El monitoreo detecta desvíos de distribución, pero no mide precisión ni recall en producción sin etiquetas reales posteriores.
- Servicio local de demostración, sin autenticación ni pruebas de carga; no preparado para exposición pública ni tratamiento de datos reales.
- No publicar bases de estudiantes, identificadores, índices de partición ni explicaciones individuales de registros reales. Revisar los resultados agregados antes de publicarlos.

Repositorios de fases anteriores: https://github.com/cpedernerac-a11y/acif104_s9_equipo7 (semana 9) y https://github.com/cpedernerac-a11y/prediccion-retiro-escolar-mlp (semana 6).
