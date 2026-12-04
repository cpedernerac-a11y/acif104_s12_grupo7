# Sistema de alerta temprana de retiro escolar

**Universidad Andrés Bello · Aprendizaje de Máquinas (ACIF104) · Fase 3 · Semana 9 · Equipo 7**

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
    B --> O[Monitoreo operacional]
```

El frontend no carga el modelo. El backend centraliza la validación, transformación de variables, inferencia, explicaciones y monitoreo.

## 3. Organización del repositorio

```text
acif104_s9_equipo7/
├── backend/main.py
├── frontend/app.py
├── datasets/                         # Datos locales no publicados
├── scripts/                          # Semanas 3, 4, 6 y 9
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
| GET | `/monitor` | Indicadores operacionales |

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

Se compararon regresión logística, Random Forest e HistGradientBoosting; y tres arquitecturas neuronales (MLP base, MLP profunda y red residual). Se analizaron ausencia de balanceo, ponderación de clases, sobremuestreo y submuestreo. Las comparaciones utilizaron las semillas 42, 123 y 2026 sobre la misma partición.

### Modelo seleccionado

MLP profunda con capas densas de 128, 64 y 32 unidades ReLU, regularización L2 de 0.0001, dropout de 0.30 y salida sigmoide. Total: 18.049 parámetros. Optimizador Adam (0.0005), lote 1024, máximo 40 épocas, paciencia 7 y ponderación de clases. Se seleccionó la configuración por Average Precision media de validación (0.133675); la diferencia respecto de la referencia es pequeña y no demuestra superioridad estadística. Se conservó la semilla 42 para el modelo desplegado. El umbral 0.78 se seleccionó maximizando F2 en validación.

## 7. Resultados

Evaluación en la partición de prueba, sin reajustar el umbral:

| Métrica | Semana 6 | Semana 9 |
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

El análisis global utiliza contribuciones SHAP aproximadas por permutaciones Monte Carlo sobre bloques de variables originales: 500 casos de prueba, 100 referencias empíricas y ocho permutaciones. La muestra contiene solo tres retiros, lo que limita la representatividad de las explicaciones para la clase minoritaria. El grado, promedio histórico, edad y asistencia histórica presentan las mayores contribuciones absolutas medias.

La aplicación utiliza 100 perfiles sintéticos de referencia y ocho permutaciones, sin distribuir registros individuales de referencia. Por ello, el valor base puede diferir del análisis global. Las contribuciones explican la salida del modelo, no relaciones causales.

El monitoreo registra predicciones, alertas, puntuación media, solicitudes incorrectas, errores, explicaciones y latencias, con un historial de hasta 100 solicitudes de predicción y explicación. Los contadores se mantienen en memoria y se reinician al detener el backend. No se registran los datos de entrada en ese historial. En una prueba funcional se observaron 64.66 ms para predicción y 787.39 ms para explicación; no son resultados de una prueba de carga.

## 9. Código experimental y reproducibilidad

Los scripts se conservan en `scripts/` en orden de desarrollo: S3 (preparación y ML), S4 (MLP y evaluación), S6 (comparación) y S9_01 a S9_16 (EDA ampliado, historial, comparación, refinamiento, umbral, evaluación y SHAP).

La aplicación de inferencia no necesita las bases MINEDUC ni ejecutar nuevamente el entrenamiento. Los scripts experimentales conservan sus rutas originales; varios resuelven archivos relativos a la ubicación del propio script. Para repetir los experimentos, utilizar un directorio de trabajo separado, copiar allí los scripts a su raíz, obtener las bases originales y regenerar los datos preparados, índices y artefactos intermedios siguiendo el orden de las etapas. Los resultados publicados en `resultados/` son evidencias, no sustitutos automáticos de los archivos intermedios. No se distribuyen todos los modelos experimentales ni los índices originales. La reproducción integral desde un clon limpio aún no ha sido verificada.

## 10. Limitaciones y privacidad

- Prototipo retrospectivo: debe verificarse la disponibilidad temporal de los predictores en una aplicación prospectiva.
- Puntuaciones no calibradas; no constituyen diagnóstico ni decisión automática.
- Requiere validación temporal externa, evaluación de equidad y revisión de la capacidad de atención de alertas.
- Monitoreo operacional, no medición continua de precisión o recall sin etiquetas reales posteriores.
- Servicio local de demostración, sin autenticación ni pruebas de carga; no preparado para exposición pública ni tratamiento de datos reales.
- No publicar bases de estudiantes, identificadores, índices de partición ni explicaciones individuales de registros reales. Revisar los resultados agregados antes de publicarlos.

Repositorio de la fase anterior: https://github.com/cpedernerac-a11y/prediccion-retiro-escolar-mlp
