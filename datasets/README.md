# Bases de datos

## Origen

Ministerio de Educación de Chile (MINEDUC), portal de Datos Abiertos: https://datosabiertos.mineduc.cl/ . Buscar la colección Rendimiento por estudiante y las bases anuales 2024 y 2025, junto con su diccionario de variables.

## Archivos utilizados

- `20260210_Rendimiento_2025_20260202_WEB.csv`
- `20250212_Rendimiento_2024_20250131_WEB.csv`

Los archivos originales no se incluyen en el repositorio. Descargar las versiones correspondientes, descomprimirlas y colocarlas en la raíz del proyecto para ejecutar los scripts que utilizan las rutas originales. El separador utilizado es punto y coma.

## Preparación

Desde la raíz del proyecto, con las dependencias instaladas, ejecutar los scripts de preparación S3 y S4 según sus entradas y salidas, y posteriormente los scripts S9_01 a S9_07 en orden. Revisar los nombres de archivos requeridos por cada script antes de ejecutarlo. La preparación de la partición original requiere reproducir el procedimiento de S4_02; sus índices no se distribuyen. No se ha verificado todavía la reproducción integral del entrenamiento en una instalación limpia.

La población corresponde a enseñanza media humanístico-científica de niños y jóvenes, grados 1 a 4. Se consideran las situaciones finales P, R e Y, con Y como clase positiva (RETIRO). Se excluyen traslados y situaciones sin información. Se incorporan antecedentes de 2024 mediante vinculación y validación de registros, sin utilizar notas ni asistencia finales de 2025 como predictores.

El dataset enriquecido contiene 772.136 registros, de los cuales 11.706 corresponden a retiro. El modelo seleccionado utiliza 13 variables predictivas. La disponibilidad efectiva de las variables del año objetivo al momento de una predicción prospectiva no se ha comprobado mediante una instantánea de matrícula.

## Privacidad y ejecución

No publicar archivos originales o procesados con registros individuales, identificadores MRUN, fechas de nacimiento, índices de partición ni referencias SHAP empíricas. Revisar también los resultados antes de publicarlos. La aplicación de inferencia utiliza el modelo y preprocesador incluidos y referencias sintéticas para sus explicaciones; no requiere descargar las bases de datos.
