
from pathlib import Path
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import numpy as np

CARPETA = (
    Path(__file__).resolve().parents[1] / "datasets"
    / "S9_10_resultados_modelos_dl"
)

archivos = sorted(CARPETA.glob("*.keras"))

assert len(archivos) == 9, "Se esperaban 9 modelos"

correctos = 0

print("=" * 70)
print("VALIDACION DE MODELOS DEEP LEARNING")
print("=" * 70)

for archivo in archivos:

    print(f"\nValidando: {archivo.name}")

    modelo = tf.keras.models.load_model(
        archivo,
        compile=False
    )

    entrada = np.zeros(
        (2, 59),
        dtype=np.float32
    )

    salida = modelo(
        entrada,
        training=False
    ).numpy()

    assert salida.shape == (2, 1)
    assert np.isfinite(salida).all()
    assert ((salida >= 0) & (salida <= 1)).all()

    print(f"Parametros: {modelo.count_params():,}")
    print(f"Dimension de salida: {salida.shape}")
    print(f"Predicciones: {salida.ravel()}")
    print("Estado: OK")

    correctos += 1

    del modelo
    tf.keras.backend.clear_session()

print("\n" + "=" * 70)
print(f"Modelos validados: {correctos}/{len(archivos)}")
print("Conjunto de prueba no utilizado.")
print("VALIDACION FINALIZADA CORRECTAMENTE")
print("=" * 70)
