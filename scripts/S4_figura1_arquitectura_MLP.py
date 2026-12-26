from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

SALIDA = Path(__file__).resolve().parents[1] / 'resultados' / 'Figura_1_arquitectura_MLP.png'

fig, ax = plt.subplots(figsize=(9, 10.5))
fig.patch.set_facecolor('white')
ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.axis('off')

capas = [
    ('ENTRADA', '51 características preprocesadas', '#E9F2FE', '#3576BD'),
    ('CAPA OCULTA 1', 'Dense(64) · ReLU · L2 = 0,0001', '#E8EFFD', '#4669B2'),
    ('DROPOUT', 'Tasa = 20 %', '#E9F7EE', '#299361'),
    ('CAPA OCULTA 2', 'Dense(32) · ReLU · L2 = 0,0001', '#E8EFFD', '#4669B2'),
    ('DROPOUT', 'Tasa = 20 %', '#E9F7EE', '#299361'),
    ('SALIDA', 'Dense(1) · Sigmoide · P(RETIRO = 1)', '#FCECEC', '#BE4D53'),
]
centros = [10.4, 8.65, 6.9, 5.15, 3.4, 1.65]
ancho, alto = 7.8, 1.10
for i, ((titulo, detalle, relleno, borde), y) in enumerate(zip(capas, centros)):
    caja = FancyBboxPatch((1.1, y-alto/2), ancho, alto,
                          boxstyle='round,pad=0.13,rounding_size=0.17',
                          linewidth=1.7, edgecolor=borde, facecolor=relleno)
    ax.add_patch(caja)
    ax.text(5, y+0.19, titulo, ha='center', va='center', fontsize=13,
            fontweight='bold', color='#1C2940')
    ax.text(5, y-0.22, detalle, ha='center', va='center', fontsize=11, color='#344054')
    if i < len(capas)-1:
        siguiente = centros[i+1]
        ax.add_patch(FancyArrowPatch((5, y-alto/2-0.17),
                                     (5, siguiente+alto/2+0.17),
                                     arrowstyle='-|>', mutation_scale=17,
                                     linewidth=1.6, color='#667085'))

ax.text(5, 11.65, 'Arquitectura MLP regularizada seleccionada', ha='center',
        va='center', fontsize=16, fontweight='bold', color='#18253A')
ax.text(5, 0.55, 'Modelo de clasificación binaria · TensorFlow/Keras · S4_03',
        ha='center', fontsize=10, color='#667085')
fig.savefig(SALIDA, dpi=220, bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'Figura generada: {SALIDA}')
