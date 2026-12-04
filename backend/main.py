"""API local del prototipo S9. No entrena ni registra datos personales."""
from pathlib import Path
import json
import time
from collections import deque
from datetime import datetime, timezone
from threading import Lock
from typing import Literal
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict, model_validator

BASE = Path(__file__).resolve().parents[1]
CAT = ['COD_GRADO','GEN_ALU','COD_DEPE','RURAL_RBD','COD_JOR','COD_REG_RBD','COD_REG_ALU']
NUM = ['EDAD_ALU','PROM_GRAL_2024','ASISTENCIA_2024','REPROBADO_2024','RETIRO_2024','TIENE_HISTORIAL_2024']
VARIABLES = CAT + NUM
CONFIG = json.loads((BASE/'S9_14_resultados_umbral/03_configuracion.json').read_text(encoding='utf-8'))
assert CONFIG['variables'] == VARIABLES and CONFIG['umbral'] == .78
pre = joblib.load(BASE / CONFIG['preprocesador'].replace('\\','/'))
modelo = tf.keras.models.load_model(BASE / CONFIG['modelo'].replace('\\','/'), compile=False)
assert modelo.count_params() == 18049 and modelo.input_shape[-1] == 59
# Las categorias admitidas se obtienen del preprocesador ajustado.
encoder = next(t for _,t,cols in pre.transformers_ if list(cols)==CAT)
if hasattr(encoder,'steps'):
    encoder = encoder.steps[-1][1]
CATALOGO = {c: [str(v) for v in values] for c,values in zip(CAT,encoder.categories_)}
lock = Lock()
app = FastAPI(title='Prediccion de retiro escolar', version='9.0')

class Estudiante(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    COD_GRADO: int
    GEN_ALU: int
    COD_DEPE: int
    RURAL_RBD: int
    COD_JOR: int
    COD_REG_RBD: int
    COD_REG_ALU: int
    EDAD_ALU: int | None = Field(ge=0, le=99)
    PROM_GRAL_2024: float | None = Field(ge=1, le=7)
    ASISTENCIA_2024: float | None = Field(ge=0, le=100)
    REPROBADO_2024: Literal[0,1] | None
    RETIRO_2024: Literal[0,1] | None
    TIENE_HISTORIAL_2024: Literal[0,1]

    @model_validator(mode='after')
    def validar(self):
        for c in CAT:
            if str(getattr(self,c)) not in CATALOGO[c]:
                raise ValueError(f'Categoria no admitida: {c}')
        historicas = [self.PROM_GRAL_2024,self.ASISTENCIA_2024,self.REPROBADO_2024,self.RETIRO_2024]
        if self.TIENE_HISTORIAL_2024 == 0 and any(v is not None for v in historicas):
            raise ValueError('Sin historial, las cuatro variables historicas deben ser null')
        if self.TIENE_HISTORIAL_2024 == 1:
            if self.REPROBADO_2024 is None or self.RETIRO_2024 is None:
                raise ValueError('Con historial, indique retiro y reprobacion anteriores')
            if self.RETIRO_2024 == 1 and (self.REPROBADO_2024 != 0 or self.PROM_GRAL_2024 is not None or self.ASISTENCIA_2024 is not None):
                raise ValueError('Retiro anterior requiere reprobacion 0, promedio y asistencia null')
        return self

@app.get('/health')
def health():
    return {'estado':'ok','modelo':'MLP_Profunda_Dropout_alto_42','umbral':CONFIG['umbral']}

@app.get('/catalogo')
def catalogo():
    return CATALOGO

def transformar(estudiante: Estudiante):
    df = pd.DataFrame([estudiante.model_dump()],columns=VARIABLES)
    for c in CAT:
        df[c] = df[c].astype(str)
    for c in NUM:
        df[c] = pd.to_numeric(df[c],errors='coerce').astype(float)
    return pre.transform(df).astype(np.float32)

@app.post('/predict')
def predict(estudiante: Estudiante):
    with lock:
        x = transformar(estudiante)
        if x.shape != (1,59) or not np.isfinite(x).all():
            raise HTTPException(500,'Error de preprocesamiento')
        score = float(modelo(x,training=False).numpy()[0,0])
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise HTTPException(500,'Puntuacion invalida')
    alerta = score >= CONFIG['umbral']
    with monitor_lock:
        stats["predicciones"] += 1
        stats["alertas"] += int(alerta)
        stats["suma_scores"] += score
    return {'score':score,'umbral':CONFIG['umbral'],'alerta':alerta,'score_calibrado':False,'modelo':'MLP_Profunda_Dropout_alto_42','aviso':'Puntuacion de riesgo no calibrada; no constituye diagnostico ni decision automatica.'}


# Referencia sintetica reproducible: no se distribuyen registros de alumnos.
rng = np.random.default_rng(42)
perfiles = []
for _ in range(100):
    d = {c:int(rng.choice(CATALOGO[c])) for c in CAT}
    d.update(EDAD_ALU=12+d['COD_GRADO']+int(rng.integers(1,3)),
             PROM_GRAL_2024=float(rng.uniform(4,7)), ASISTENCIA_2024=float(rng.uniform(65,100)),
             REPROBADO_2024=0, RETIRO_2024=0, TIENE_HISTORIAL_2024=1)
    perfiles.append(transformar(Estudiante(**d))[0])
background = np.asarray(perfiles,dtype=np.float32)
groups=[]
for name in pre.get_feature_names_out():
    suffix=name.split('__',1)[-1].removeprefix('missingindicator_')
    matches=[i for i,v in enumerate(VARIABLES) if suffix==v or suffix.startswith(v+'_')]
    assert len(matches)==1
    groups.append(matches[0])
mask=np.asarray(groups)
assert set(groups)==set(range(13))

@app.post('/explain')
def explain(estudiante: Estudiante):
    with lock:
        row=transformar(estudiante)[0]
        def infer(a):
            return modelo.predict(a,batch_size=4096,verbose=0).ravel()
        baseline=float(infer(background).mean(dtype=np.float64))
        score=float(infer(row[None,:])[0])
        rng=np.random.default_rng(42)
        perms=[rng.permutation(13) for _ in range(4)]
        perms += [p[::-1] for p in perms]
        phi=np.zeros(13,dtype=np.float64)
        for p in perms:
            cur=background.copy(); path=[]
            for g in p[:-1]:
                cur[:,mask==g]=row[mask==g]
                path.append(cur.copy())
            vals=infer(np.concatenate(path)).reshape(12,100).mean(axis=1,dtype=np.float64)
            phi[p]+=np.diff(np.r_[baseline,vals,score])/len(perms)
    error=abs(baseline+phi.sum()-score)
    if not np.isfinite(phi).all() or error>1e-5:
        raise HTTPException(500,'Explicacion inconsistente')
    return {'score':score,'baseline':baseline,'error':float(error),'referencia':'100 perfiles sinteticos; 8 permutaciones', 'contribuciones':dict(zip(VARIABLES,phi.tolist()))}


# Monitoreo operacional en memoria: no guarda entradas ni identificadores.
monitor_lock = Lock()
stats = dict(predicciones=0, alertas=0, suma_scores=0.0, solicitudes=0,
             incorrectas=0, errores=0, suma_ms=0.0, explicaciones=0)
actividad = deque(maxlen=100)

@app.middleware('http')
async def monitorear(request, call_next):
    ruta = request.url.path
    if ruta not in ('/predict', '/explain') or request.method != 'POST':
        return await call_next(request)
    inicio = time.perf_counter()
    codigo = 500
    try:
        response = await call_next(request)
        codigo = response.status_code
        return response
    finally:
        ms = (time.perf_counter()-inicio)*1000
        with monitor_lock:
            stats['solicitudes'] += 1
            stats['suma_ms'] += ms
            stats['incorrectas'] += int(400 <= codigo < 500)
            stats['errores'] += int(codigo >= 500)
            stats['explicaciones'] += int(ruta == '/explain' and codigo == 200)
            actividad.append(dict(fecha_utc=datetime.now(timezone.utc).isoformat(),
                                  endpoint=ruta, estado=codigo, latencia_ms=round(ms,2)))

@app.get('/monitor')
def monitor():
    with monitor_lock:
        s = stats.copy()
        historial = list(actividad)
    n = s['predicciones']
    return dict(modelo='MLP_Profunda_Dropout_alto_42', version=app.version,
                estado='ok', umbral=CONFIG['umbral'], predicciones=n,
                alertas=s['alertas'], porcentaje_alertas=100*s['alertas']/n if n else None,
                score_medio=s['suma_scores']/n if n else None,
                solicitudes=s['solicitudes'], incorrectas=s['incorrectas'], errores=s['errores'],
                explicaciones=s['explicaciones'],
                latencia_media_ms=s['suma_ms']/s['solicitudes'] if s['solicitudes'] else None,
                actividad=historial, persistencia=False)
