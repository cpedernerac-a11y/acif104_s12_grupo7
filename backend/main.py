"""API local del prototipo (fase final S12). No entrena ni registra datos personales.

El monitoreo se guarda de forma persistente en SQLite (monitoreo/monitoreo.sqlite)
y compara la distribucion de puntuaciones y entradas con el entrenamiento (PSI)."""
from pathlib import Path
import json
import os
import sqlite3
import time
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
app = FastAPI(title='Prediccion de retiro escolar', version='12.0')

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
    registrar_prediccion(estudiante, score, alerta)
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


# ---------------------------------------------------------------------------
# Monitoreo persistente (SQLite): sin identificadores personales.
# ---------------------------------------------------------------------------
DB_PATH = Path(os.environ.get('MONITOREO_DB', BASE / 'monitoreo' / 'monitoreo.sqlite'))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
REF_PATH = BASE / 'monitoreo' / 'referencia_monitoreo.json'
REFERENCIA = json.loads(REF_PATH.read_text(encoding='utf-8')) if REF_PATH.exists() else None
MIN_DRIFT = 30  # solicitudes minimas para calcular el PSI
monitor_lock = Lock()

def _conexion():
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.execute("""CREATE TABLE IF NOT EXISTS solicitudes(
        id INTEGER PRIMARY KEY, fecha_utc TEXT, endpoint TEXT, estado INTEGER, latencia_ms REAL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS predicciones(
        id INTEGER PRIMARY KEY, fecha_utc TEXT, score REAL, alerta INTEGER, COD_GRADO TEXT, COD_DEPE TEXT,
        EDAD_ALU REAL, PROM_GRAL_2024 REAL, ASISTENCIA_2024 REAL, TIENE_HISTORIAL_2024 TEXT)""")
    return con

with _conexion() as _c:
    pass

def registrar_prediccion(e: Estudiante, score: float, alerta: bool):
    with monitor_lock, _conexion() as con:
        con.execute('INSERT INTO predicciones(fecha_utc,score,alerta,COD_GRADO,COD_DEPE,EDAD_ALU,PROM_GRAL_2024,'
                    'ASISTENCIA_2024,TIENE_HISTORIAL_2024) VALUES (?,?,?,?,?,?,?,?,?)',
                    (datetime.now(timezone.utc).isoformat(), score, int(alerta), str(e.COD_GRADO), str(e.COD_DEPE),
                     e.EDAD_ALU, e.PROM_GRAL_2024, e.ASISTENCIA_2024, str(e.TIENE_HISTORIAL_2024)))

def _psi(esperado, observado):
    esperado = np.clip(np.asarray(esperado, float), 1e-4, None)
    observado = np.clip(np.asarray(observado, float), 1e-4, None)
    return float(np.sum((observado - esperado) * np.log(observado / esperado)))

def _nivel(psi):
    return 'estable' if psi < .10 else ('desvio moderado' if psi < .25 else 'desvio significativo')

def _psi_continua(valores, ref):
    v = pd.Series(valores, dtype=float).dropna()
    if len(v) < MIN_DRIFT:
        return None
    cortes = [-np.inf if c is None and i == 0 else (np.inf if c is None else c) for i, c in enumerate(ref['cortes'])]
    obs = pd.cut(v, cortes, include_lowest=True).value_counts(normalize=True, sort=False).to_numpy()
    return _psi(ref['proporciones'], obs)

def _psi_categorica(valores, ref):
    v = pd.Series(valores, dtype=str)
    if len(v) < MIN_DRIFT:
        return None
    obs = v.value_counts(normalize=True)
    cats = sorted(set(ref) | set(obs.index))
    return _psi([ref.get(c, 0) for c in cats], [obs.get(c, 0) for c in cats])

def calcular_desvios(df):
    if REFERENCIA is None or len(df) < MIN_DRIFT:
        return {'disponible': False, 'motivo': f'Se requieren al menos {MIN_DRIFT} predicciones registradas',
                'predicciones_registradas': int(len(df))}
    filas = {'score': _psi_continua(df['score'], REFERENCIA['score'])}
    for c, r in REFERENCIA['continuas'].items():
        filas[c] = _psi_continua(df[c], r)
    for c, r in REFERENCIA['categoricas'].items():
        filas[c] = _psi_categorica(df[c], r)
    variables = {k: {'psi': round(v, 4), 'nivel': _nivel(v)} for k, v in filas.items() if v is not None}
    return {'disponible': True, 'metrica': 'PSI frente al entrenamiento', 'umbrales': {'estable': '<0,10',
            'moderado': '0,10-0,25', 'significativo': '>0,25'}, 'variables': variables,
            'alerta_desvio': any(v['nivel'] == 'desvio significativo' for v in variables.values())}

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
        ms = (time.perf_counter() - inicio) * 1000
        with monitor_lock, _conexion() as con:
            con.execute('INSERT INTO solicitudes(fecha_utc,endpoint,estado,latencia_ms) VALUES (?,?,?,?)',
                        (datetime.now(timezone.utc).isoformat(), ruta, codigo, round(ms, 2)))

@app.get('/monitor')
def monitor():
    with monitor_lock, _conexion() as con:
        sol = pd.read_sql('SELECT * FROM solicitudes', con)
        pred = pd.read_sql('SELECT * FROM predicciones', con)
        actividad = pd.read_sql('SELECT fecha_utc,endpoint,estado,latencia_ms FROM solicitudes ORDER BY id DESC LIMIT 100', con)
    n = len(pred)
    return dict(modelo='MLP_Profunda_Dropout_alto_42', version=app.version, estado='ok', umbral=CONFIG['umbral'],
                predicciones=n, alertas=int(pred['alerta'].sum()) if n else 0,
                porcentaje_alertas=float(100 * pred['alerta'].mean()) if n else None,
                score_medio=float(pred['score'].mean()) if n else None,
                referencia_entrenamiento=None if REFERENCIA is None else {
                    'porcentaje_alertas': REFERENCIA['porcentaje_alertas_entrenamiento'],
                    'score_medio': REFERENCIA['score_medio_entrenamiento']},
                solicitudes=len(sol), incorrectas=int(((sol['estado'] >= 400) & (sol['estado'] < 500)).sum()),
                errores=int((sol['estado'] >= 500).sum()),
                explicaciones=int(((sol['endpoint'] == '/explain') & (sol['estado'] == 200)).sum()),
                latencia_media_ms=float(sol['latencia_ms'].mean()) if len(sol) else None,
                desvios=calcular_desvios(pred), actividad=actividad.to_dict('records'),
                persistencia=True, almacenamiento=str(DB_PATH.relative_to(BASE)) if DB_PATH.is_relative_to(BASE) else 'externo')
