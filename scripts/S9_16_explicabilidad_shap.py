"""SHAP agrupado por variable original, sin reentrenar ni ajustar el umbral."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos
OUT = BASE / 'S9_16_resultados_shap'
CAT = ['COD_GRADO','GEN_ALU','COD_DEPE','RURAL_RBD','COD_JOR','COD_REG_RBD','COD_REG_ALU']
NUM = ['EDAD_ALU','PROM_GRAL_2024','ASISTENCIA_2024']
BIN = ['REPROBADO_2024','RETIRO_2024','TIENE_HISTORIAL_2024']
VARS = CAT + NUM + BIN

def main():
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    OUT.mkdir(exist_ok=True)
    cfg = json.loads((BASE/'S9_14_resultados_umbral/03_configuracion.json').read_text(encoding='utf-8'))
    assert cfg['configuracion']=='Dropout_alto' and cfg['semilla']==42 and cfg['umbral']==.78 and cfg['variables']==VARS
    df = pd.read_csv(BASE/'S9_dataset_enriquecido_2025.csv',sep=';',encoding='utf-8-sig',usecols=VARS+['RETIRO'],low_memory=False)
    with np.load(BASE/'S4_02_resultados/indices_particion.npz') as ix:
        train,val,test = (ix[k].copy() for k in ('train','val','test'))
    all_ix=np.concatenate([train,val,test])
    assert len(df)==772136 and (len(train),len(val),len(test))==(540495,115820,115821)
    assert len(all_ix)==len(df) and np.unique(all_ix).size==len(df) and all_ix.min()==0 and all_ix.max()==len(df)-1
    rng=np.random.default_rng(42)
    bg=df.iloc[rng.choice(train,100,replace=False)].copy()
    sample=df.iloc[rng.choice(test,500,replace=False)].copy()
    del df
    y=sample.pop('RETIRO').to_numpy(dtype=int)
    for frame in (bg,sample):
        for c in CAT: frame[c]=frame[c].astype('string').fillna('SIN_DATO').astype(str)
        for c in NUM+BIN: frame[c]=pd.to_numeric(frame[c],errors='coerce')
    pre=joblib.load(BASE/cfg['preprocesador'])
    model=tf.keras.models.load_model(BASE/cfg['modelo'],compile=False)
    assert model.count_params()==18049
    b=pre.transform(bg[VARS]).astype(np.float32)
    x=pre.transform(sample[VARS]).astype(np.float32)
    assert b.shape==(100,59) and x.shape==(500,59) and np.isfinite(b).all() and np.isfinite(x).all()
    # Map one-hot columns and missing indicators back to original variables.
    names=pre.get_feature_names_out()
    groups=[]
    for name in names:
        suffix=name.split('__',1)[-1]
        if suffix.startswith('missingindicator_'): suffix=suffix[len('missingindicator_'):]
        matches=[v for v in VARS if suffix==v or suffix.startswith(v+'_')]
        assert len(matches)==1, (name,matches)
        groups.append(VARS.index(matches[0]))
    assert set(groups)==set(range(13))
    # Explain original variables jointly, preserving one-hot blocks.
    # Each coalition replaces complete blocks with the same reference row.
    def predict(a):
        return model.predict(np.asarray(a,dtype=np.float32),batch_size=4096,verbose=0).ravel()
    baseline=float(predict(b).mean())
    scores=predict(x)
    # Monte Carlo permutation SHAP: each path telescopes exactly to the score.
    # Average 4 random permutations and their reversals per case.
    # Batch inference across paths to limit overhead and memory.
    masks=np.array(groups)
    phi=np.zeros((len(x),13),dtype=np.float64)
    nperm=8
    for i,row in enumerate(x):
        perms=[rng.permutation(13) for _ in range(nperm//2)]
        perms=perms+[p[::-1] for p in perms]
        # Evaluate in chunks of 4 permutations to bound memory.
        for start in range(0,nperm,4):
            paths=perms[start:start+4]
            arr=np.empty((len(paths),12,100,59),dtype=np.float32)
            for j,p in enumerate(paths):
                cur=b.copy()
                for k,g in enumerate(p[:-1]):
                    cur[:,masks==g]=row[masks==g]
                    arr[j,k]=cur
            vals=predict(arr.reshape(-1,59)).reshape(len(paths),12,100).mean(axis=2,dtype=np.float64)
            for j,p in enumerate(paths):
                delta=np.diff(np.r_[baseline,vals[j],scores[i]])
                phi[i,p]+=delta/nperm
        if (i+1)%25==0: print(f'Explicaciones: {i+1}/{len(x)}',flush=True)
    err=np.abs(baseline+phi.sum(axis=1)-scores)
    assert np.isfinite(phi).all() and err.max()<1e-5
    importance=pd.DataFrame({'variable':VARS,'importancia_media_absoluta':np.abs(phi).mean(axis=0),'contribucion_media':phi.mean(axis=0)})
    importance['grupo']=['Original' if v in VARS[:8] else 'Historica' for v in VARS]
    importance=importance.sort_values('importancia_media_absoluta',ascending=False)
    importance.to_csv(OUT/'01_importancia_global.csv',index=False)
    summary=importance.groupby('grupo',as_index=False).importancia_media_absoluta.sum()
    summary.to_csv(OUT/'02_importancia_por_grupo.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,6)); a=importance.iloc[::-1]; ax.barh(a.variable,a.importancia_media_absoluta); ax.set_xlabel('Media de |SHAP| en unidades de puntuacion'); fig.tight_layout(); fig.savefig(OUT/'03_importancia_global.png',dpi=160); plt.close(fig)
    # Export explanations without raw student attributes or row identifiers.
    for label,idx in [('riesgo_alto',int(np.argmax(scores))),('riesgo_bajo',int(np.argmin(scores)))]:
        exp=shap.Explanation(values=phi[idx],base_values=baseline,feature_names=VARS)
        shap.plots.waterfall(exp,max_display=13,show=False); plt.tight_layout(); plt.savefig(OUT/f'04_{label}.png',dpi=160,bbox_inches='tight'); plt.close()
        pd.DataFrame({'variable':VARS,'shap':phi[idx]}).to_csv(OUT/f'05_{label}.csv',index=False)
    meta=dict(metodo='SHAP por permutaciones Monte Carlo, bloques originales, referencia empirica',version_shap=shap.__version__,semilla=42,referencias=100,muestra_prueba=500,positivos_muestra=int(y.sum()),permutaciones=nperm,baseline=baseline,error_maximo=float(err.max()),umbral=cfg['umbral'],score_calibrado=False,ejemplos={'riesgo_alto':float(scores.max()),'riesgo_bajo':float(scores.min())})
    (OUT/'06_configuracion_shap.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(importance.to_string(index=False)); print(summary.to_string(index=False)); print(json.dumps(meta,indent=2)); print('Archivos guardados en:',OUT)

if __name__=='__main__': main()
