"""Optimiza F2 en validacion, sin entrenar ni evaluar prueba."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, roc_auc_score, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score)

BASE = Path(__file__).resolve().parents[1] / "datasets"  # carpeta de trabajo de datos
ORIGEN = BASE / 'S9_13_resultados_hiperparametros_dl'
SALIDA = BASE / 'S9_14_resultados_umbral'
SALIDA.mkdir(exist_ok=True)
SEMILLA = 42
CONFIG = 'Dropout_alto'
MODELO = ORIGEN / f'modelo_MLP_Profunda_{CONFIG}_{SEMILLA}.keras'
CATEGORICAS = ['COD_GRADO','GEN_ALU','COD_DEPE','RURAL_RBD','COD_JOR','COD_REG_RBD','COD_REG_ALU']
NUMERICAS = ['EDAD_ALU','PROM_GRAL_2024','ASISTENCIA_2024']
BINARIAS = ['REPROBADO_2024','RETIRO_2024','TIENE_HISTORIAL_2024']
VARIABLES = CATEGORICAS + NUMERICAS + BINARIAS

def main():
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    ranking = pd.read_csv(ORIGEN / '03_ranking_modelos.csv')
    assert ranking.sort_values('pr_auc_media', ascending=False).iloc[0]['configuracion'] == CONFIG
    resultados = pd.read_csv(ORIGEN / '01_resultados_por_semilla.csv')
    ref = resultados.loc[(resultados.configuracion == CONFIG) & (resultados.semilla == SEMILLA)]
    assert len(ref) == 1
    df = pd.read_csv(BASE / 'S9_dataset_enriquecido_2025.csv', sep=';', encoding='utf-8-sig', usecols=VARIABLES+['RETIRO'], low_memory=False)
    assert len(df) == 772136
    with np.load(BASE / 'S4_02_resultados' / 'indices_particion.npz') as indices:
        train, val, test = (indices[k].copy() for k in ('train','val','test'))
    todos = np.concatenate([train,val,test])
    assert (len(train),len(val),len(test)) == (540495,115820,115821)
    assert len(todos)==len(df) and np.unique(todos).size==len(df) and todos.min()==0 and todos.max()==len(df)-1
    df = df.iloc[val].copy()
    y = df.pop('RETIRO').to_numpy(dtype=np.int32)
    assert set(np.unique(y)) == {0,1} and y.sum()==1756
    for c in CATEGORICAS:
        df[c] = df[c].astype('string').fillna('SIN_DATO').astype(str)
    for c in NUMERICAS+BINARIAS:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    pre = joblib.load(ORIGEN / 'preprocesador_train.joblib')
    x = pre.transform(df[VARIABLES]).astype(np.float32)
    assert x.shape == (115820,59) and np.isfinite(x).all()
    modelo = tf.keras.models.load_model(MODELO, compile=False)
    assert modelo.count_params()==18049
    p = modelo.predict(x,batch_size=4096,verbose=0).ravel()
    assert p.shape==y.shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    ap, roc = average_precision_score(y,p), roc_auc_score(y,p)
    assert np.isclose(ap,ref.iloc[0].pr_auc,atol=1e-5,rtol=0), 'AP no coincide con S9_13'
    assert np.isclose(roc,ref.iloc[0].roc_auc,atol=1e-5,rtol=0), 'ROC no coincide con S9_13'
    filas=[]
    for i in range(1,100):
        t=i/100
        pred=(p>=t).astype(np.int32)
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        filas.append(dict(umbral=t,accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),f2=fbeta_score(y,pred,beta=2,zero_division=0),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),alertas=int(tp+fp),porcentaje_alertas=100*(tp+fp)/len(y),pr_auc=ap,roc_auc=roc))
    tabla=pd.DataFrame(filas)
    mejor=tabla.sort_values(['f2','alertas','umbral'],ascending=[False,True,False]).iloc[0]
    referencia=tabla.loc[tabla.umbral==0.5].iloc[0]
    comparacion=pd.DataFrame([referencia,mejor],index=['Referencia','Optimizado'])
    tabla.to_csv(SALIDA/'01_metricas_por_umbral.csv',index=False)
    comparacion.to_csv(SALIDA/'02_comparacion_umbral.csv',index_label='configuracion')
    config=dict(configuracion=CONFIG,semilla=SEMILLA,modelo=str(MODELO.relative_to(BASE)),preprocesador=str((ORIGEN/'preprocesador_train.joblib').relative_to(BASE)),umbral=float(mejor.umbral),criterio='Maximo F2; empate: menos alertas, luego mayor umbral',particion='validacion',registros=len(y),positivos=int(y.sum()),pr_auc=float(ap),roc_auc=float(roc),variables=VARIABLES,score_calibrado=False)
    (SALIDA/'03_configuracion.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
    for columnas,nombre,ylabel in [(['precision','recall','f1','f2'],'04_metricas_por_umbral.png','Metrica'),(['porcentaje_alertas'],'05_alertas_por_umbral.png','Alertas (%)')]:
        fig,ax=plt.subplots(figsize=(10,5))
        for c in columnas: ax.plot(tabla.umbral,tabla[c],label=c)
        ax.axvline(.5,color='gray',linestyle=':',label='Referencia 0.50')
        ax.axvline(mejor.umbral,color='black',linestyle='--',label=f'Optimo {mejor.umbral:.2f}')
        ax.set(xlabel='Umbral',ylabel=ylabel,title='Validacion: MLP profunda, Dropout 30%')
        ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(SALIDA/nombre,dpi=160); plt.close(fig)
    print('\nMODELO VERIFICADO:',MODELO.name)
    print(f'Validacion: {len(y):,}; positivos: {y.sum():,}; AP: {ap:.6f}; ROC-AUC: {roc:.6f}')
    print('\nCOMPARACION DE UMBRALES')
    print(comparacion.T.to_string(float_format=lambda v:f'{v:.6f}'))
    print(f'\nUmbral seleccionado: {mejor.umbral:.2f}')
    print('Sin entrenamiento nuevo. Prueba no evaluada.')
    print('Archivos guardados en:',SALIDA)

if __name__=='__main__':
    main()
