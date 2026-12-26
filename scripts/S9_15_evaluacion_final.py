"""Evalua el modelo congelado en prueba, sin ajuste ni entrenamiento."""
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
SALIDA = BASE / 'S9_15_resultados_evaluacion_final'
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
    config = json.loads((BASE/'S9_14_resultados_umbral'/'03_configuracion.json').read_text(encoding='utf-8'))
    assert config['configuracion']==CONFIG and config['semilla']==SEMILLA
    assert config['variables']==VARIABLES and config['particion']=='validacion'
    assert config['umbral']==0.78 and config['score_calibrado'] is False
    assert (BASE/config['modelo']).resolve()==MODELO.resolve()
    assert (BASE/config['preprocesador']).resolve()==(ORIGEN/'preprocesador_train.joblib').resolve()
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
    df = df.iloc[test].copy()
    y = df.pop('RETIRO').to_numpy(dtype=np.int32)
    assert set(np.unique(y)) == {0,1} and y.sum()==1756
    for c in CATEGORICAS:
        df[c] = df[c].astype('string').fillna('SIN_DATO').astype(str)
    for c in NUMERICAS+BINARIAS:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    pre = joblib.load(ORIGEN / 'preprocesador_train.joblib')
    x = pre.transform(df[VARIABLES]).astype(np.float32)
    assert x.shape == (115821,59) and np.isfinite(x).all()
    modelo = tf.keras.models.load_model(MODELO, compile=False)
    assert modelo.count_params()==18049
    p = modelo.predict(x,batch_size=4096,verbose=0).ravel()
    assert p.shape==y.shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    ap, roc = average_precision_score(y,p), roc_auc_score(y,p)
    from sklearn.metrics import precision_recall_curve, roc_curve, ConfusionMatrixDisplay
    filas=[]
    for t in (0.5, config['umbral']):
        pred=(p>=t).astype(np.int32)
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        filas.append(dict(umbral=t,accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),f2=fbeta_score(y,pred,beta=2,zero_division=0),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),alertas=int(tp+fp),porcentaje_alertas=100*(tp+fp)/len(y),pr_auc=ap,roc_auc=roc))
    tabla=pd.DataFrame(filas,index=['Referencia','Definitivo'])
    tabla.to_csv(SALIDA/'01_metricas_prueba.csv',index_label='configuracion')
    # Resultados de prueba de la fase anterior, sobre la misma particion.
    anterior=dict(umbral=.75,TN=109402,FP=4663,FN=1300,TP=456,pr_auc=.0681850,roc_auc=.7459571)
    tn,fp,fn,tp=[anterior[k] for k in ('TN','FP','FN','TP')]
    anterior.update(accuracy=(tn+tp)/(tn+fp+fn+tp),precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),f2=5*tp/(5*tp+4*fn+fp),alertas=tp+fp,porcentaje_alertas=100*(tp+fp)/len(y))
    comparacion=pd.DataFrame([anterior,filas[1]],index=['Semana_6','Semana_9'])
    comparacion.to_csv(SALIDA/'02_comparacion_fases.csv',index_label='fase')
    fig,ax=plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay.from_predictions(y,p>=config['umbral'],labels=[0,1],display_labels=['No retiro','Retiro'],cmap='Blues',values_format='d',ax=ax,colorbar=False)
    ax.set_title('Prueba: umbral 0.78'); fig.tight_layout(); fig.savefig(SALIDA/'03_matriz_confusion.png',dpi=160); plt.close(fig)
    precision,recall,_=precision_recall_curve(y,p)
    fpr,tpr,_=roc_curve(y,p)
    for xx,yy,nombre,xlabel,ylabel,leyenda in [(recall,precision,'04_curva_precision_recall.png','Recall','Precision',f'AP = {ap:.6f}'),(fpr,tpr,'05_curva_roc.png','Tasa falsos positivos','Tasa verdaderos positivos',f'ROC-AUC = {roc:.6f}')]:
        fig,ax=plt.subplots(figsize=(7,5)); ax.plot(xx,yy,label=leyenda)
        if xlabel=='Recall': ax.axhline(y.mean(),linestyle='--',label='Prevalencia')
        else: ax.plot([0,1],[0,1],'--',label='Azar')
        ax.set(xlabel=xlabel,ylabel=ylabel,title='Evaluacion en prueba'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(SALIDA/nombre,dpi=160); plt.close(fig)
    config.update(particion_evaluada='prueba',registros_prueba=len(y),positivos_prueba=int(y.sum()),pr_auc_prueba=float(ap),roc_auc_prueba=float(roc),limitacion='Particion utilizada en fase anterior; no es una prueba completamente independiente del proyecto.')
    (SALIDA/'06_configuracion_evaluacion.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
    print('EVALUACION FINAL EN PRUEBA:',len(y),'registros;',y.sum(),'positivos')
    print(tabla.T.to_string(float_format=lambda v:f'{v:.6f}'))
    print('\nCOMPARACION SEMANA 6 Y SEMANA 9')
    print(comparacion.T.to_string(float_format=lambda v:f'{v:.6f}'))
    print('Sin entrenamiento ni ajuste del umbral. Archivos guardados en:',SALIDA)

if __name__=='__main__':
    main()
