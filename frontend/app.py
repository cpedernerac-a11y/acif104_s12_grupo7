"""Interfaz S9: consume exclusivamente la API local, sin cargar el modelo."""
import requests
import pandas as pd
import streamlit as st

API = 'http://127.0.0.1:8000'
st.set_page_config(page_title='Alerta temprana de retiro escolar', layout='wide')
st.title('Sistema de alerta temprana de retiro escolar')
st.caption('Prototipo académico · Enseñanza media humanístico-científica · 2025')
st.info('Utilice perfiles ficticios. La puntuación no es una probabilidad calibrada ni una decisión automática.')
try:
    health = requests.get(API+'/health', timeout=10)
    health.raise_for_status()
    catalog = requests.get(API+'/catalogo', timeout=10)
    catalog.raise_for_status()
    catalog = catalog.json()
except (requests.RequestException, ValueError):
    st.error('No se pudo conectar al backend. Compruebe que Uvicorn esté ejecutándose en el puerto 8000.')
    st.stop()
st.caption(f"Modelo: {health.json()['modelo']} · Umbral: {health.json()['umbral']}")
labels = {'COD_GRADO':'Grado cursado','GEN_ALU':'Género registrado','COD_DEPE':'Dependencia administrativa','RURAL_RBD':'Zona del establecimiento','COD_JOR':'Jornada','COD_REG_RBD':'Región del establecimiento','COD_REG_ALU':'Región del estudiante'}
regions = dict(zip(map(str,range(1,17)), ['Tarapacá','Antofagasta','Atacama','Coquimbo','Valparaíso','O’Higgins','Maule','Biobío','La Araucanía','Los Lagos','Aysén','Magallanes','Metropolitana','Los Ríos','Arica y Parinacota','Ñuble']))
options = {'COD_GRADO':{str(i):f'{i}° medio' for i in range(1,5)},'GEN_ALU':{'0':'No definido','1':'Masculino','2':'Femenino'},'COD_DEPE':{'1':'Corporación municipal','2':'Municipal DAEM','3':'Particular subvencionado','4':'Particular pagado','5':'Administración delegada','6':'Servicio Local de Educación Pública'},'RURAL_RBD':{'0':'Urbana','1':'Rural'},'COD_JOR':{'1':'Mañana','2':'Tarde','3':'Mañana y tarde'},'COD_REG_RBD':regions,'COD_REG_ALU':regions}
payload = {}
left,right = st.columns(2)
with left:
    st.subheader('Datos del estudiante')
    for key,label in labels.items():
        vals = sorted(catalog[key],key=int)
        payload[key] = int(st.selectbox(label, vals, format_func=lambda v,k=key: options[k].get(v,v),key=key))
    unknown_age = st.checkbox('Edad no disponible')
    payload['EDAD_ALU'] = None if unknown_age else st.number_input('Edad al 30 de junio',0,99,16)
with right:
    st.subheader('Antecedentes de 2024')
    history = st.checkbox('Dispone de historial válido',value=True)
    payload['TIENE_HISTORIAL_2024'] = int(history)
    payload.update({k:None for k in ['PROM_GRAL_2024','ASISTENCIA_2024','REPROBADO_2024','RETIRO_2024']})
    if history:
        retired = st.checkbox('Retiro durante 2024')
        payload['RETIRO_2024'] = int(retired)
        payload['REPROBADO_2024'] = 0 if retired else int(st.checkbox('Reprobación durante 2024'))
        if not retired:
            if not st.checkbox('Promedio no disponible'):
                payload['PROM_GRAL_2024'] = st.number_input('Promedio anual',1.0,7.0,5.5,step=0.1)
            if not st.checkbox('Asistencia no disponible'):
                payload['ASISTENCIA_2024'] = st.number_input('Asistencia anual (%)',0.0,100.0,90.0,step=1.0)
        else:
            st.caption('Para retiro previo, promedio y asistencia se consideran no disponibles.')
if st.button('Evaluar riesgo',type='primary'):
    try:
        with st.spinner('Consultando el modelo...'):
            response = requests.post(API+'/predict',json=payload,timeout=30)
        if response.status_code == 422:
            st.error('Los datos no cumplen las reglas de validación del backend.')
        else:
            response.raise_for_status()
            result = response.json()
            st.subheader('Resultado de la evaluación')
            a,b = st.columns(2)
            a.metric('Puntuación de riesgo',f"{result['score']:.4f}")
            b.metric('Umbral',f"{result['umbral']:.2f}")
            st.progress(float(result['score']))
            if result['alerta']:
                st.warning('Alerta: puntuación igual o superior al umbral. Requiere revisión humana.')
            else:
                st.success('Sin alerta según el umbral. Esto no descarta el riesgo de retiro.')
            st.caption(result['aviso'])
            st.subheader('Explicación individual (SHAP)')
            try:
                with st.spinner('Calculando contribuciones...'):
                    exp = requests.post(API+'/explain',json=payload,timeout=120)
                    exp.raise_for_status()
                    e=exp.json()
                if abs(e['score']-result['score'])>1e-5:
                    raise ValueError('Puntuaciones inconsistentes')
                st.caption(f"Valor base: {e['baseline']:.6f} · {e['referencia']}")
                df=pd.DataFrame(list(e['contribuciones'].items()),columns=['Variable','Contribución'])
                df['Magnitud']=df['Contribución'].abs()
                df=df.sort_values('Magnitud',ascending=False).drop(columns='Magnitud')
                st.bar_chart(df,x='Variable',y='Contribución',horizontal=True)
                st.dataframe(df,hide_index=True)
                st.caption('Valores positivos aumentan la puntuación; negativos la reducen. No implican causalidad. La referencia sintética difiere de la referencia empírica del análisis global.')
            except (requests.RequestException, ValueError, KeyError):
                st.warning('Predicción disponible, pero no se pudo obtener la explicación.')
    except (requests.RequestException, ValueError, KeyError):
        st.error('No fue posible obtener una predicción válida del backend.')


st.divider()
st.header('Monitoreo operacional')
st.caption('Registro persistente en SQLite (monitoreo/monitoreo.sqlite): los indicadores se conservan al reiniciar el backend. No se guardan identificadores de estudiantes.')
if st.button('Actualizar monitoreo'):
    pass  # Streamlit vuelve a ejecutar la página.
try:
    r = requests.get(API+'/monitor',timeout=10)
    r.raise_for_status()
    m = r.json()
    def fmt(v, suf=''):
        return 'Sin datos' if v is None else f'{v:.2f}{suf}'
    a,b,c,d = st.columns(4)
    a.metric('Predicciones',m['predicciones'])
    b.metric('Alertas',m['alertas'])
    c.metric('Porcentaje de alertas',fmt(m['porcentaje_alertas'],'%'))
    d.metric('Puntuación media',fmt(m['score_medio']))
    a,b,c,d = st.columns(4)
    a.metric('Latencia media',fmt(m['latencia_media_ms'],' ms'))
    b.metric('Solicitudes incorrectas',m['incorrectas'])
    c.metric('Errores del servidor',m['errores'])
    d.metric('Explicaciones',m['explicaciones'])
    st.caption(f"Estado: {m['estado']} · Modelo: {m['modelo']} · API: {m['version']}")
    ref = m.get('referencia_entrenamiento')
    if ref:
        st.caption(f"Referencia del entrenamiento: {ref['porcentaje_alertas']:.2f}% de alertas y puntuación media {ref['score_medio']:.3f}.")
    st.subheader('Desvío de distribuciones frente al entrenamiento (PSI)')
    dv = m.get('desvios', {})
    if dv.get('disponible'):
        tabla = pd.DataFrame([{'Variable': k, 'PSI': v['psi'], 'Nivel': v['nivel']} for k, v in dv['variables'].items()])
        st.dataframe(tabla, hide_index=True)
        if dv['alerta_desvio']:
            st.error('Se detectó un desvío significativo (PSI > 0,25): revise si cambió la población atendida antes de confiar en las alertas.')
        else:
            st.success('Las distribuciones recientes son coherentes con el entrenamiento.')
    else:
        st.info(dv.get('motivo', 'Sin datos suficientes para calcular desvíos.'))
    if m['actividad']:
        st.dataframe(pd.DataFrame(m['actividad']),hide_index=True)
    st.caption('La latencia incluye predicción y explicación. Estas métricas no miden precisión ni recall en producción: se requieren resultados reales posteriores.')
except (requests.RequestException, ValueError, KeyError):
    st.warning('Monitoreo no disponible.')
