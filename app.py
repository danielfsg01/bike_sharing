'''App criado no Streamlit: previsão de demanda por hora para aluguel de bicicletas.'''

import datetime as dt
import numpy     as np
import pandas    as pd
import streamlit as st

import joblib

from pathlib import Path
from features import prepare_model_input

ARTIFACT_PATH = Path(__file__).parent / 'models' / 'bike_model.joblib'

# O modelo só conhece os dias 1 a 19 de cada mês: 1-14 vieram do treino da competição e 15-19 do teste. Os dias 20 em diante não 
# têm o valor real, então o app não permite selecioná-los para não sugerir uma previsão não validada

YEARS = [2011, 2012]
MONTHS = {
    1: 'Janeiro', 2: 'Fevereiro', 3: 'Março', 4: 'Abril', 5: 'Maio', 6: 'Junho',
    7: 'Julho', 8: 'Agosto', 9: 'Setembro', 10: 'Outubro', 11: 'Novembro', 12: 'Dezembro'
}

TRAIN_MAX_DAY = 14
TEST_MAX_DAY = 19

WEATHER_OPTIONS = {
    'Céu limpo ou poucas nuvens': 1,
    'Névoa ou nublado': 2,
    'Chuva ou neve leve': 3,
    'Chuva forte, neve ou tempestade': 4
}

st.set_page_config( page_title='Previsão de demanda de bicicletas', layout='wide' )


@st.cache_resource( show_spinner='Carregando o modelo...' )
def load_artifact():
    return joblib.load( ARTIFACT_PATH )


def fmt(n: float) -> str:
    '''Formata os numeros inteiros de acordo com o padrão (1.234).'''
    return f'{n:,.0f}'.replace( ',', '.' )


def make_rows( day, hours, weather, holiday, temp, humidity, windspeed ) -> pd.DataFrame:
    '''Monta as colunas sem alterações, no mesmo formato do dataset de treino.'''
    rows = []
    for h in hours:
        rows.append(
            {
                'datetime': dt.datetime.combine( day, dt.time( hour=h ) ),
                # Aproximação por trimestre do ano.
                'season': ( day.month - 1 ) // 3 + 1,
                'holiday': int( holiday ),
                'workingday': int( day.weekday() < 5 and not holiday ),
                'weather': weather,
                'temp': temp,
                'humidity': humidity,
                'windspeed': windspeed
            }
        )
    return pd.DataFrame( rows )


def predict( artifact: dict, raw: pd.DataFrame ) -> np.ndarray:
    X = prepare_model_input( artifact, raw )
    pred = artifact['model'].predict( X )
    if artifact.get( 'log_target', True ):
        pred = np.expm1( pred )
    return np.clip( pred, 0, None )


# ========================================= Interface =================================================

st.title( 'Previsão de demanda de bicicletas' )
st.write(
    'Estime quantas bicicletas serão alugadas em cada hora do dia, a partir da '
    'data e das condições climáticas.'
)

try:
    artifact = load_artifact()
except FileNotFoundError:
    st.error(
        'Modelo não encontrado em `models/bike_model.joblib`. Rode '
        '`export_artifact` no notebook e inclua o arquivo no repositório.'
    )
    st.stop()

st.sidebar.header( 'Condições do dia' )
st.sidebar.caption(
    'O modelo só conhece os dias 1 a 19 de cada mês (1-14 vieram do treino da '
    'competição e 15-19 do teste). Os dias 20 em diante não têm resultado real '
    'conhecido, então não é possível prever nem validar essas datas aqui.'
)
c1, c2 = st.sidebar.columns( 2 )
year = c1.selectbox( 'Ano', YEARS, index=1 )
month = c2.selectbox( 'Mês', list( MONTHS ), format_func=lambda m: MONTHS[m], index=5 )
day_of_month = st.sidebar.slider( 'Dia do mês', 1, TEST_MAX_DAY, 15 )
day = dt.date( year, month, day_of_month )

if day_of_month <= TRAIN_MAX_DAY:
    st.sidebar.caption( f'Dia {day_of_month}: veio do **conjunto de treino**.' )
else:
    st.sidebar.caption( f'Dia {day_of_month}: veio do **conjunto de teste** (sem rótulo real na competição).' )

hour = st.sidebar.slider( 'Hora do dia', 0, 23, 8 )
temp = st.sidebar.slider( 'Temperatura (°C)', 0.0, 40.0, 22.0, step=0.5 )
humidity = st.sidebar.slider( 'Umidade (%)', 0, 100, 60 )
windspeed = st.sidebar.slider(
    'Velocidade do vento',
    0.0,
    57.0,
    10.0,
    step=0.5,
    help='Mesma escala do dataset original (0 a 57).'
)
weather_label = st.sidebar.selectbox( 'Condição do tempo', list( WEATHER_OPTIONS ) )
holiday = st.sidebar.checkbox( 'Feriado' )

raw = make_rows( day, range( 24 ), WEATHER_OPTIONS[weather_label], holiday, temp, humidity, windspeed )

try:
    demand = predict( artifact, raw )
except ValueError as err:
    st.error( str( err ) )
    st.stop()

curve = pd.DataFrame( {'hora': range(24), 'demanda': demand} )
selected = float( curve.loc[curve['hora'] == hour, 'demanda'].iloc[0] )
peak = curve.loc[curve['demanda'].idxmax()]

col1, col2, col3 = st.columns(3)
col1.metric( f'Previsão às {hour:02d}h', fmt(selected) )
col2.metric( 'Horário de pico', f'{int(peak['hora']):02d}h', f'{fmt(peak['demanda'])} aluguéis', delta_color='off' )
col3.metric( 'Total previsto no dia', fmt(curve['demanda'].sum() ) )

st.subheader( 'Demanda prevista ao longo do dia' )
st.line_chart( curve.set_index('hora')['demanda'] )
st.caption(
    'As condições climáticas escolhidas são mantidas iguais durante as 24 horas; '
    'o que muda de uma hora para outra é o horário.'
)

with st.expander( 'Sobre o modelo' ):
    metrics = artifact.get( 'metrics', {} )
    if 'rmsle' in metrics and 'baseline_rmsle' in metrics:
        st.write(
            f'XGBoost otimizado com busca bayesiana (Optuna). O erro (RMSLE) caiu de '
            f'{metrics['baseline_rmsle']:.2f} no modelo de referência para '
            f'{metrics['rmsle']:.2f}.'
        )
    st.write(
        'Treinado com o histórico horário dos dias 1 a 19 de cada mês, entre 2011 '
        'e 2012 (formato da competição do Kaggle: dias 1-14 no treino e 15-19 no '
        'teste). Os dias 20 ao fim do mês são o conjunto de avaliação privado da '
        'competição, sem resultado real disponível, por isso não são exibidos aqui. '
        'O modelo também não considera eventos especiais nem mudanças no sistema '
        'desde então, e não deve ser usado para outras cidades ou épocas.'
    )
