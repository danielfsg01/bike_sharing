'''Pré-processamento do projeto Bike Sharing.

Reproduz exatamente a função `preparation()` do notebook (célula 3 / seção
10.1 'Tratando os valores de 0 de windspeed'), que foi a que gerou o modelo
final (RMSLE 0,3397).

Features finais do modelo, nesta ordem:
    workingday, weather, temp, season, humidity, year, hour_sin, hour_cos, windspeed
'''

import numpy as np
import pandas as pd


def prepare_model_input(artifact: dict, raw: pd.DataFrame) -> pd.DataFrame:
    '''Recebe colunas cruas e devolve o DataFrame pronto para o modelo.

    Colunas cruas esperadas: datetime, season, workingday, weather, temp,
    humidity, windspeed (mesmos códigos numéricos do dataset original do
    Kaggle 'Bike Sharing Demand').
    '''
    df = raw.copy()
    ts = pd.to_datetime(df['datetime'])

    # --- coluna auxiliar e cíclica de hora ---------------------------------
    df['year'] = ts.dt.year
    hour = ts.dt.hour
    df['hour_sin'] = np.sin(hour * (2 * np.pi / 24))
    df['hour_cos'] = np.cos(hour * (2 * np.pi / 24))

    # --- temp e humidity: StandardScaler ajustado no treino ---------------
    df['temp'] = artifact['scalers']['temp'].transform(df[['temp']])
    df['humidity'] = artifact['scalers']['humidity'].transform(df[['humidity']])

    # --- windspeed: mediana por season -> log1p -> StandardScaler ---------
    median_by_season = artifact['median_windspeed_by_season']
    windspeed = df['windspeed'].copy()
    is_zero = windspeed == 0
    if is_zero.any():
        windspeed.loc[is_zero] = df.loc[is_zero, 'season'].map(median_by_season)
    windspeed_log = np.log1p(windspeed)
    df['windspeed'] = artifact['scalers']['windspeed'].transform(
        windspeed_log.to_frame(name='windspeed')
    )

    return df[artifact['features']]
