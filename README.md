# Bike Sharing Demand Prediction

Projeto de ciência de dados que tem como objetivo prever a demanda horária de aluguéis de bicicletas de um sistema de *bike sharing*, a partir de dados históricos de 2011 e 2012.

**1.Problema de negócio**

Empresas de bike sharing precisam garantir que existam bicicletas disponíveis nas estações certas, nos horários certos, para atender à demanda dos usuários. Quando a oferta é menor que a demanda, o cliente não encontra bicicleta disponível e a empresa perde receita além de comprometer a experiência do usuário. Quando a oferta é maior que a demanda, a empresa arca com custos desnecessários de operação, manutenção e redistribuição de bicicletas ociosas pelas estações.

A demanda por bicicletas varia significativamente ao longo do dia (horários de pico em deslocamentos para o trabalho, por exemplo), da semana (dias úteis vs. finais de semana), das estações do ano e conforme condições climáticas (temperatura, chuva, vento). Prever essa demanda de forma manual e com regras simples não é eficaz.

**2.Objetivo**

Desenvolver um modelo capaz de prever a quantidade de aluguéis de bicicleta por hora, com base em variáveis temporais e climáticas. Esse tipo de previsão pode apoiar decisões operacionais como dimensionamento da frota, planejamento de manutenção e redistribuição de bicicletas entre estações, ajudando a empresa a equilibrar oferta e demanda de forma mais eficiente.

**3.Dataset**

Dados públicos do desafio [Bike Sharing Demand](https://www.kaggle.com/c/bike-sharing-demand) do Kaggle, contendo registros horários de aluguéis entre janeiro de 2011 e dezembro de 2012.

**4.Estrutura do notebook**

1. **Bibliotecas e funções auxiliares**
2. **Importação dos dados**
3. **Descrição dos dados** — dimensões, tipos, valores nulos/duplicados, estatística descritiva
4. **Feature Engineering** — criação de variáveis (ano, mês, dia, hora), formulação e teste de hipóteses de negócio
5. **Filtragem de variáveis**
6. **Análise Exploratória de Dados (EDA)** — análises univariada, bivariada (validação de 13 hipóteses) e multivariada
7. **Preparação dos dados** — split temporal treino/teste, padronização (`StandardScaler`), transformação logarítmica e codificação cíclica (seno/cosseno) de variáveis temporais
8. **Feature Selection** — seleção de variáveis por importância via `RandomForestRegressor`
9. **Machine Learning** — comparação entre modelo de baseline (média), Regressão Linear, Regressão Linear com Elastic Net, Random Forest Regressor e XGBoost Regressor, avaliados com validação cruzada temporal (`TimeSeriesSplit`) e a métrica RMSLE
10. **Fine Tuning** — otimização bayesiana de hiperparâmetros do XGBoost com Optuna
11. **Modelo final** — treinamento do XGBoost com os melhores hiperparâmetros encontrados
12. **Interpretação dos resultados** — comparação de performance entre todos os modelos e análise dos erros do modelo final

**5.Principais resultados**

| Modelo | RMSLE |
|---|---|
| Baseline (média por hora) | 0,7230 |
| Regressão Linear (CV) | 0,9301 |
| Regressão Linear + Elastic Net (CV) | 0,9301 |
| Random Forest Regressor (CV) | 0,5236 |
| XGBoost Regressor (CV) | 0,5160 |
| **Modelo final (XGBoost tunado)** | **0,3397** |

**6.Tecnologias utilizadas**

- Python
- Pandas / NumPy
- Matplotlib / Seaborn
- Scikit-learn
- XGBoost
- Optuna

**7.Observações**

- Como o conjunto de teste original faz parte de uma competição do Kaggle (sem rótulos disponíveis), o próprio conjunto de treino foi dividido em treino/teste para avaliação do modelo.

**8.Próximos Passos**
- Season foi usada em código bruto. Uma melhoria futura seria testar One-hot-encoding ou codificação cíclica;
- Weather também foi utilizada em código bruto. Uma melhoria futura seria testar One-hot-encoding ou codificação cíclica.
