import pandas as pd

# Carregar dados
def carregar_dados(caminho_arquivo):
    """
    Carrega o dataset de sinais vitais
    Formato: i, pSist, pDiast, qPA, pulso, respiracao, gravidade, classe
    """
    dados = pd.read_csv(caminho_arquivo, header=None)
    
    # Nomeia colunas
    dados.columns = ['i', 'pSist', 'pDiast', 'qPA', 'pulso', 
                     'respiracao', 'gravidade', 'classe']
    
    return dados

# Preparar features e labels
def preparar_features(dados):
    """
    Seleciona apenas os atributos relevantes: qPA, pulso e respiracao
    """
    # Atributos de entrada (features)
    X = dados[['qPA', 'pulso', 'respiracao']].copy()
    
    # Atributo de saída - CLASSE (para classificação)
    y_classe = dados['classe'].copy()
    
    # Atributo de saída - GRAVIDADE (para regressão)
    y_gravidade = dados['gravidade'].copy()
    
    return X, y_classe, y_gravidade

