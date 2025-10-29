import numpy as np

def dividir_treino_teste(X, y, proporcao_teste=0.2, random_state=42):
    """
    Divide dados em treino e teste
    """
    np.random.seed(random_state)
    
    # Embaralhar índices
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    
    # Calcular ponto de divisão
    n_teste = int(len(X) * proporcao_teste)
    
    # Dividir
    indices_teste = indices[:n_teste]
    indices_treino = indices[n_teste:]
    
    # Retornar subsets
    X_treino = X.iloc[indices_treino].reset_index(drop=True)
    X_teste = X.iloc[indices_teste].reset_index(drop=True)
    y_treino = y.iloc[indices_treino].reset_index(drop=True)
    y_teste = y.iloc[indices_teste].reset_index(drop=True)
    
    return X_treino, X_teste, y_treino, y_teste

