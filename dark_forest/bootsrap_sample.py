import numpy as np

def criar_bootstrap_sample(X, y, random_state=None):
    """
    Cria uma amostra bootstrap (com reposição) do dataset
    
    Bootstrap significa amostrar COM REPOSIÇÃO:
    - Mesmo tamanho do dataset original
    - Alguns exemplos aparecem múltiplas vezes
    - Alguns exemplos não aparecem (ficam "out-of-bag")
    
    Retorna:
    - X_bootstrap, y_bootstrap: amostra para treino
    - X_oob, y_oob: exemplos "out-of-bag" para validação
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples = len(X)
    
    # Amostrar índices COM REPOSIÇÃO
    indices_bootstrap = np.random.choice(n_samples, size=n_samples, replace=True)
    
    # Criar amostra bootstrap
    X_bootstrap = X.iloc[indices_bootstrap].reset_index(drop=True)
    y_bootstrap = y.iloc[indices_bootstrap].reset_index(drop=True)
    
    # Identificar exemplos out-of-bag (não selecionados)
    indices_oob = np.setdiff1d(np.arange(n_samples), indices_bootstrap)
    X_oob = X.iloc[indices_oob].reset_index(drop=True)
    y_oob = y.iloc[indices_oob].reset_index(drop=True)
    
    return X_bootstrap, y_bootstrap, X_oob, y_oob
