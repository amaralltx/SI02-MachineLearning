import pandas as pd
import json

def discretizar_atributo(serie, nome_atributo, n_bins=5):
    """
    Discretiza um atributo contínuo em categorias
    
    Retorna:
    - serie_discretizada: Serie com valores categóricos
    - bins_info: Informação sobre os bins (para documentação)
    """

    # Divide em bins com aproximadamente o mesmo número de exemplos
    discretizada, bins = pd.qcut(serie, q=n_bins, 
                                     labels=[f"{nome_atributo}_{i+1}" for i in range(n_bins)],
                                     retbins=True, duplicates='drop')
    
    # Guardar informação dos bins para análise futura
    bins_info = {
        'atributo': nome_atributo,
        'n_bins': n_bins,
        'intervalos': bins.tolist()
    }
    
    return discretizada, bins_info

def preparar_dataset_discretizado(X, y, config_discretizacao):
    """
    Prepara dataset com atributos discretizados
    
    config_discretizacao: dicionário com configuração para cada atributo
    Exemplo: {
        'qPA': {'n_bins': 5},
        'pulso': {'n_bins': 4},
        'respiracao': {'n_bins': 4}
    }
    """
    X_discretizado = pd.DataFrame()
    bins_informacao = {}
    
    for atributo in X.columns:
        config = config_discretizacao[atributo]
        X_discretizado[atributo], bins_informacao[atributo] = discretizar_atributo(
            X[atributo], 
            atributo, 
            n_bins=config['n_bins']
        )
    
    return X_discretizado, bins_informacao

