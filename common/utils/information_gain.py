from common.utils.entropy import calcular_entropia

def calcular_ganho_informacao(X_atributo, y):
    """
    Calcula o ganho de informação ao dividir o dataset por um atributo
    
    Fórmula: IG(S, A) = H(S) - Σ(|S_v|/|S| * H(S_v))
    onde:
    - H(S) é a entropia antes da divisão
    - S_v são os subconjuntos criados para cada valor v do atributo A
    - |S_v|/|S| é a proporção de exemplos no subconjunto v
    
    Parâmetros:
    - X_atributo: Series com os valores de um atributo específico
    - y: Series com os rótulos das classes
    
    Retorna:
    - ganho: valor float do ganho de informação
    - entropia_antes: entropia antes da divisão
    - entropia_depois: entropia ponderada depois da divisão
    """
    # Entropia antes da divisão
    entropia_antes = calcular_entropia(y)
    
    # Calcular entropia ponderada após divisão
    valores_atributo = X_atributo.unique()
    total_exemplos = len(y)
    entropia_depois = 0.0
    
    for valor in valores_atributo:
        # Filtrar exemplos com este valor do atributo
        mascara = X_atributo == valor
        y_subconjunto = y[mascara]
        
        # Peso proporcional ao tamanho do subconjunto
        peso = len(y_subconjunto) / total_exemplos
        
        # Entropia do subconjunto
        entropia_subconjunto = calcular_entropia(y_subconjunto)
        
        # Acumular entropia ponderada
        entropia_depois += peso * entropia_subconjunto
    
    # Ganho de informação
    ganho = entropia_antes - entropia_depois
    
    return ganho, entropia_antes, entropia_depois