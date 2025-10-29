from collections import Counter
import math

def calcular_entropia(y):
    """
    Calcula a entropia de um conjunto de rótulos
    
    Fórmula: H(S) = -Σ(p_i * log2(p_i))
    onde p_i é a proporção da classe i
    
    Parâmetros:
    - y: array ou Series com os rótulos das classes
    
    Retorna:
    - entropia: valor float entre 0 e log2(n_classes)
    """
    if len(y) == 0:
        return 0
    
    # Contar frequência de cada classe
    contagem = Counter(y)
    total = len(y)
    
    # Calcular entropia
    entropia = 0.0
    for classe, freq in contagem.items():
        p_i = freq / total
        if p_i > 0:  # Evitar log(0)
            entropia -= p_i * math.log2(p_i)
    
    return entropia

