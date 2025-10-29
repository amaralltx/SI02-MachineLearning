import numpy as np


def calcular_acuracia(y_real, y_predito):
    """Calcula a acurácia"""
    # Acurácia = (n_acertos) / (n_total)
    return np.sum(y_real == y_predito) / len(y_real)

def matriz_confusao(y_real, y_predito, classes):
    """Cria matriz de confusão"""
    n_classes = len(classes)
    matriz = np.zeros((n_classes, n_classes), dtype=int)
    
    # Preencher matriz com contagens
    for real, pred in zip(y_real, y_predito):
        i = list(classes).index(real)
        j = list(classes).index(pred)
        matriz[i, j] += 1
    
    return matriz
