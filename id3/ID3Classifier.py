
import numpy as np
from collections import Counter
from common.utils.tree_node import NoArvore
from common.utils.information_gain import calcular_ganho_informacao

class ID3Classifier:
    """
    Implementação do algoritmo ID3
    """
    def __init__(self, max_profundidade=None, min_exemplos_divisao=2):
        """
        Parâmetros:
        - max_profundidade: profundidade máxima da árvore (None = sem limite)
        - min_exemplos_divisao: número mínimo de exemplos para fazer uma divisão
        """
        self.max_profundidade = max_profundidade
        self.min_exemplos_divisao = min_exemplos_divisao
        self.arvore = None
        self.atributos_usados = []
    
    def fit(self, X, y):
        """
        Treina a árvore de decisão usando o algoritmo ID3
        """
        # Resetar árvore
        self.arvore = None
        self.atributos_usados = []
        
        # Construir árvore recursivamente
        atributos_disponiveis = list(X.columns)
        self.arvore = self._construir_arvore(X, y, atributos_disponiveis, 
                                             profundidade=0)
        
        return self
    
    def _construir_arvore(self, X, y, atributos_disponiveis, profundidade):
        """
        Constrói a árvore recursivamente usando o algoritmo ID3
        """
        # Classe majoritária neste nó (para casos de empate ou nó folha)
        classe_majoritaria = Counter(y).most_common(1)[0][0]
        
        # CRITÉRIO DE PARADA 1: Todos exemplos da mesma classe
        if len(y.unique()) == 1:
            return NoArvore(classe_majoritaria=y.iloc[0], eh_folha=True,
                           profundidade=profundidade)
        
        # CRITÉRIO DE PARADA 2: Não há mais atributos
        if len(atributos_disponiveis) == 0:
            return NoArvore(classe_majoritaria=classe_majoritaria, eh_folha=True,
                           profundidade=profundidade)
        
        # CRITÉRIO DE PARADA 3: Profundidade máxima atingida
        if self.max_profundidade is not None and profundidade >= self.max_profundidade:
            return NoArvore(classe_majoritaria=classe_majoritaria, eh_folha=True,
                           profundidade=profundidade)
        
        # CRITÉRIO DE PARADA 4: Poucos exemplos
        if len(y) < self.min_exemplos_divisao:
            return NoArvore(classe_majoritaria=classe_majoritaria, eh_folha=True,
                           profundidade=profundidade)
        
        # ESCOLHER O MELHOR ATRIBUTO baseado em ganho de informação
        melhor_atributo = None
        melhor_ganho = -float('inf')
        
        for atributo in atributos_disponiveis:
            ganho, _, _ = calcular_ganho_informacao(X[atributo], y)
            if ganho > melhor_ganho:
                melhor_ganho = ganho
                melhor_atributo = atributo
        
        # Se não há ganho, retornar folha
        if melhor_ganho <= 0:
            return NoArvore(classe_majoritaria=classe_majoritaria, eh_folha=True,
                           profundidade=profundidade)
        
        # Registrar atributo usado
        if melhor_atributo not in self.atributos_usados:
            self.atributos_usados.append(melhor_atributo)
        
        # CRIAR NÓ INTERNO com o melhor atributo
        no = NoArvore(atributo=melhor_atributo, 
                     classe_majoritaria=classe_majoritaria,
                     profundidade=profundidade)
        
        # Remover atributo da lista de disponíveis
        novos_atributos_disponiveis = [a for a in atributos_disponiveis 
                                       if a != melhor_atributo]
        
        # DIVIDIR dataset e criar subárvores para cada valor do atributo
        valores_atributo = X[melhor_atributo].unique()
        
        for valor in valores_atributo:
            # Filtrar exemplos com este valor
            mascara = X[melhor_atributo] == valor
            X_subconjunto = X[mascara]
            y_subconjunto = y[mascara]
            
            # Construir subárvore recursivamente
            if len(y_subconjunto) > 0:
                no.filhos[valor] = self._construir_arvore(
                    X_subconjunto, y_subconjunto,
                    novos_atributos_disponiveis,
                    profundidade + 1
                )
            else:
                # Se não houver exemplos, criar folha com classe majoritária
                no.filhos[valor] = NoArvore(classe_majoritaria=classe_majoritaria,
                                            eh_folha=True,
                                            profundidade=profundidade + 1)
        
        return no
    
    def predict(self, X):
        """
        Faz predições para um conjunto de exemplos
        """
        
        predicoes = []
        for idx in range(len(X)):
            exemplo = X.iloc[idx]
            predicao = self._prever_exemplo(exemplo, self.arvore)
            predicoes.append(predicao)
        
        return np.array(predicoes)
    
    def _prever_exemplo(self, exemplo, no):
        """
        Prediz a classe de um único exemplo percorrendo a árvore
        """
        # Se chegou em folha, retornar classe
        if no.eh_folha:
            return no.classe_majoritaria
        
        # Obter valor do atributo de decisão neste nó
        valor_atributo = exemplo[no.atributo]
        
        # Se o valor não foi visto no treino, retornar classe majoritária
        if valor_atributo not in no.filhos:
            return no.classe_majoritaria
        
        # Seguir para o filho correspondente
        return self._prever_exemplo(exemplo, no.filhos[valor_atributo])
    
