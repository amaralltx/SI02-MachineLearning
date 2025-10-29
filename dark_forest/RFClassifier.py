import numpy as np
from collections import Counter
from common.utils.tree_node import NoArvore
from common.utils.information_gain import calcular_ganho_informacao


class RFClassifier:
    """
    Implementação do algoritmo Random Forest (Dark Forest)
    
    O Dark Forest é um ensemble de árvores de decisão, onde cada árvore é treinada
    em um subconjunto aleatório dos dados (bootstrap) e considera apenas um subconjunto
    aleatório de atributos em cada divisão.
    """
    
    def __init__(self, n_arvores=10, max_profundidade=None, min_exemplos_divisao=2,
                 max_atributos=None, bootstrap=True, random_state=None):
        """
        Parâmetros:
        - n_arvores: número de árvores no ensemble
        - max_profundidade: profundidade máxima de cada árvore (None = sem limite)
        - min_exemplos_divisao: número mínimo de exemplos para fazer uma divisão
        - max_atributos: número máximo de atributos a considerar em cada divisão
                        (None = usa sqrt(n_features), 'all' = usa todos)
        - bootstrap: se True, usa amostragem com reposição para criar subconjuntos
        - random_state: seed para reprodutibilidade
        """
        self.n_arvores = n_arvores
        self.max_profundidade = max_profundidade
        self.min_exemplos_divisao = min_exemplos_divisao
        self.max_atributos = max_atributos
        self.bootstrap = bootstrap
        self.random_state = random_state
        
        # Árvores do ensemble
        self.arvores = []
        # Atributos disponíveis para cada árvore
        self.atributos_por_arvore = []
        # Estatísticas
        self.atributos_usados_totais = []
        
    def fit(self, X, y):
        """
        Treina o ensemble de árvores de decisão
        """
        # Resetar árvores
        self.arvores = []
        self.atributos_por_arvore = []
        self.atributos_usados_totais = []
        
        # Configurar random state
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        # Determinar número de atributos a usar em cada divisão
        n_features = X.shape[1]
        if self.max_atributos is None:
            # Padrão: raiz quadrada do número de atributos
            self.max_atributos_efetivo = max(1, int(np.sqrt(n_features)))
        elif self.max_atributos == 'all':
            self.max_atributos_efetivo = n_features
        else:
            self.max_atributos_efetivo = min(self.max_atributos, n_features)
        
        # Treinar cada árvore
        for i in range(self.n_arvores):
            # 1. Criar subconjunto dos dados (bootstrap ou todo dataset)
            if self.bootstrap:
                X_sample, y_sample = self._bootstrap_sample(X, y)
            else:
                X_sample, y_sample = X, y
            
            # 2. Construir árvore
            arvore = self._construir_arvore(X_sample, y_sample, 
                                           list(X.columns),
                                           profundidade=0)
            
            self.arvores.append(arvore)
        
        return self
    
    def _bootstrap_sample(self, X, y):
        """
        Cria uma amostra bootstrap (amostragem com reposição)
        """
        n_samples = len(y)
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        return X.iloc[indices].reset_index(drop=True), y.iloc[indices].reset_index(drop=True)
    
    def _selecionar_atributos_aleatorios(self, atributos_disponiveis):
        """
        Seleciona um subconjunto aleatório de atributos
        """
        n_disponiveis = len(atributos_disponiveis)
        n_selecionar = min(self.max_atributos_efetivo, n_disponiveis)
        
        if n_selecionar >= n_disponiveis:
            return atributos_disponiveis
        
        indices = np.random.choice(n_disponiveis, size=n_selecionar, replace=False)
        return [atributos_disponiveis[i] for i in indices]
    
    def _construir_arvore(self, X, y, atributos_disponiveis, profundidade):
        """
        Constrói uma árvore de decisão recursivamente (similar ao ID3)
        Mas com seleção aleatória de atributos em cada nó
        """
        # Classe majoritária neste nó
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
        
        # DIFERENÇA DO ID3: Selecionar subconjunto aleatório de atributos
        atributos_candidatos = self._selecionar_atributos_aleatorios(atributos_disponiveis)
        
        # ESCOLHER O MELHOR ATRIBUTO entre os candidatos selecionados
        melhor_atributo = None
        melhor_ganho = -float('inf')
        
        for atributo in atributos_candidatos:
            ganho, _, _ = calcular_ganho_informacao(X[atributo], y)
            if ganho > melhor_ganho:
                melhor_ganho = ganho
                melhor_atributo = atributo
        
        # Se não há ganho, retornar folha
        if melhor_ganho <= 0:
            return NoArvore(classe_majoritaria=classe_majoritaria, eh_folha=True,
                           profundidade=profundidade)
        
        # Registrar atributo usado
        if melhor_atributo not in self.atributos_usados_totais:
            self.atributos_usados_totais.append(melhor_atributo)
        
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
        Faz predições usando votação majoritária das árvores do ensemble
        """
        # Coletar predições de todas as árvores
        predicoes_todas_arvores = []
        
        for arvore in self.arvores:
            predicoes_arvore = []
            for idx in range(len(X)):
                exemplo = X.iloc[idx]
                predicao = self._prever_exemplo(exemplo, arvore)
                predicoes_arvore.append(predicao)
            predicoes_todas_arvores.append(predicoes_arvore)
        
        # Transpor para ter [exemplo][arvore]
        predicoes_todas_arvores = np.array(predicoes_todas_arvores).T
        
        # Votação majoritária para cada exemplo
        predicoes_finais = []
        for predicoes_exemplo in predicoes_todas_arvores:
            # Contar votos e escolher a classe mais votada
            voto = Counter(predicoes_exemplo).most_common(1)[0][0]
            predicoes_finais.append(voto)
        
        return np.array(predicoes_finais)
    
    def _prever_exemplo(self, exemplo, no):
        """
        Prediz a classe de um único exemplo percorrendo uma árvore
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
    
    def get_feature_importance(self):
        """
        Retorna a importância de cada atributo baseado na frequência de uso
        """
        if not self.atributos_usados_totais:
            return {}
        
        contagem = Counter(self.atributos_usados_totais)
        total = sum(contagem.values())
        
        importancia = {attr: count/total for attr, count in contagem.items()}
        return dict(sorted(importancia.items(), key=lambda x: x[1], reverse=True))
