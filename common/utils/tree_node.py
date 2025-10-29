class NoArvore:
    """
    Representa um nó na árvore de decisão
    """
    def __init__(self, atributo=None, valor=None, classe_majoritaria=None, 
                 filhos=None, eh_folha=False, profundidade=0):
        
        self.atributo = atributo # nome do atributo usado para dividir neste nó
        self.valor = valor # valor do atributo que leva a este nó
        self.classe_majoritaria = classe_majoritaria # classe majoritária neste nó
        self.filhos = filhos if filhos is not None else {} # filhos do nó
        self.eh_folha = eh_folha # indica se é nó folha
        self.profundidade = profundidade # profundidade do nó na árvore
    
    def __repr__(self):
        if self.eh_folha:
            return f"Folha(classe={self.classe_majoritaria})"
        return f"No(atributo={self.atributo}, filhos={len(self.filhos)})"
