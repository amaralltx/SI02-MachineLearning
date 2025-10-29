"""
Módulo para visualização da árvore de decisão ID3 usando graphviz.
Gera gráficos em formato PNG, PDF ou outros formatos suportados.
"""

# Import condicional de graphviz (opcional)
try:
    from graphviz import Digraph
except ImportError:
    Digraph = None


def visualizar_arvore(modelo_id3, nome_arquivo='arvore_id3', formato='png', ver_imagem=True):
    """
    Gera visualização gráfica da árvore de decisão ID3.
    
    Parâmetros:
    - modelo_id3: instância treinada de ID3Classifier com atributo .arvore
    - nome_arquivo: nome base do arquivo de saída (sem extensão)
    - formato: formato de saída ('png', 'pdf', 'svg', etc.)
    - ver_imagem: se True, tenta abrir a imagem automaticamente após gerar
    
    Retorna:
    - caminho do arquivo gerado (string) ou None se falhar
    """
    if Digraph is None:
        print("[ERRO] graphviz não está instalado. Execute: pip install graphviz")
        print("       Também é necessário instalar o executável Graphviz: https://graphviz.org/download/")
        return None
    
    if modelo_id3.arvore is None:
        print("[ERRO] Árvore não foi treinada. Execute fit() primeiro.")
        return None
    
    # Criar objeto Digraph
    dot = Digraph(comment='Árvore de Decisão ID3', format=formato)
    dot.attr(rankdir='TB')  # Top to Bottom
    dot.attr('node', shape='box', style='rounded,filled', fontname='Arial')
    
    # Contador global para IDs únicos de nós
    contador = {'valor': 0}
    
    def adicionar_no(no, parent_id=None, edge_label=None):
        """Adiciona nó recursivamente ao grafo."""
        node_id = f'node{contador["valor"]}'
        contador['valor'] += 1
        
        if no.eh_folha:
            # Nó folha: verde claro
            label = f"Classe: {no.classe_majoritaria}"
            dot.node(node_id, label, fillcolor='lightgreen', fontsize='12')
        else:
            # Nó de decisão: azul claro
            label = f"{no.atributo}?"
            dot.node(node_id, label, fillcolor='lightblue', fontsize='12', fontcolor='black')
            
            # Adicionar filhos
            for valor, filho in no.filhos.items():
                filho_id = adicionar_no(filho, parent_id=node_id, edge_label=str(valor))
                # Aresta rotulada com o valor do atributo
                dot.edge(node_id, filho_id, label=str(valor), fontsize='10')
        
        # Conectar ao pai
        if parent_id is not None and edge_label is not None:
            pass  # já conectado acima
        
        return node_id
    
    # Construir árvore a partir da raiz
    adicionar_no(modelo_id3.arvore)
    
    # Renderizar e salvar
    try:
        caminho = dot.render(nome_arquivo, cleanup=True, view=ver_imagem)
        print(f"[VISUALIZER] Árvore salva em: {caminho}")
        return caminho
    except Exception as e:
        print(f"[ERRO] Falha ao gerar visualização: {e}")
        print("       Verifique se o executável Graphviz está instalado e no PATH do sistema.")
        return None


def exportar_dot(modelo_id3, nome_arquivo='arvore_id3.dot'):
    """
    Exporta a árvore em formato .dot (texto) para inspeção ou edição manual.
    
    Parâmetros:
    - modelo_id3: instância treinada de ID3Classifier
    - nome_arquivo: nome do arquivo .dot de saída
    
    Retorna:
    - caminho do arquivo gerado ou None se falhar
    """
    if Digraph is None:
        print("[ERRO] graphviz não está instalado.")
        return None
    
    if modelo_id3.arvore is None:
        print("[ERRO] Árvore não foi treinada.")
        return None
    
    dot = Digraph(comment='Árvore ID3', format='dot')
    dot.attr(rankdir='TB')
    dot.attr('node', shape='box', style='rounded')
    
    contador = {'valor': 0}
    
    def adicionar_no(no, parent_id=None, edge_label=None):
        node_id = f'node{contador["valor"]}'
        contador['valor'] += 1
        
        if no.eh_folha:
            label = f"Classe: {no.classe_majoritaria}"
            dot.node(node_id, label)
        else:
            label = f"{no.atributo}?"
            dot.node(node_id, label)
            for valor, filho in no.filhos.items():
                filho_id = adicionar_no(filho, parent_id=node_id, edge_label=str(valor))
                dot.edge(node_id, filho_id, label=str(valor))
        
        return node_id
    
    adicionar_no(modelo_id3.arvore)
    
    try:
        dot.save(nome_arquivo)
        print(f"[VISUALIZER] Arquivo .dot salvo em: {nome_arquivo}")
        return nome_arquivo
    except Exception as e:
        print(f"[ERRO] Falha ao exportar .dot: {e}")
        return None


if __name__ == "__main__":
    print("Módulo de visualização para árvore ID3.")
    print("Use: visualizar_arvore(modelo_id3) após treinar o modelo.")
    if Digraph is None:
        print("\n[AVISO] graphviz não detectado. Instale com:")
        print("  pip install graphviz")
        print("  E baixe o executável em: https://graphviz.org/download/")
