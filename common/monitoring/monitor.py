import json
from typing import Any

PREFIX = "[MONITOR]"

def log(msg: str) -> None:
    """Log genérico de monitoramento."""
    print(f"{PREFIX} {msg}")


def show_dataframe(df, name: str = "DataFrame", n: int = 20) -> None:
    print(f"{PREFIX} {name}: {df.shape[0]} exemplos")
    try:
        print(df.head(n))
    except Exception:
        print(f"{PREFIX} (impossível imprimir {name})")


def show_features_info(X, y_classe) -> None:
    print(f"{PREFIX} Features shape: {X.shape}")
    try:
        uniques = list(y_classe.unique())
        print(f"{PREFIX} Classes únicas: {uniques}")
        print(f"{PREFIX} Distribuição das classes:\n{y_classe.value_counts().sort_index()}")
    except Exception:
        print(f"{PREFIX} (impossível obter info de classes)")


def show_discretized(X_disc) -> None:
    print("\n" + "="*70)
    print(f"{PREFIX} DADOS DISCRETIZADOS")
    print("="*70)
    try:
        print(X_disc.head(10))
    except Exception:
        print(f"{PREFIX} (impossível imprimir dados discretizados)")
    print(f"\n{PREFIX} Valores únicos por atributo:")
    try:
        for col in X_disc.columns:
            print(f"{PREFIX} {col}: {X_disc[col].unique()}")
    except Exception:
        print(f"{PREFIX} (impossível listar valores únicos)")


def save_bins(bins_info: Any, path: str = 'bins_configuracao.json') -> None:
    try:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(bins_info, f, indent=2, ensure_ascii=False)
        print(f"{PREFIX} bins salvos em: {path}")
    except Exception as e:
        print(f"{PREFIX} falha ao salvar bins em {path}: {e}")


def show_entropy(ent: float) -> None:
    print("\n" + "="*70)
    print(f"{PREFIX} TESTE: CÁLCULO DE ENTROPIA")
    print("="*70)
    print(f"{PREFIX} Entropia do dataset completo: {ent:.4f}")
    print(f"{PREFIX} Interpretação: Quanto maior a entropia, mais 'misturadas' estão as classes")


def show_gain_result(atributo: str, ganho: float, H_antes: float, H_depois: float) -> None:
    print("\n" + "="*70)
    print(f"{PREFIX} TESTE: GANHO DE INFORMAÇÃO PARA ATRIBUTO: {atributo}")
    print("="*70)
    print(f"{PREFIX}  Entropia antes: {H_antes:.4f}")
    print(f"{PREFIX}  Entropia depois: {H_depois:.4f}")
    print(f"{PREFIX}  Ganho de Informação: {ganho:.4f}")


def print_line(msg: str) -> None:
    """Usado por outras partes do código (ex.: imprimir árvore)."""
    print(f"{PREFIX} {msg}")


def show_split_info(n_train: int, n_test: int) -> None:
    print("\n" + "="*70)
    print(f"{PREFIX} DIVISÃO DOS DADOS")
    print("="*70)
    print(f"{PREFIX} Treino: {n_train} exemplos")
    print(f"{PREFIX} Teste: {n_test} exemplos")


def show_training_start() -> None:
    print("\n" + "="*70)
    print(f"{PREFIX} TREINAMENTO DO MODELO ID3")
    print("="*70)


def show_training_success(atributos_usados) -> None:
    print(f"{PREFIX} [OK] Modelo treinado com sucesso!")
    try:
        print(f"{PREFIX} Atributos usados: {atributos_usados}")
    except Exception:
        pass

def show_results_set(name: str, accuracy: float) -> None:
    print("\n" + "="*70)
    print(f"{PREFIX} RESULTADOS NO CONJUNTO DE {name.upper()}")
    print("="*70)
    print(f"{PREFIX} Acurácia: {accuracy:.4f} ({accuracy*100:.2f}%)")


def show_confusion_matrix(classes, matriz) -> None:
    print("\n" + "Matriz de Confusão:")
    print(f"{PREFIX} Classes: {classes}")
    try:
        print(matriz)
    except Exception:
        print_line("(impossível imprimir matriz de confusão)")

def imprimir_arvore(self, no=None, prefixo="", eh_ultimo=True):
        """
        Imprime a árvore de forma legível
        """
        if no is None:
            no = self.arvore

        if no is None:
            print_line("Árvore vazia")
            return
        
        # Símbolo de conexão
        conector = "└── " if eh_ultimo else "├── "
        
        if no.eh_folha:
            print_line(f"{prefixo}{conector}FOLHA: Classe = {no.classe_majoritaria}")
        else:
            print_line(f"{prefixo}{conector}DECISÃO: {no.atributo}?")
            
            # Preparar prefixo para filhos
            if eh_ultimo:
                novo_prefixo = prefixo + "    "
            else:
                novo_prefixo = prefixo + "│   "
            
            # Imprimir cada filho
            valores = list(no.filhos.keys())
            for i, valor in enumerate(valores):
                eh_ultimo_filho = (i == len(valores) - 1)
                print_line(f"{novo_prefixo}{'└' if eh_ultimo_filho else '├'}── Valor = {valor}")
                self.imprimir_arvore(no.filhos[valor], 
                                    novo_prefixo + ("    " if eh_ultimo_filho else "│   "),
                                    eh_ultimo_filho)