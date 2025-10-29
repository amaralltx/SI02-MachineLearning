import os
import sys
import json
from collections import Counter

# Ajustar path para importar módulos ANTES de qualquer import local
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Importar módulos comuns
from dark_forest.RFClassifier import RFClassifier
from common.training.metrics import calcular_acuracia, matriz_confusao
from common.training.divide import dividir_treino_teste
from common.utils.entropy import calcular_entropia
from common.utils.load_dataset import carregar_dados, preparar_features
from common.utils.categorize import preparar_dataset_discretizado
from common.utils.information_gain import calcular_ganho_informacao
# Módulo de monitoramento (centraliza os logs)
from common.monitoring.monitor import (
    show_dataframe,
    show_features_info,
    show_discretized,
    save_bins,
    show_entropy,
    show_gain_result,
    show_split_info,
    show_training_start,
    show_training_success,
    show_results_set,
    show_confusion_matrix
)
# Módulo de visualização (graphviz)
from common.visualization.tree_visualizer import visualizar_arvore

print("="*70)
print(" DARK FOREST - Random Forest Classifier ")
print("="*70)

# Carregar dados
dados_treino = carregar_dados('dataset/treino_sinais_vitais_com_label.txt')
show_dataframe(dados_treino, name='Dataset')

# Preparar features e labels
X, y_classe, y_gravidade = preparar_features(dados_treino)
show_features_info(X, y_classe)

# Configuração inicial de discretização (mesma do ID3 para comparação)
config_disc = {
    'qPA': {'n_bins': 5},
    'pulso': {'n_bins': 4},
    'respiracao': {'n_bins': 4}
}

# Discretizar atributos
X_disc, bins_info = preparar_dataset_discretizado(X, y_classe, config_disc)

show_discretized(X_disc)

# Salva informação dos bins para análise futura
save_bins(bins_info, path='resultados/dark_forest/bins_configuracao_rf.json')

# Testar Entropia
entropia_inicial = calcular_entropia(y_classe)
show_entropy(entropia_inicial)

# Testar o Ganho de Informação
for atributo in X_disc.columns:
    ganho, H_antes, H_depois = calcular_ganho_informacao(X_disc[atributo], y_classe)
    show_gain_result(atributo, ganho, H_antes, H_depois)

# Dividir dados
X_treino, X_teste, y_treino, y_teste = dividir_treino_teste(
    X_disc, y_classe, proporcao_teste=0.2, random_state=42
)
show_split_info(len(X_treino), len(X_teste))


# TREINAR O MODELO RANDOM FOREST
print("\n" + "="*70)
print("[DARK FOREST] TREINANDO RANDOM FOREST")
print("="*70)

# Configuração do Random Forest
n_arvores = 50  # Número de árvores no ensemble
max_prof = 5    # Profundidade máxima de cada árvore
max_attr = None # None = sqrt(n_features), 'all' = todos os atributos

print(f"[DARK FOREST] Configuração:")
print(f"  - Número de árvores: {n_arvores}")
print(f"  - Profundidade máxima: {max_prof}")
print(f"  - Max atributos por divisão: {max_attr if max_attr else 'sqrt(n_features)'}")
print(f"  - Bootstrap: True")

modelo_rf = RFClassifier(
    n_arvores=n_arvores,
    max_profundidade=max_prof,
    min_exemplos_divisao=5,
    max_atributos=max_attr,
    bootstrap=True,
    random_state=42
)

modelo_rf.fit(X_treino, y_treino)

print(f"[DARK FOREST] Treinamento concluído!")
print(f"[DARK FOREST] Árvores criadas: {len(modelo_rf.arvores)}")
print(f"[DARK FOREST] Atributos usados (todos): {modelo_rf.atributos_usados_totais}")

# AVALIAR NO CONJUNTO DE TREINO
y_pred_treino = modelo_rf.predict(X_treino)
acuracia_treino = calcular_acuracia(y_treino, y_pred_treino)
show_results_set('treino', acuracia_treino)

# AVALIAR NO CONJUNTO DE TESTE
y_pred_teste = modelo_rf.predict(X_teste)
acuracia_teste = calcular_acuracia(y_teste, y_pred_teste)
show_results_set('teste', acuracia_teste)

# MATRIZ DE CONFUSÃO
classes = sorted(y_classe.unique())
matriz = matriz_confusao(y_teste, y_pred_teste, classes)
show_confusion_matrix(classes, matriz)

# IMPORTÂNCIA DOS ATRIBUTOS
print("\n" + "="*70)
print("[DARK FOREST] IMPORTÂNCIA DOS ATRIBUTOS")
print("="*70)
importancia = modelo_rf.get_feature_importance()
for attr, imp in importancia.items():
    print(f"  {attr}: {imp:.4f} ({imp*100:.2f}%)")

# VISUALIZAR ALGUMAS ÁRVORES DO ENSEMBLE
print("\n" + "="*70)
print("[DARK FOREST] VISUALIZANDO ÁRVORES DO ENSEMBLE")
print("="*70)

# Visualizar as 3 primeiras árvores como exemplo
n_visualizar = min(3, len(modelo_rf.arvores))
print(f"[DARK FOREST] Gerando visualização de {n_visualizar} árvores...")

for i in range(n_visualizar):
    # Criar um objeto temporário com interface similar ao ID3Classifier
    class ArvoreWrapper:
        def __init__(self, arvore):
            self.arvore = arvore
    
    wrapper = ArvoreWrapper(modelo_rf.arvores[i])
    visualizar_arvore(
        wrapper,
        nome_arquivo=f'resultados/dark_forest/dark_forest_arvore_{i+1}',
        formato='png',
        ver_imagem=False
    )

print(f"[DARK FOREST] Árvores salvas em: resultados/dark_forest/dark_forest_arvore_*.png")

print("\n" + "="*70)
print("[DARK FOREST] EXECUÇÃO CONCLUÍDA")
print("="*70)
