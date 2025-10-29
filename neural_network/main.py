import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

# Ajustar path para importar módulos ANTES de qualquer import local
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Importar módulos comuns (reutilização!)
from neural_network.NNClassifier import NNClassifier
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
    show_results_set,
    show_confusion_matrix
)

print("="*70)
print(" REDE NEURAL ARTIFICIAL - Multilayer Perceptron ")
print("="*70)

# Carregar dados
dados_treino = carregar_dados('dataset/treino_sinais_vitais_com_label.txt')
show_dataframe(dados_treino, name='Dataset')

# Preparar features e labels
X, y_classe, y_gravidade = preparar_features(dados_treino)
show_features_info(X, y_classe)

# Para redes neurais, vamos usar os dados CONTÍNUOS (não discretizados)
# Mas vamos normalizar para [0, 1] para melhor convergência
print("\n" + "="*70)
print("[NEURAL NETWORK] NORMALIZAÇÃO DOS DADOS")
print("="*70)

# Normalização Min-Max para cada atributo
X_normalized = X.copy()
for col in X.columns:
    min_val = X[col].min()
    max_val = X[col].max()
    X_normalized[col] = (X[col] - min_val) / (max_val - min_val)
    print(f"[NEURAL NETWORK] {col}: [{min_val:.2f}, {max_val:.2f}] -> [0.00, 1.00]")

print(f"[NEURAL NETWORK] Dados normalizados com sucesso!")

# Testar Entropia (mesmo conceito se aplica)
entropia_inicial = calcular_entropia(y_classe)
show_entropy(entropia_inicial)

# Dividir dados
X_treino, X_teste, y_treino, y_teste = dividir_treino_teste(
    X_normalized, y_classe, proporcao_teste=0.2, random_state=42
)
show_split_info(len(X_treino), len(X_teste))

# TREINAR A REDE NEURAL
print("\n" + "="*70)
print("[NEURAL NETWORK] TREINANDO REDE NEURAL")
print("="*70)

# Configuração da rede neural
hidden_size = 20       # Neurônios na camada oculta
learning_rate = 0.5    # Taxa de aprendizado
epochs = 200           # Número de épocas
activation = 'sigmoid' # Função de ativação

print(f"[NEURAL NETWORK] Configuração:")
print(f"  - Arquitetura: {X_treino.shape[1]} -> {hidden_size} -> {len(y_classe.unique())} neurônios")
print(f"  - Taxa de aprendizado: {learning_rate}")
print(f"  - Épocas: {epochs}")
print(f"  - Função de ativação: {activation}")
print(f"  - Algoritmo: Backpropagation + Gradiente Descendente")

modelo_nn = NNClassifier(
    hidden_size=hidden_size,
    learning_rate=learning_rate,
    epochs=epochs,
    activation=activation,
    random_state=42
)

print("\n[NEURAL NETWORK] Iniciando treinamento...")
modelo_nn.fit(X_treino, y_treino)

print(f"\n[NEURAL NETWORK] Treinamento concluído!")
print(f"[NEURAL NETWORK] Parâmetros da rede: {modelo_nn.get_params()}")

# AVALIAR NO CONJUNTO DE TREINO
y_pred_treino = modelo_nn.predict(X_treino)
acuracia_treino = calcular_acuracia(y_treino, y_pred_treino)
show_results_set('treino', acuracia_treino)

# AVALIAR NO CONJUNTO DE TESTE
y_pred_teste = modelo_nn.predict(X_teste)
acuracia_teste = calcular_acuracia(y_teste, y_pred_teste)
show_results_set('teste', acuracia_teste)

# MATRIZ DE CONFUSÃO
classes = sorted(y_classe.unique())
matriz = matriz_confusao(y_teste, y_pred_teste, classes)
show_confusion_matrix(classes, matriz)

# VISUALIZAR CURVA DE APRENDIZADO
print("\n" + "="*70)
print("[NEURAL NETWORK] CURVA DE APRENDIZADO")
print("="*70)

try:
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(modelo_nn.loss_history) + 1), modelo_nn.loss_history, 'b-', linewidth=2)
    plt.xlabel('Época', fontsize=12)
    plt.ylabel('Loss (Cross-Entropy)', fontsize=12)
    plt.title('Curva de Aprendizado - Rede Neural', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('resultados/neural_network/neural_network_loss_curve.png', dpi=150)
    print("[NEURAL NETWORK] Curva de aprendizado salva em: resultados/neural_network/neural_network_loss_curve.png")
    plt.close()
except Exception as e:
    print(f"[AVISO] Não foi possível gerar o gráfico: {e}")

# ANÁLISE DOS PESOS
print("\n" + "="*70)
print("[NEURAL NETWORK] ANÁLISE DOS PESOS")
print("="*70)

print(f"[NEURAL NETWORK] Pesos W1 (entrada -> oculta): shape {modelo_nn.W1.shape}")
print(f"  - Média: {np.mean(modelo_nn.W1):.4f}")
print(f"  - Desvio padrão: {np.std(modelo_nn.W1):.4f}")
print(f"  - Min: {np.min(modelo_nn.W1):.4f}, Max: {np.max(modelo_nn.W1):.4f}")

print(f"\n[NEURAL NETWORK] Pesos W2 (oculta -> saída): shape {modelo_nn.W2.shape}")
print(f"  - Média: {np.mean(modelo_nn.W2):.4f}")
print(f"  - Desvio padrão: {np.std(modelo_nn.W2):.4f}")
print(f"  - Min: {np.min(modelo_nn.W2):.4f}, Max: {np.max(modelo_nn.W2):.4f}")

# IMPORTÂNCIA DOS ATRIBUTOS (análise dos pesos da primeira camada)
print("\n" + "="*70)
print("[NEURAL NETWORK] IMPORTÂNCIA DOS ATRIBUTOS")
print("="*70)

# Calcular importância baseada na magnitude dos pesos
importancia = {}
for i, col in enumerate(X.columns):
    # Soma da magnitude absoluta dos pesos conectados a este atributo
    peso_total = np.sum(np.abs(modelo_nn.W1[i, :]))
    importancia[col] = peso_total

# Normalizar para soma = 1
total_importancia = sum(importancia.values())
importancia_norm = {k: v/total_importancia for k, v in importancia.items()}

# Ordenar por importância
importancia_sorted = dict(sorted(importancia_norm.items(), key=lambda x: x[1], reverse=True))

for attr, imp in importancia_sorted.items():
    print(f"  {attr}: {imp:.4f} ({imp*100:.2f}%)")

print("\n" + "="*70)
print("[NEURAL NETWORK] EXECUÇÃO CONCLUÍDA")
print("="*70)

# Salvar resultados
resultado = {
    'modelo': 'Neural Network',
    'arquitetura': f"{X_treino.shape[1]}-{hidden_size}-{len(classes)}",
    'activation': activation,
    'learning_rate': learning_rate,
    'epochs': epochs,
    'acuracia_treino': float(acuracia_treino),
    'acuracia_teste': float(acuracia_teste),
    'loss_final': float(modelo_nn.loss_history[-1]),
    'importancia_atributos': importancia_sorted
}

with open('resultados/neural_network/neural_network_results.json', 'w') as f:
    json.dump(resultado, f, indent=4)

print(f"[NEURAL NETWORK] Resultados salvos em: resultados/neural_network/neural_network_results.json")
