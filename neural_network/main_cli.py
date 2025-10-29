import os
import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Ajustar path para importar módulos
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Importar módulos comuns
from neural_network.NNClassifier import NNClassifier
from common.training.metrics import calcular_acuracia, matriz_confusao
from common.training.divide import dividir_treino_teste
from common.utils.entropy import calcular_entropia
from common.utils.load_dataset import carregar_dados, preparar_features
from common.monitoring.monitor import (
    show_dataframe,
    show_features_info,
    show_entropy,
    show_split_info,
    show_results_set,
    show_confusion_matrix
)

def parse_args():
    """Parse argumentos da linha de comando"""
    parser = argparse.ArgumentParser(
        description='Treinar Rede Neural (MLP) para classificação de sinais vitais',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python neural_network/main_cli.py
  python neural_network/main_cli.py --hidden-size 30 --epochs 300
  python neural_network/main_cli.py --learning-rate 0.1 --epochs 500
  python neural_network/main_cli.py --hidden-size 50 --learning-rate 0.01 --epochs 1000
        """
    )
    
    # Parâmetros do dataset
    parser.add_argument('--dataset', type=str, 
                        default='dataset/treino_sinais_vitais_com_label.txt',
                        help='Caminho para o arquivo de dados (default: dataset/treino_sinais_vitais_com_label.txt)')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Proporção dos dados para teste (default: 0.2)')
    parser.add_argument('--random-state', type=int, default=42,
                        help='Seed para reprodutibilidade (default: 42)')
    
    # Parâmetros da rede neural
    parser.add_argument('--hidden-size', type=int, default=20,
                        help='Número de neurônios na camada oculta (default: 20)')
    parser.add_argument('--learning-rate', type=float, default=0.5,
                        help='Taxa de aprendizado (default: 0.5)')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Número de épocas de treinamento (default: 200)')
    parser.add_argument('--activation', type=str, default='relu',
                        choices=['relu', 'sigmoid'],
                        help='Função de ativação da camada oculta (default: relu)')
    
    # Parâmetros de saída
    parser.add_argument('--output-dir', type=str, default='resultados/neural_network',
                        help='Diretório para salvar resultados (default: resultados/neural_network)')
    parser.add_argument('--no-plot', action='store_true',
                        help='Não gerar gráfico de curva de loss')
    
    return parser.parse_args()

def main():
    # Parse argumentos
    args = parse_args()
    
    print("="*70)
    print(" REDE NEURAL ARTIFICIAL - Multilayer Perceptron ")
    print("="*70)
    print(f"\nParâmetros de treinamento:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Test size: {args.test_size}")
    print(f"  Random state: {args.random_state}")
    print(f"  Hidden size: {args.hidden_size}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Activation: {args.activation}")
    print(f"  Output dir: {args.output_dir}")
    print("="*70)
    
    # Criar diretório de saída se não existir
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Carregar dados
    dados_treino = carregar_dados(args.dataset)
    show_dataframe(dados_treino, name='Dataset')

    # Preparar features e labels
    X, y_classe, y_gravidade = preparar_features(dados_treino)
    show_features_info(X, y_classe)

    # Normalização Min-Max para redes neurais
    print("\n" + "="*70)
    print("[NEURAL NETWORK] NORMALIZAÇÃO DOS DADOS")
    print("="*70)

    X_normalized = X.copy()
    normalization_params = {}
    
    for col in X.columns:
        min_val = X[col].min()
        max_val = X[col].max()
        X_normalized[col] = (X[col] - min_val) / (max_val - min_val)
        normalization_params[col] = {'min': float(min_val), 'max': float(max_val)}
        print(f"[NEURAL NETWORK] {col}: [{min_val:.2f}, {max_val:.2f}] -> [0.00, 1.00]")

    print(f"[NEURAL NETWORK] Dados normalizados com sucesso!")

    # Entropia
    entropia_inicial = calcular_entropia(y_classe)
    show_entropy(entropia_inicial)

    # Dividir dados
    X_treino, X_teste, y_treino, y_teste = dividir_treino_teste(
        X_normalized, y_classe, proporcao_teste=args.test_size, random_state=args.random_state
    )
    show_split_info(len(X_treino), len(X_teste))

    # TREINAR A REDE NEURAL
    print("\n" + "="*70)
    print("[NEURAL NETWORK] TREINANDO REDE NEURAL")
    print("="*70)

    input_size = X_treino.shape[1]
    output_size = len(y_classe.unique())
    
    print(f"[NEURAL NETWORK] Arquitetura: {input_size} -> {args.hidden_size} -> {output_size}")
    print(f"[NEURAL NETWORK] Learning rate: {args.learning_rate}")
    print(f"[NEURAL NETWORK] Épocas: {args.epochs}")
    print(f"[NEURAL NETWORK] Ativação: {args.activation}")
    print("="*70)

    modelo_nn = NNClassifier(
        hidden_size=args.hidden_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        random_state=args.random_state,
        activation=args.activation
    )

    # Treinar
    modelo_nn.fit(X_treino, y_treino)

    print("[NEURAL NETWORK] ✓ Treinamento concluído!")
    print(f"[NEURAL NETWORK] Loss final: {modelo_nn.loss_history[-1]:.4f}")

    # AVALIAR
    y_pred_treino = modelo_nn.predict(X_treino)
    y_pred_teste = modelo_nn.predict(X_teste)

    acc_treino = calcular_acuracia(y_treino, y_pred_treino)
    acc_teste = calcular_acuracia(y_teste, y_pred_teste)

    show_results_set('treino', acc_treino)
    show_results_set('teste', acc_teste)

    # Matriz de confusão
    classes = sorted(y_classe.unique())
    cm = matriz_confusao(y_teste, y_pred_teste, classes)
    show_confusion_matrix(classes, cm)

    # Importância de Features (baseado nos pesos da primeira camada)
    importancia = modelo_nn.get_feature_importance()
    print("\n" + "="*70)
    print("[NEURAL NETWORK] IMPORTÂNCIA DOS ATRIBUTOS (baseado nos pesos)")
    print("="*70)
    feature_names = X.columns.tolist()
    for i, nome in enumerate(feature_names):
        print(f"  {nome:15s}: {importancia[i]:.4f}")

    # Plotar curva de loss
    if not args.no_plot:
        print("\n" + "="*70)
        print("[NEURAL NETWORK] GERANDO CURVA DE APRENDIZADO")
        print("="*70)
        
        plt.figure(figsize=(10, 6))
        plt.plot(modelo_nn.loss_history, linewidth=2, color='#2E86AB')
        plt.xlabel('Época', fontsize=12)
        plt.ylabel('Loss (Cross-Entropy)', fontsize=12)
        plt.title('Curva de Aprendizado - Rede Neural MLP', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_path = os.path.join(args.output_dir, 'neural_network_loss_curve.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"[NEURAL NETWORK] Curva de loss salva em: {plot_path}")

    # Salvar métricas em JSON
    resultados = {
        'algoritmo': 'Rede Neural (MLP)',
        'arquitetura': {
            'input_size': input_size,
            'hidden_size': args.hidden_size,
            'output_size': output_size,
            'hidden_activation': args.activation,
            'output_activation': 'softmax'
        },
        'parametros': {
            'learning_rate': args.learning_rate,
            'epochs': args.epochs,
            'test_size': args.test_size,
            'random_state': args.random_state
        },
        'normalization': normalization_params,
        'resultados': {
            'acuracia_treino': float(acc_treino),
            'acuracia_teste': float(acc_teste),
            'loss_final': float(modelo_nn.loss_history[-1]),
            'loss_inicial': float(modelo_nn.loss_history[0]),
            'importancia_features': {feature_names[i]: float(importancia[i]) for i in range(len(feature_names))},
            'matriz_confusao': cm.tolist()
        }
    }
    
    results_path = os.path.join(args.output_dir, 'resultados.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    
    print(f"\n[NEURAL NETWORK] Resultados salvos em: {results_path}")
    print("\n" + "="*70)
    print(" TREINAMENTO CONCLUÍDO COM SUCESSO! ")
    print("="*70)

if __name__ == '__main__':
    main()
