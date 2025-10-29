import os
import sys
import json
import argparse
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
from common.visualization.tree_visualizer import visualizar_arvore

def parse_args():
    """Parse argumentos da linha de comando"""
    parser = argparse.ArgumentParser(
        description='Treinar modelo Random Forest (Dark Forest) para classificação de sinais vitais',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python dark_forest/main_cli.py
  python dark_forest/main_cli.py --n-trees 100 --max-depth 10
  python dark_forest/main_cli.py --n-trees 30 --min-samples 10 --max-features 2
  python dark_forest/main_cli.py --test-size 0.3 --visualize-trees 5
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
    
    # Parâmetros de discretização
    parser.add_argument('--bins-qpa', type=int, default=5,
                        help='Número de bins para discretização de qPA (default: 5)')
    parser.add_argument('--bins-pulso', type=int, default=4,
                        help='Número de bins para discretização de pulso (default: 4)')
    parser.add_argument('--bins-resp', type=int, default=4,
                        help='Número de bins para discretização de respiracao (default: 4)')
    
    # Parâmetros do Random Forest
    parser.add_argument('--n-trees', type=int, default=50,
                        help='Número de árvores no ensemble (default: 50)')
    parser.add_argument('--max-depth', type=int, default=5,
                        help='Profundidade máxima de cada árvore (default: 5)')
    parser.add_argument('--min-samples', type=int, default=5,
                        help='Mínimo de exemplos para dividir um nó (default: 5)')
    parser.add_argument('--max-features', type=int, default=None,
                        help='Número máximo de features a considerar (default: sqrt(n_features))')
    parser.add_argument('--bootstrap', action='store_true', default=True,
                        help='Usar bootstrap sampling (default: True)')
    parser.add_argument('--no-bootstrap', dest='bootstrap', action='store_false',
                        help='Não usar bootstrap sampling')
    
    # Parâmetros de saída
    parser.add_argument('--output-dir', type=str, default='resultados/dark_forest',
                        help='Diretório para salvar resultados (default: resultados/dark_forest)')
    parser.add_argument('--visualize-trees', type=int, default=3,
                        help='Número de árvores para visualizar (default: 3, 0 = nenhuma)')
    
    return parser.parse_args()

def main():
    # Parse argumentos
    args = parse_args()
    
    print("="*70)
    print(" DARK FOREST - Random Forest Classifier ")
    print("="*70)
    print(f"\nParâmetros de treinamento:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Test size: {args.test_size}")
    print(f"  Random state: {args.random_state}")
    print(f"  Bins: qPA={args.bins_qpa}, pulso={args.bins_pulso}, respiracao={args.bins_resp}")
    print(f"  N trees: {args.n_trees}")
    print(f"  Max depth: {args.max_depth}")
    print(f"  Min samples: {args.min_samples}")
    print(f"  Max features: {args.max_features or 'sqrt(n_features)'}")
    print(f"  Bootstrap: {args.bootstrap}")
    print(f"  Output dir: {args.output_dir}")
    print(f"  Visualize trees: {args.visualize_trees}")
    print("="*70)
    
    # Criar diretório de saída se não existir
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Carregar dados
    dados_treino = carregar_dados(args.dataset)
    show_dataframe(dados_treino, name='Dataset')

    # Preparar features e labels
    X, y_classe, y_gravidade = preparar_features(dados_treino)
    show_features_info(X, y_classe)

    # Configuração de discretização
    config_disc = {
        'qPA': {'n_bins': args.bins_qpa},
        'pulso': {'n_bins': args.bins_pulso},
        'respiracao': {'n_bins': args.bins_resp}
    }

    # Discretizar atributos
    X_disc, bins_info = preparar_dataset_discretizado(X, y_classe, config_disc)
    show_discretized(X_disc)

    # Salva informação dos bins
    bins_path = os.path.join(args.output_dir, 'bins_configuracao_rf.json')
    save_bins(bins_info, path=bins_path)

    # Testar Entropia
    entropia_inicial = calcular_entropia(y_classe)
    show_entropy(entropia_inicial)

    # Ganho de Informação
    for atributo in X_disc.columns:
        ganho, H_antes, H_depois = calcular_ganho_informacao(X_disc[atributo], y_classe)
        show_gain_result(atributo, ganho, H_antes, H_depois)

    # Dividir dados
    X_treino, X_teste, y_treino, y_teste = dividir_treino_teste(
        X_disc, y_classe, proporcao_teste=args.test_size, random_state=args.random_state
    )
    show_split_info(len(X_treino), len(X_teste))

    # TREINAR O MODELO RANDOM FOREST
    print("\n" + "="*70)
    print("[DARK FOREST] TREINANDO RANDOM FOREST")
    print("="*70)
    print(f"[DARK FOREST] Número de árvores: {args.n_trees}")
    print(f"[DARK FOREST] Profundidade máxima: {args.max_depth}")
    print(f"[DARK FOREST] Bootstrap: {args.bootstrap}")
    print("="*70)

    modelo_rf = RFClassifier(
        n_arvores=args.n_trees,
        max_profundidade=args.max_depth,
        min_exemplos_divisao=args.min_samples,
        max_atributos=args.max_features,
        bootstrap=args.bootstrap,
        random_state=args.random_state
    )
    
    modelo_rf.fit(X_treino, y_treino)
    
    print("[DARK FOREST] ✓ Treinamento concluído!")
    print(f"[DARK FOREST] {len(modelo_rf.arvores)} árvores criadas no ensemble")

    # AVALIAR
    y_pred_treino = modelo_rf.predict(X_treino)
    y_pred_teste = modelo_rf.predict(X_teste)

    acc_treino = calcular_acuracia(y_treino, y_pred_treino)
    acc_teste = calcular_acuracia(y_teste, y_pred_teste)

    show_results_set('treino', acc_treino)
    show_results_set('teste', acc_teste)

    # Matriz de confusão
    classes = sorted(y_classe.unique())
    cm = matriz_confusao(y_teste, y_pred_teste, classes)
    show_confusion_matrix(classes, cm)

    # Importância de Features
    importancia = modelo_rf.get_feature_importance()
    print("\n" + "="*70)
    print("[DARK FOREST] IMPORTÂNCIA DOS ATRIBUTOS")
    print("="*70)
    for atributo, score in sorted(importancia.items(), key=lambda x: x[1], reverse=True):
        print(f"  {atributo:15s}: {score:.4f}")

    # Visualizar algumas árvores
    if args.visualize_trees > 0:
        print("\n" + "="*70)
        print(f"[DARK FOREST] VISUALIZANDO {min(args.visualize_trees, len(modelo_rf.arvores))} ÁRVORES")
        print("="*70)
        
        # Criar wrapper para compatibilidade com visualizar_arvore
        class ArvoreWrapper:
            def __init__(self, arvore):
                self.arvore = arvore
        
        for i in range(min(args.visualize_trees, len(modelo_rf.arvores))):
            tree_path = os.path.join(args.output_dir, f'dark_forest_arvore_{i+1}')
            wrapper = ArvoreWrapper(modelo_rf.arvores[i])
            visualizar_arvore(
                wrapper,
                nome_arquivo=tree_path,
                formato='png',
                ver_imagem=False
            )
            print(f"[DARK FOREST] Árvore {i+1} salva em: {tree_path}.png")

    # Salvar métricas em JSON
    resultados = {
        'algoritmo': 'Random Forest (Dark Forest)',
        'parametros': {
            'n_arvores': args.n_trees,
            'max_profundidade': args.max_depth,
            'min_exemplos_divisao': args.min_samples,
            'max_features': args.max_features or 'sqrt(n_features)',
            'bootstrap': args.bootstrap,
            'bins_qpa': args.bins_qpa,
            'bins_pulso': args.bins_pulso,
            'bins_respiracao': args.bins_resp,
            'test_size': args.test_size,
            'random_state': args.random_state
        },
        'resultados': {
            'acuracia_treino': float(acc_treino),
            'acuracia_teste': float(acc_teste),
            'importancia_features': importancia,
            'matriz_confusao': cm.tolist()
        }
    }
    
    results_path = os.path.join(args.output_dir, 'resultados.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    
    print(f"\n[DARK FOREST] Resultados salvos em: {results_path}")
    print("\n" + "="*70)
    print(" TREINAMENTO CONCLUÍDO COM SUCESSO! ")
    print("="*70)

if __name__ == '__main__':
    main()
