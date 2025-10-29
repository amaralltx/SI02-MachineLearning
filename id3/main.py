import os
import sys
import json
import argparse
from collections import Counter

# Ajustar path para importar módulos ANTES de qualquer import local
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Agora importar módulos locais
from id3.ID3Classifier import ID3Classifier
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

def parse_args():
    """Parse argumentos da linha de comando"""
    parser = argparse.ArgumentParser(
        description='Treinar modelo ID3 para classificação de sinais vitais',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python id3/main.py
  python id3/main.py --max-depth 10 --min-samples 3
  python id3/main.py --bins-qpa 3 --bins-pulso 3 --bins-resp 3
  python id3/main.py --test-size 0.3 --output-dir resultados/id3_custom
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
    
    # Parâmetros do modelo ID3
    parser.add_argument('--max-depth', type=int, default=5,
                        help='Profundidade máxima da árvore (default: 5)')
    parser.add_argument('--min-samples', type=int, default=5,
                        help='Mínimo de exemplos para dividir um nó (default: 5)')
    
    # Parâmetros de saída
    parser.add_argument('--output-dir', type=str, default='resultados/id3',
                        help='Diretório para salvar resultados (default: resultados/id3)')
    parser.add_argument('--tree-name', type=str, default='arvore_id3_treinada',
                        help='Nome do arquivo da árvore (default: arvore_id3_treinada)')
    parser.add_argument('--no-viz', action='store_true',
                        help='Não gerar visualização da árvore')
    
    return parser.parse_args()

def main():
    # Parse argumentos
    args = parse_args()
    
    print("="*70)
    print(" ID3 - Árvore de Decisão ")
    print("="*70)
    print(f"\nParâmetros de treinamento:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Test size: {args.test_size}")
    print(f"  Random state: {args.random_state}")
    print(f"  Bins: qPA={args.bins_qpa}, pulso={args.bins_pulso}, respiracao={args.bins_resp}")
    print(f"  Max depth: {args.max_depth}")
    print(f"  Min samples: {args.min_samples}")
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

    # Configuração de discretização a partir dos argumentos
    config_disc = {
        'qPA': {'n_bins': args.bins_qpa},
        'pulso': {'n_bins': args.bins_pulso},
        'respiracao': {'n_bins': args.bins_resp}
    }

    # Discretizar atributos
    X_disc, bins_info = preparar_dataset_discretizado(X, y_classe, config_disc)

    show_discretized(X_disc)

    # Salva informação dos bins para análise futura
    bins_path = os.path.join(args.output_dir, 'bins_configuracao.json')
    save_bins(bins_info, path=bins_path)

    # Testar Entropia
    entropia_inicial = calcular_entropia(y_classe)
    show_entropy(entropia_inicial)


    # Testar o Ganho de Informação
    for atributo in X_disc.columns:
        ganho, H_antes, H_depois = calcular_ganho_informacao(X_disc[atributo], y_classe)
        show_gain_result(atributo, ganho, H_antes, H_depois)

    # Dividir dados
    X_treino, X_teste, y_treino, y_teste = dividir_treino_teste(
        X_disc, y_classe, proporcao_teste=args.test_size, random_state=args.random_state
    )
    show_split_info(len(X_treino), len(X_teste))


    # TREINAR O MODELO
    show_training_start()

    modelo_id3 = ID3Classifier(max_profundidade=args.max_depth, min_exemplos_divisao=args.min_samples)
    modelo_id3.fit(X_treino, y_treino)

    show_training_success(modelo_id3.atributos_usados)

    # AVALIAR NO CONJUNTO DE TREINO
    y_pred_treino = modelo_id3.predict(X_treino)
    acuracia_treino = calcular_acuracia(y_treino, y_pred_treino)
    show_results_set('treino', acuracia_treino)

    # AVALIAR NO CONJUNTO DE TESTE
    y_pred_teste = modelo_id3.predict(X_teste)
    acuracia_teste = calcular_acuracia(y_teste, y_pred_teste)
    show_results_set('teste', acuracia_teste)

    # MATRIZ DE CONFUSÃO
    classes = sorted(y_classe.unique())
    matriz = matriz_confusao(y_teste, y_pred_teste, classes)
    show_confusion_matrix(classes, matriz)

    # VISUALIZAR ÁRVORE COM GRAPHVIZ
    if not args.no_viz:
        print("\n" + "="*70)
        print("[MONITOR] GERANDO VISUALIZAÇÃO GRÁFICA DA ÁRVORE")
        print("="*70)
        tree_path = os.path.join(args.output_dir, args.tree_name)
        visualizar_arvore(
            modelo_id3, 
            nome_arquivo=tree_path,
            formato='png',
            ver_imagem=False
        )
        print(f"[MONITOR] Visualização concluída. Verifique o arquivo '{tree_path}.png'")

    # Salvar métricas em JSON
    resultados = {
        'algoritmo': 'ID3',
        'parametros': {
            'max_profundidade': args.max_depth,
            'min_exemplos_divisao': args.min_samples,
            'bins_qpa': args.bins_qpa,
            'bins_pulso': args.bins_pulso,
            'bins_respiracao': args.bins_resp,
            'test_size': args.test_size,
            'random_state': args.random_state
        },
        'resultados': {
            'acuracia_treino': float(acuracia_treino),
            'acuracia_teste': float(acuracia_teste),
            'atributos_usados': modelo_id3.atributos_usados,
            'matriz_confusao': matriz.tolist()
        }
    }
    
    results_path = os.path.join(args.output_dir, 'resultados.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    
    print(f"\n[ID3] Resultados salvos em: {results_path}")
    print("\n" + "="*70)
    print(" TREINAMENTO CONCLUÍDO COM SUCESSO! ")
    print("="*70)

if __name__ == '__main__':
    main()

