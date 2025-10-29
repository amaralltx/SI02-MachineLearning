# Rede Neural Artificial - Multilayer Perceptron

## Visão Geral

Esta é uma implementação educacional de uma **Rede Neural Artificial** (RNA) do tipo **Multilayer Perceptron** (MLP), implementada do zero em Python/NumPy para classificação de sinais vitais.

## Como Funciona

### Conceito Principal

Uma Rede Neural Artificial é um modelo inspirado no funcionamento do cérebro humano, composto por camadas de neurônios artificiais interconectados.

**Arquitetura da Rede:**

```
Entrada (3) → Camada Oculta (20) → Saída (4)
   qPA         Neurônios com         Classes
   pulso       ativação sigmoid      1, 2, 3, 4
   respiracao
```

### Processo de Aprendizado

1. **Forward Propagation** - Calcula a saída da rede

   ```
   z1 = X · W1 + b1
   a1 = sigmoid(z1)
   z2 = a1 · W2 + b2
   a2 = softmax(z2)  [probabilidades]
   ```

2. **Cálculo do Erro** - Cross-Entropy Loss

   ```
   Loss = -Σ(y_true · log(y_pred))
   ```

3. **Backward Propagation** - Calcula gradientes

   ```
   ∂Loss/∂W2, ∂Loss/∂b2
   ∂Loss/∂W1, ∂Loss/∂b1
   ```

4. **Atualização dos Pesos** - Gradiente Descendente
   ```
   W = W - learning_rate · ∂Loss/∂W
   ```

### Diferenças entre Algoritmos

| Característica         | ID3/Dark Forest    | Rede Neural              |
| ---------------------- | ------------------ | ------------------------ |
| **Tipo**               | Baseado em regras  | Baseado em otimização    |
| **Decisão**            | Árvore de decisões | Combinação de pesos      |
| **Treinamento**        | Recursivo (ganho)  | Iterativo (gradiente)    |
| **Dados**              | Discretos          | Contínuos (normalizados) |
| **Interpretabilidade** | Alta               | Baixa ("caixa preta")    |
| **Função de perda**    | Entropia           | Cross-Entropy            |
| **Convergência**       | Instantânea        | Gradual (épocas)         |

### Vantagens da Rede Neural

1. **Trabalha com Dados Contínuos**: Não precisa discretizar atributos
2. **Aprende Relações Não-Lineares**: Captura padrões complexos
3. **Flexível**: Pode adicionar mais camadas e neurônios
4. **Generaliza Bem**: Com regularização adequada

### Desvantagens

1. **Caixa Preta**: Difícil interpretar como decide
2. **Hiperparâmetros**: Requer ajuste fino (learning rate, epochs, etc.)
3. **Mais Lenta**: Precisa de muitas iterações
4. **Sensível a Escala**: Requer normalização dos dados

## Estrutura de Arquivos

```
neural_network/
├── __init__.py
├── NNClassifier.py    # Implementação da Rede Neural
├── main.py            # Script para treinar e avaliar
└── README.md          # Esta documentação
```

## Como Usar

### 1. Executar a Rede Neural

```bash
python neural_network/main.py
```

### 2. Usar em Código Python

```python
from neural_network.NNClassifier import NNClassifier

# Criar modelo
modelo = NNClassifier(
    hidden_size=20,        # Neurônios na camada oculta
    learning_rate=0.5,     # Taxa de aprendizado
    epochs=200,            # Número de épocas
    activation='sigmoid',  # Função de ativação
    random_state=42        # Seed para reprodutibilidade
)

# Treinar
modelo.fit(X_treino, y_treino)

# Predizer
predicoes = modelo.predict(X_teste)

# Obter probabilidades
probabilidades = modelo.predict_proba(X_teste)
```

## Parâmetros do NNClassifier

| Parâmetro       | Tipo     | Default   | Descrição                               |
| --------------- | -------- | --------- | --------------------------------------- |
| `hidden_size`   | int      | 10        | Número de neurônios na camada oculta    |
| `learning_rate` | float    | 0.01      | Taxa de aprendizado (0.01 a 1.0)        |
| `epochs`        | int      | 100       | Número de épocas de treinamento         |
| `activation`    | str      | 'sigmoid' | Função de ativação: 'sigmoid' ou 'relu' |
| `random_state`  | int/None | None      | Seed para reprodutibilidade             |

## Funções de Ativação

### Sigmoid

```
σ(x) = 1 / (1 + e^(-x))
```

- **Range**: (0, 1)
- **Uso**: Camada oculta e problemas de probabilidade
- **Gradiente**: σ'(x) = σ(x) · (1 - σ(x))

### ReLU (Rectified Linear Unit)

```
ReLU(x) = max(0, x)
```

- **Range**: [0, ∞)
- **Uso**: Camadas ocultas (mais rápido)
- **Gradiente**: ReLU'(x) = 1 se x > 0, senão 0

### Softmax (Saída)

```
softmax(x_i) = e^(x_i) / Σ(e^(x_j))
```

- **Range**: (0, 1), soma = 1
- **Uso**: Camada de saída para classificação multiclasse
- **Interpretação**: Probabilidades de cada classe

## Resultados no Dataset de Sinais Vitais

### Configuração Usada

- **Arquitetura**: 3 → 20 → 4 neurônios
- **Taxa de aprendizado**: 0.5
- **Épocas**: 200
- **Função de ativação**: Sigmoid
- **Normalização**: Min-Max [0, 1]

### Desempenho

```
Acurácia no Treino: 56.00%
Acurácia no Teste:  60.67%
Loss Final: 0.9567
```

### Matriz de Confusão

```
        Pred_1  Pred_2  Pred_3  Pred_4
Real_1      0      46       0       0
Real_2      0     163       8       0
Real_3      0      58      19       0
Real_4      0       4       2       0
```

### Importância dos Atributos

Baseada na magnitude dos pesos da primeira camada:

- **respiracao**: 36.54%
- **qPA**: 35.70%
- **pulso**: 27.76%

### Curva de Aprendizado

O script gera automaticamente um gráfico mostrando a evolução da loss ao longo das épocas:

- `neural_network_loss_curve.png`

## Comparação com Outros Algoritmos

### Performance Comparada

| Algoritmo          | Acurácia Treino | Acurácia Teste | Observações             |
| ------------------ | --------------- | -------------- | ----------------------- |
| **ID3**            | ~80%            | ~75%           | Boa, mas pode overfitar |
| **Dark Forest**    | ~79%            | ~82%           | Melhor generalização    |
| **Neural Network** | ~56%            | ~61%           | Ainda aprendendo        |

**Nota**: A Rede Neural tem potencial para melhorar com:

- Mais épocas de treinamento
- Ajuste de learning rate
- Arquitetura mais profunda
- Regularização (dropout, L2)
- Feature engineering

## Pré-Processamento

### Normalização Min-Max

A rede neural trabalha melhor com dados normalizados:

```python
X_normalized = (X - X_min) / (X_max - X_min)
```

Isso transforma todos os atributos para o intervalo [0, 1], evitando que atributos com escalas maiores dominem o aprendizado.

## Hiperparâmetros e Ajuste

### Como Melhorar o Desempenho

1. **Learning Rate**

   - Muito alto: oscila, não converge
   - Muito baixo: converge lentamente
   - Valores típicos: 0.01 a 1.0

2. **Número de Neurônios Ocultos**

   - Poucos: underfitting (não aprende)
   - Muitos: overfitting (memoriza)
   - Regra prática: entre input_size e output_size

3. **Épocas**

   - Poucas: não aprende o suficiente
   - Muitas: pode overfitar
   - Use early stopping quando loss parar de diminuir

4. **Função de Ativação**
   - Sigmoid: suave, gradientes pequenos
   - ReLU: mais rápida, pode "morrer"
   - Teste ambas!

## Técnicas Avançadas (Extensões Possíveis)

1. **Regularização**

   - L2 (weight decay)
   - Dropout
   - Early stopping

2. **Otimizadores**

   - Momentum
   - Adam
   - RMSprop

3. **Arquiteturas**

   - Mais camadas ocultas (Deep Learning)
   - Diferentes tamanhos por camada
   - Batch Normalization

4. **Data Augmentation**
   - Oversampling classes minoritárias
   - SMOTE
   - Cross-validation

## Equações Principais

### Forward Propagation

```
z⁽¹⁾ = W⁽¹⁾·x + b⁽¹⁾
a⁽¹⁾ = σ(z⁽¹⁾)
z⁽²⁾ = W⁽²⁾·a⁽¹⁾ + b⁽²⁾
ŷ = softmax(z⁽²⁾)
```

### Loss Function (Cross-Entropy)

```
L = -1/m · Σᵢ Σⱼ yᵢⱼ · log(ŷᵢⱼ)
```

### Backpropagation

```
∂L/∂W⁽²⁾ = 1/m · a⁽¹⁾ᵀ · (ŷ - y)
∂L/∂W⁽¹⁾ = 1/m · xᵀ · [(ŷ - y) · W⁽²⁾ᵀ ⊙ σ'(z⁽¹⁾)]
```

### Gradient Descent Update

```
W := W - α · ∂L/∂W
b := b - α · ∂L/∂b
```

## Arquivos Gerados

- `neural_network_loss_curve.png` - Gráfico da curva de aprendizado
- `neural_network_results.json` - Resultados em formato JSON

## Reuso de Código

A implementação **reutiliza 100%** dos módulos compartilhados:

| Módulo                         | Usado? | Para quê                   |
| ------------------------------ | ------ | -------------------------- |
| `common/utils/load_dataset.py` | ✅     | Carregar dados             |
| `common/training/divide.py`    | ✅     | Dividir treino/teste       |
| `common/training/metrics.py`   | ✅     | Acurácia e matriz confusão |
| `common/monitoring/monitor.py` | ✅     | Logs formatados            |

**Diferença**: Não usa `categorize.py` (discretização) pois trabalha com dados contínuos!

## Referências

- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). "Learning representations by back-propagating errors". Nature, 323(6088), 533-536.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). "Deep Learning". MIT Press.
- Nielsen, M. A. (2015). "Neural Networks and Deep Learning". Determination Press.

## Autor

Implementado como parte do Trabalho 02 de Sistemas Inteligentes - versão educacional simplificada.
