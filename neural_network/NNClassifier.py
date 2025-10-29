import numpy as np
from collections import Counter


class NNClassifier:
    """
    Implementação básica de Rede Neural Artificial (Multilayer Perceptron)
    
    Arquitetura: Camada de entrada -> Camada oculta -> Camada de saída
    Treinamento: Backpropagation com gradiente descendente
    """
    
    def __init__(self, hidden_size=10, learning_rate=0.01, epochs=100, 
                 activation='sigmoid', random_state=None):
        """
        Parâmetros:
        - hidden_size: número de neurônios na camada oculta
        - learning_rate: taxa de aprendizado
        - epochs: número de épocas de treinamento
        - activation: função de ativação ('sigmoid' ou 'relu')
        - random_state: seed para reprodutibilidade
        """
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.activation = activation
        self.random_state = random_state
        
        # Pesos e bias da rede
        self.W1 = None  # Pesos camada entrada -> oculta
        self.b1 = None  # Bias camada oculta
        self.W2 = None  # Pesos camada oculta -> saída
        self.b2 = None  # Bias camada saída
        
        # Mapeamento de classes
        self.classes_ = None
        self.n_classes = None
        
        # Histórico de treinamento
        self.loss_history = []
        
    def _sigmoid(self, z):
        """Função de ativação sigmoid"""
        # Clipar valores para evitar overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def _sigmoid_derivative(self, z):
        """Derivada da sigmoid"""
        s = self._sigmoid(z)
        return s * (1 - s)
    
    def _relu(self, z):
        """Função de ativação ReLU"""
        return np.maximum(0, z)
    
    def _relu_derivative(self, z):
        """Derivada da ReLU"""
        return (z > 0).astype(float)
    
    def _activate(self, z):
        """Aplica função de ativação escolhida"""
        if self.activation == 'relu':
            return self._relu(z)
        else:
            return self._sigmoid(z)
    
    def _activate_derivative(self, z):
        """Aplica derivada da função de ativação"""
        if self.activation == 'relu':
            return self._relu_derivative(z)
        else:
            return self._sigmoid_derivative(z)
    
    def _softmax(self, z):
        """Função softmax para camada de saída"""
        # Subtrai o máximo para estabilidade numérica
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def _one_hot_encode(self, y):
        """Converte labels para one-hot encoding"""
        n_samples = len(y)
        one_hot = np.zeros((n_samples, self.n_classes))
        for i, label in enumerate(y):
            class_idx = np.where(self.classes_ == label)[0][0]
            one_hot[i, class_idx] = 1
        return one_hot
    
    def _initialize_weights(self, input_size):
        """Inicializa pesos da rede"""
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        # He initialization para ReLU, Xavier para sigmoid
        if self.activation == 'relu':
            # He initialization
            self.W1 = np.random.randn(input_size, self.hidden_size) * np.sqrt(2.0 / input_size)
            self.W2 = np.random.randn(self.hidden_size, self.n_classes) * np.sqrt(2.0 / self.hidden_size)
        else:
            # Xavier initialization
            self.W1 = np.random.randn(input_size, self.hidden_size) * np.sqrt(1.0 / input_size)
            self.W2 = np.random.randn(self.hidden_size, self.n_classes) * np.sqrt(1.0 / self.hidden_size)
        
        self.b1 = np.zeros((1, self.hidden_size))
        self.b2 = np.zeros((1, self.n_classes))
    
    def _forward_propagation(self, X):
        """
        Forward propagation
        Retorna: z1, a1, z2, a2 (valores intermediários para backprop)
        """
        # Camada oculta
        z1 = np.dot(X, self.W1) + self.b1
        a1 = self._activate(z1)
        
        # Camada de saída
        z2 = np.dot(a1, self.W2) + self.b2
        a2 = self._softmax(z2)
        
        return z1, a1, z2, a2
    
    def _compute_loss(self, y_true, y_pred):
        """
        Calcula cross-entropy loss
        """
        n_samples = y_true.shape[0]
        # Evita log(0)
        y_pred = np.clip(y_pred, 1e-10, 1 - 1e-10)
        loss = -np.sum(y_true * np.log(y_pred)) / n_samples
        return loss
    
    def _backward_propagation(self, X, y_true, z1, a1, z2, a2):
        """
        Backward propagation (backpropagation)
        Calcula gradientes e atualiza pesos
        """
        n_samples = X.shape[0]
        
        # Gradiente da camada de saída
        dz2 = a2 - y_true  # Derivada da softmax + cross-entropy
        dW2 = np.dot(a1.T, dz2) / n_samples
        db2 = np.sum(dz2, axis=0, keepdims=True) / n_samples
        
        # Gradiente da camada oculta
        da1 = np.dot(dz2, self.W2.T)
        dz1 = da1 * self._activate_derivative(z1)
        dW1 = np.dot(X.T, dz1) / n_samples
        db1 = np.sum(dz1, axis=0, keepdims=True) / n_samples
        
        # Atualizar pesos (gradiente descendente)
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1
    
    def fit(self, X, y):
        """
        Treina a rede neural
        """
        # Converter para numpy array se necessário
        if hasattr(X, 'values'):
            X = X.values
        if hasattr(y, 'values'):
            y = y.values
        
        # Identificar classes únicas
        self.classes_ = np.unique(y)
        self.n_classes = len(self.classes_)
        
        # Inicializar pesos
        input_size = X.shape[1]
        self._initialize_weights(input_size)
        
        # One-hot encoding das classes
        y_one_hot = self._one_hot_encode(y)
        
        # Treinamento
        self.loss_history = []
        
        for epoch in range(self.epochs):
            # Forward propagation
            z1, a1, z2, a2 = self._forward_propagation(X)
            
            # Calcular loss
            loss = self._compute_loss(y_one_hot, a2)
            self.loss_history.append(loss)
            
            # Backward propagation
            self._backward_propagation(X, y_one_hot, z1, a1, z2, a2)
            
            # Log a cada 10 épocas
            if (epoch + 1) % 10 == 0 or epoch == 0:
                # Calcular acurácia no treino
                predictions = self.predict(X)
                accuracy = np.mean(predictions == y)
                print(f"Época {epoch + 1}/{self.epochs} - Loss: {loss:.4f} - Acurácia: {accuracy:.4f}")
        
        return self
    
    def predict_proba(self, X):
        """
        Retorna probabilidades de cada classe
        """
        # Converter para numpy array se necessário
        if hasattr(X, 'values'):
            X = X.values
        
        # Forward propagation
        _, _, _, a2 = self._forward_propagation(X)
        return a2
    
    def predict(self, X):
        """
        Faz predições
        """
        # Obter probabilidades
        proba = self.predict_proba(X)
        
        # Classe com maior probabilidade
        class_indices = np.argmax(proba, axis=1)
        
        # Converter índices para labels originais
        predictions = self.classes_[class_indices]
        
        return predictions
    
    def get_params(self):
        """
        Retorna parâmetros da rede
        """
        return {
            'hidden_size': self.hidden_size,
            'learning_rate': self.learning_rate,
            'epochs': self.epochs,
            'activation': self.activation,
            'n_classes': self.n_classes,
            'input_size': self.W1.shape[0] if self.W1 is not None else None
        }
    
    def get_feature_importance(self):
        """
        Calcula importância das features baseado na magnitude dos pesos da primeira camada.
        Retorna um array com a importância de cada feature de entrada.
        """
        if self.W1 is None:
            raise ValueError("Modelo não foi treinado ainda!")
        
        # Calcular importância como a média absoluta dos pesos de cada feature
        # W1 tem shape (input_size, hidden_size)
        importancia = np.mean(np.abs(self.W1), axis=1)
        
        # Normalizar para somar 1
        importancia = importancia / np.sum(importancia)
        
        return importancia
