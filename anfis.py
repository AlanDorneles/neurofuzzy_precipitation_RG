"""
Módulo: Modelo ANFIS
Implementa o modelo Adaptive Neuro-Fuzzy Inference System (ANFIS) completo.

Estrutura do ANFIS (5 camadas):
- Camada 1: Fuzzificação (MFs)
- Camada 2: Regras fuzzy (AND via produto)
- Camada 3: Normalização de pesos das regras
- Camada 4: Saída linear por regra (Takagi-Sugeno)
- Camada 5: Aggregação ponderada (saída final)

Treinamento: Hybrid Learning (backward pass completo)
- Atualiza parâmetros de consequente via gradient descent
- Atualiza parâmetros de MFs via gradient descent
"""

from typing import Tuple
import numpy as np
from fuzzification import FuzzificationLayer
from fire_strength import FireStrengthLayer
from rule_normalization import RuleNormalizationLayer
from consequent import ConsequentLayer
from backward_pass import BackwardPass


class ANFIS:
    """
    Modelo ANFIS (Adaptive Neuro-Fuzzy Inference System).
    
    Combina lógica fuzzy com redes neurais para criar um sistema
    adaptativo capaz de aprender com dados.
    """
    
    def __init__(
        self,
        n_features: int,
        n_mfs_per_feature: int = 3,
        learning_rate: float = 0.01
    ):
        """
        Args:
            n_features: número de características de entrada
            n_mfs_per_feature: número de MFs por feature (default 3)
            learning_rate: taxa de aprendizado (default 0.01)
        """
        self.n_features = n_features
        self.n_mfs_per_feature = n_mfs_per_feature
        self.learning_rate = learning_rate
        
        # Número total de regras = (n_mfs_per_feature)^n_features
        self.n_rules = n_mfs_per_feature ** n_features
        
        # Camada 1: Fuzzificação
        self.fuzzification = FuzzificationLayer(n_features, n_mfs_per_feature)
        
        # Camada 2: Fire-Strength
        self.fire_strength = FireStrengthLayer(n_features, n_mfs_per_feature)
        
        # Camada 3: Normalização de pesos
        self.rule_normalization = RuleNormalizationLayer()
        
        # Camada 4: Parâmetros de consequente (linear)
        self.consequent = ConsequentLayer(self.n_rules, n_features, learning_rate)
        
        # Backward pass (Hybrid Learning)
        self.backward_pass = BackwardPass(
            learning_rate_consequent=learning_rate,
            learning_rate_mf=learning_rate * 0.1
        )
        
        self.training_loss_history = []
    
    def initialize_with_data(self, X: np.ndarray):
        """
        Inicializa MFs com dados de treino.
        
        Args:
            X: matriz de entrada (n_samples, n_features)
        """
        self.fuzzification.initialize_with_data(X)
    
    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Forward pass completo do ANFIS.
        
        Processa dados através de todas as 5 camadas.
        
        Args:
            X: matriz de entrada (n_samples, n_features)
        
        Returns:
            output: (n_samples,) - saída final do modelo
            rule_weights: (n_samples, n_rules) - pesos normalizados das regras
            membership: (n_samples, n_features, n_mfs) - graus de pertinência
        """
        # Camada 1: Fuzzificação
        membership = self.fuzzification.compute(X)
        # membership.shape = (n_samples, n_features, n_mfs_per_feature)
        
        # Camada 2: Força de ativação (firing strength) das regras
        firing_strength = self.fire_strength.compute(membership)
        # firing_strength.shape = (n_samples, n_rules)
        
        # Camada 3: Normalização dos pesos
        rule_weights = self.rule_normalization.compute(firing_strength)
        
        # Camada 4: Saída linear por regra
        rule_outputs = self.consequent.compute_rule_outputs(X)
        
        # Camada 5: Agregação ponderada
        output = self.consequent.compute_aggregate_output(rule_outputs, rule_weights)
        
        return output, rule_weights, membership
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 100,
        verbose: bool = False
    ):
        """
        Treina ANFIS com Hybrid Learning (backward pass completo).
        
        Atualiza:
        - Parâmetros de consequente via gradient descent
        - Parâmetros de MFs (premissas) via gradient descent
        
        Args:
            X: matriz de entrada (n_samples, n_features)
            y: vetor alvo (n_samples,)
            epochs: número de épocas de treinamento
            verbose: se True, exibe progresso
        """
        self.initialize_with_data(X)
        self.training_loss_history = []
        
        for epoch in range(epochs):
            # Forward pass
            output, rule_weights, membership = self.forward(X)
            firing_strength = self.fire_strength.compute(membership)
            rule_outputs = self.consequent.compute_rule_outputs(X)
            
            # Erro
            error = y - output
            mse = np.mean(error ** 2)
            self.training_loss_history.append(mse)
            
            # Backward pass - Consequentes
            consequent_gradients = self.backward_pass.compute_consequent_gradients(
                X, error, rule_weights, rule_outputs
            )
            self.consequent.params = self.backward_pass.update_consequent_params(
                self.consequent.params, consequent_gradients
            )
            
            # Backward pass - MFs (Premissas)
            mf_derivatives = self.fuzzification.compute_derivatives(X)
            firing_strength_sum = firing_strength.sum(axis=1)
            
            mf_gradients = self.backward_pass.compute_membership_gradients(
                X, error, rule_weights, rule_outputs, membership,
                firing_strength, firing_strength_sum, mf_derivatives,
                self.n_mfs_per_feature
            )
            
            # Atualiza parâmetros das MFs
            for feat_idx in range(self.n_features):
                for mf_idx in range(self.n_mfs_per_feature):
                    mf = self.fuzzification.membership_functions[feat_idx][mf_idx]
                    key = f"mf_{feat_idx}_{mf_idx}"
                    
                    if key in mf_gradients:
                        grads = mf_gradients[key]
                        # Atualiza parâmetros triangulares
                        mf.a -= self.backward_pass.learning_rate_mf * grads["a"]
                        mf.b -= self.backward_pass.learning_rate_mf * grads["b"]
                        mf.c -= self.backward_pass.learning_rate_mf * grads["c"]
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, MSE: {mse:.6f}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Prediz saída para novos dados.
        
        Args:
            X: matriz de entrada (n_samples, n_features)
        
        Returns:
            output: (n_samples,) - predições
        """
        output, _, _ = self.forward(X)
        return output
    
    def get_rules_info(self) -> dict:
        """
        Retorna informações sobre as regras fuzzy.
        
        Returns:
            dict com número de regras e parâmetros
        """
        return {
            "n_rules": self.n_rules,
            "n_features": self.n_features,
            "n_mfs_per_feature": self.n_mfs_per_feature,
            "consequent_info": self.consequent.get_rule_info(),
        }
