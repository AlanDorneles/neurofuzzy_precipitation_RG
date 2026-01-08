"""
Módulo: Consequente (Camada 4)
Implementa a Camada 4 do ANFIS: Saída linear por regra (Takagi-Sugeno).
"""

import numpy as np
from typing import Tuple


class ConsequentLayer:
    """
    Camada 4 do ANFIS: Consequentes (Takagi-Sugeno).
    
    Cada regra fuzzy possui uma saída linear:
    y_i = c_i0 + c_i1*x1 + c_i2*x2 + ... + c_in*xn
    
    onde c_ij são os parâmetros de consequente.
    """
    
    def __init__(self, n_rules: int, n_features: int, learning_rate: float = 0.01):
        """
        Args:
            n_rules: número de regras fuzzy
            n_features: número de características de entrada
            learning_rate: taxa de aprendizado (default 0.01)
        """
        self.n_rules = n_rules
        self.n_features = n_features
        self.learning_rate = learning_rate
        
        # Parâmetros de consequente: [c0, c1, ..., cn] para cada regra
        # c0 é o bias (intercept)
        self.params = np.random.randn(n_rules, n_features + 1) * 0.1
    
    def compute_rule_outputs(self, X: np.ndarray) -> np.ndarray:
        """
        Calcula a saída linear de cada regra.
        
        Args:
            X: matriz de entrada (n_samples, n_features)
        
        Returns:
            rule_outputs: (n_samples, n_rules)
                         Saída y_i para cada amostra em cada regra
        """
        n_samples = X.shape[0]
        rule_outputs = np.zeros((n_samples, self.n_rules))
        
        for i in range(n_samples):
            # Aumenta X com bias (1)
            x_aug = np.concatenate([[1], X[i]])
            # Calcula saída de cada regra: y_i = c_i^T * x_aug
            rule_outputs[i] = np.dot(self.params, x_aug)
        
        return rule_outputs
    
    def compute_aggregate_output(
        self, rule_outputs: np.ndarray, rule_weights: np.ndarray
    ) -> np.ndarray:
        """
        Agrega as saídas das regras usando pesos normalizados.
        
        Fórmula: y = Σ(w_i * y_i) / Σ(w_i)
        Onde w_i são os pesos normalizados (já somam 1)
        
        Args:
            rule_outputs: (n_samples, n_rules) - saída de cada regra
            rule_weights: (n_samples, n_rules) - pesos normalizados
        
        Returns:
            output: (n_samples,) - saída agregada
        """
        # Como rule_weights já estão normalizados (somam 1 em cada amostra),
        # a agregação é simplesmente um produto ponto
        output = np.sum(rule_weights * rule_outputs, axis=1)
        return output
    
    def update_params(
        self, X: np.ndarray, error: np.ndarray, rule_weights: np.ndarray
    ):
        """
        Atualiza parâmetros de consequente usando gradient descent.
        
        Gradiente: dL/dc_ij = -2 * error_i * w_i * x_j
        
        Args:
            X: matriz de entrada (n_samples, n_features)
            error: (n_samples,) - erro entre y_true e y_pred
            rule_weights: (n_samples, n_rules) - pesos normalizados das regras
        """
        for rule_idx in range(self.n_rules):
            for i in range(len(X)):
                # Aumenta X com bias
                x_aug = np.concatenate([[1], X[i]])
                # Calcula gradiente para esta regra e amostra
                gradient = -2 * error[i] * rule_weights[i, rule_idx] * x_aug
                # Atualiza parâmetros
                self.params[rule_idx] -= self.learning_rate * gradient
    
    def get_params(self) -> np.ndarray:
        """Retorna os parâmetros de consequente."""
        return self.params.copy()
    
    def set_params(self, params: np.ndarray):
        """
        Define novos parâmetros de consequente.
        
        Args:
            params: (n_rules, n_features + 1)
        """
        if params.shape != self.params.shape:
            raise ValueError(
                f"Shape inválido. Esperado {self.params.shape}, "
                f"recebido {params.shape}"
            )
        self.params = params.copy()
    
    def get_rule_info(self) -> dict:
        """Retorna informações sobre a camada de consequentes."""
        return {
            "n_rules": self.n_rules,
            "n_features": self.n_features,
            "params_shape": self.params.shape,
            "learning_rate": self.learning_rate,
        }
