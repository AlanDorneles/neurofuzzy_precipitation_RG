"""
Módulo: Normalização de Pesos (Camada 3)
Implementa a Camada 3 do ANFIS: Normalização dos pesos das regras.
"""

import numpy as np


class RuleNormalizationLayer:
    """
    Camada 3 do ANFIS: Normalização dos pesos das regras.
    
    Normaliza a força de ativação (firing strength) de cada regra
    para que os pesos somem 1 (probabilidade).
    
    Fórmula: w_i = f_i / Σ(f_j)
    onde f_i é a força de ativação da regra i
    """
    
    def __init__(self, epsilon: float = 1e-10):
        """
        Args:
            epsilon: valor pequeno para evitar divisão por zero
        """
        self.epsilon = epsilon
    
    def compute(self, firing_strength: np.ndarray) -> np.ndarray:
        """
        Normaliza os pesos das regras.
        
        Transforma as forças de ativação em pesos normalizados que somam 1.
        
        Args:
            firing_strength: (n_samples, n_rules)
                            Força de ativação de cada regra
        
        Returns:
            rule_weights: (n_samples, n_rules)
                         Pesos normalizados (cada linha soma 1)
        
        Exemplo:
            Se firing_strength[0] = [0.5, 0.3, 0.2]
            rule_weights[0] = [0.5, 0.3, 0.2] (já soma 1)
            
            Se firing_strength[1] = [0.6, 0.4, 0.0]
            sum = 1.0
            rule_weights[1] = [0.6/1.0, 0.4/1.0, 0.0/1.0] = [0.6, 0.4, 0.0]
        """
        # Soma das forças de ativação para cada amostra
        firing_strength_sum = firing_strength.sum(axis=1, keepdims=True)
        
        # Evita divisão por zero
        firing_strength_sum = np.where(
            firing_strength_sum < self.epsilon,
            self.epsilon,
            firing_strength_sum
        )
        
        # Normaliza
        rule_weights = firing_strength / firing_strength_sum
        
        return rule_weights
    
    def get_config(self) -> dict:
        """Retorna configuração da camada."""
        return {
            "epsilon": self.epsilon,
            "name": "RuleNormalizationLayer",
        }
