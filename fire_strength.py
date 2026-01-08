"""
Módulo: Fire-Strength (Camada 2)
Implementa a Camada 2 do ANFIS: Cálculo da força de ativação das regras.
"""

import numpy as np


class FireStrengthLayer:
    """Camada 2 do ANFIS: Força de ativação (firing strength) das regras."""
    
    def __init__(self, n_features: int, n_mfs_per_feature: int):
        """
        Args:
            n_features: número de características
            n_mfs_per_feature: número de MFs por feature
        """
        self.n_features = n_features
        self.n_mfs_per_feature = n_mfs_per_feature
        self.n_rules = n_mfs_per_feature ** n_features
    
    def compute(self, membership: np.ndarray) -> np.ndarray:
        """
        Calcula a força de ativação (firing strength) das regras.
        
        Combina MFs via produto (AND - t-norma do mínimo).
        
        Args:
            membership: graus de pertinência
                       (n_samples, n_features, n_mfs_per_feature)
        
        Returns:
            firing_strength: (n_samples, n_rules)
                            Força de ativação de cada regra para cada amostra
        
        Exemplo:
            Se temos 2 features com 3 MFs cada:
            - 9 regras no total (3²)
            - Cada regra é uma combinação: (MF_1, MF_2)
            - firing_strength[i, rule] = membership[i, 0, mf_0] * membership[i, 1, mf_1]
        """
        n_samples = membership.shape[0]
        firing_strength = np.ones((n_samples, self.n_rules))
        
        for rule_idx in range(self.n_rules):
            # Decompõe rule_idx em índices de MF para cada feature
            # Exemplo: rule_idx=4 com 3 MFs -> índices=(1, 1) para 2 features
            mf_indices = np.unravel_index(
                rule_idx, (self.n_mfs_per_feature,) * self.n_features
            )
            
            # Multiplica pertinências (produto - AND fuzzy)
            # t-norma do produto: T(a, b) = a * b
            for feat_idx, mf_idx in enumerate(mf_indices):
                firing_strength[:, rule_idx] *= membership[:, feat_idx, mf_idx]
        
        return firing_strength
    
    def get_rule_indices(self, rule_idx: int) -> tuple:
        """
        Retorna os índices de MF para uma regra específica.
        
        Args:
            rule_idx: índice da regra
        
        Returns:
            tuple com índices de MF para cada feature
        """
        return np.unravel_index(
            rule_idx, (self.n_mfs_per_feature,) * self.n_features
        )
    
    def get_n_rules(self) -> int:
        """Retorna o número total de regras."""
        return self.n_rules
