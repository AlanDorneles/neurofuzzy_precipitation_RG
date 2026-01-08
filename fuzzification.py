"""
Módulo: Fuzzificação
Implementa a Camada 1 do ANFIS (fuzzificação das entradas).
"""

from typing import List
import numpy as np
from membership_functions import MembershipFunction, TriangularMF


class FuzzificationLayer:
    """Camada 1 do ANFIS: Fuzzificação das entradas."""
    
    def __init__(self, n_features: int, n_mfs_per_feature: int = 3):
        """
        Args:
            n_features: número de características
            n_mfs_per_feature: número de funções de pertinência por feature
        """
        self.n_features = n_features
        self.n_mfs_per_feature = n_mfs_per_feature
        self.membership_functions: List[List[MembershipFunction]] = [
            [] for _ in range(n_features)
        ]
        self.initialized = False
    
    def initialize_with_data(self, X: np.ndarray):
        """
        Inicializa MFs baseado nos dados de entrada.
        
        Args:
            X: matriz de entrada (n_samples, n_features)
        """
        for i in range(self.n_features):
            x_min, x_max = X[:, i].min(), X[:, i].max()
            self.membership_functions[i] = self._create_triangular_mfs(
                x_min, x_max, self.n_mfs_per_feature
            )
        self.initialized = True
    
    def _create_triangular_mfs(
        self, x_min: float, x_max: float, n_mfs: int
    ) -> List[TriangularMF]:
        """
        Cria n_mfs funções triangulares distribuídas uniformemente.
        
        Args:
            x_min: valor mínimo
            x_max: valor máximo
            n_mfs: número de MFs
        
        Returns:
            Lista de funções de pertinência triangulares
        """
        if n_mfs == 1:
            mid = (x_min + x_max) / 2
            return [TriangularMF(x_min, mid, x_max)]
        
        step = (x_max - x_min) / (n_mfs - 1)
        mfs = []
        for i in range(n_mfs):
            b = x_min + i * step
            a = b - step if i > 0 else x_min
            c = b + step if i < n_mfs - 1 else x_max
            mfs.append(TriangularMF(a, b, c))
        return mfs
    
    def compute(self, X: np.ndarray) -> np.ndarray:
        """
        Computa graus de pertinência para as entradas.
        
        Args:
            X: matriz de entrada (n_samples, n_features)
        
        Returns:
            membership_values: (n_samples, n_features, n_mfs_per_feature)
                Grau de pertinência de cada entrada em cada MF
        """
        if not self.initialized:
            raise RuntimeError(
                "FuzzificationLayer não inicializada. Use initialize_with_data()."
            )
        
        n_samples = X.shape[0]
        membership_values = np.zeros(
            (n_samples, self.n_features, self.n_mfs_per_feature)
        )
        
        for i in range(self.n_features):
            for j, mf in enumerate(self.membership_functions[i]):
                membership_values[:, i, j] = mf.compute(X[:, i])
        
        return membership_values
    
    def compute_derivatives(self, X: np.ndarray) -> np.ndarray:
        """
        Computa derivadas das MFs em relação aos seus parâmetros.
        
        Args:
            X: matriz de entrada (n_samples, n_features)
        
        Returns:
            mf_derivatives: (n_samples, n_features, n_mfs, 3)
                           Derivadas (da, db, dc) para cada MF
        """
        if not self.initialized:
            raise RuntimeError(
                "FuzzificationLayer não inicializada. Use initialize_with_data()."
            )
        
        n_samples = X.shape[0]
        mf_derivatives = np.zeros(
            (n_samples, self.n_features, self.n_mfs_per_feature, 3)
        )
        
        for i in range(self.n_features):
            for j, mf in enumerate(self.membership_functions[i]):
                dm_da, dm_db, dm_dc = mf.derivative(X[:, i])
                mf_derivatives[:, i, j, 0] = dm_da
                mf_derivatives[:, i, j, 1] = dm_db
                mf_derivatives[:, i, j, 2] = dm_dc
        
        return mf_derivatives
