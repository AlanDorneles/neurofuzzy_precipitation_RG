"""
Módulo: Normalização
Normaliza dados para o intervalo adequado (0-1) para ANFIS.
"""

from typing import Optional, Tuple
import numpy as np
from sklearn.preprocessing import MinMaxScaler


class DataNormalizer:
    """Normaliza dados para ANFIS (range [0, 1] ou [-1, 1])."""
    
    def __init__(self, feature_range: Tuple[float, float] = (0, 1)):
        """
        Args:
            feature_range: intervalo para normalização, ex: (0, 1) ou (-1, 1)
        """
        self.scalers_X: Optional[list] = None
        self.scaler_y: Optional[MinMaxScaler] = None
        self.feature_range = feature_range
    
    def fit_transform(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Ajusta scalers aos dados e aplica normalização.
        
        Args:
            X: matriz de entrada (n_samples, n_features)
            y: vetor alvo (n_samples,)
        
        Returns:
            X_norm: entrada normalizada
            y_norm: alvo normalizado
        """
        self.scalers_X = [
            MinMaxScaler(feature_range=self.feature_range) 
            for _ in range(X.shape[1])
        ]
        
        X_norm = X.copy()
        for i in range(X.shape[1]):
            X_norm[:, i] = self.scalers_X[i].fit_transform(
                X[:, i:i+1]
            ).ravel()
        
        self.scaler_y = MinMaxScaler(feature_range=self.feature_range)
        y_norm = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()
        
        return X_norm, y_norm
    
    def transform(
        self, X: np.ndarray, y: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Transforma dados usando scalers já ajustados.
        
        Args:
            X: matriz de entrada
            y: vetor alvo (opcional)
        
        Returns:
            X_norm: entrada normalizada
            y_norm: alvo normalizado (None se y não fornecido)
        """
        if self.scalers_X is None:
            raise RuntimeError(
                "Normalizer não foi ajustado. Use fit_transform() primeiro."
            )
        
        X_norm = X.copy()
        for i in range(X.shape[1]):
            X_norm[:, i] = self.scalers_X[i].transform(X[:, i:i+1]).ravel()
        
        y_norm = None
        if y is not None:
            y_norm = self.scaler_y.transform(y.reshape(-1, 1)).ravel()
        
        return X_norm, y_norm
    
    def inverse_transform_y(self, y_norm: np.ndarray) -> np.ndarray:
        """
        Converte y normalizado de volta para escala original.
        
        Args:
            y_norm: saída normalizada
        
        Returns:
            y: saída na escala original
        """
        if self.scaler_y is None:
            raise RuntimeError("Normalizer não foi ajustado.")
        return self.scaler_y.inverse_transform(y_norm.reshape(-1, 1)).ravel()
    
    def inverse_transform_X(self, X_norm: np.ndarray, feature_idx: int) -> np.ndarray:
        """
        Converte X normalizado de volta para escala original de uma feature.
        
        Args:
            X_norm: entrada normalizada
            feature_idx: índice da coluna
        
        Returns:
            X: entrada na escala original
        """
        if self.scalers_X is None:
            raise RuntimeError("Normalizer não foi ajustado.")
        return self.scalers_X[feature_idx].inverse_transform(
            X_norm.reshape(-1, 1)
        ).ravel()
