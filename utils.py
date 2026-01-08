"""
Módulo: Utils
Funções utilitárias para avaliação e visualização do modelo ANFIS.
"""

import numpy as np
from typing import Tuple


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calcula métricas de avaliação.
    
    Args:
        y_true: valores verdadeiros
        y_pred: valores preditos
    
    Returns:
        dict com métricas MSE, RMSE, MAE, MAPE
    """
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    
    # MAPE (Mean Absolute Percentage Error)
    # Evita divisão por zero
    mask = y_true != 0
    if np.any(mask):
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
    
    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape,
    }


def print_metrics(metrics: dict, dataset_name: str = "Dataset"):
    """
    Exibe métricas de forma formatada.
    
    Args:
        metrics: dict com métricas
        dataset_name: nome do dataset para exibição
    """
    print(f"\nMétricas - {dataset_name}")
    print("-" * 40)
    print(f"  MSE:  {metrics['MSE']:.6f}")
    print(f"  RMSE: {metrics['RMSE']:.6f}")
    print(f"  MAE:  {metrics['MAE']:.6f}")
    if not np.isnan(metrics['MAPE']):
        print(f"  MAPE: {metrics['MAPE']:.2f}%")


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split dos dados com shuffling aleatório (para dados não-temporais).
    
    Args:
        X: entrada
        y: alvo
        test_size: fração para teste
        random_state: seed para reprodutibilidade
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n = len(y)
    indices = np.arange(n)
    np.random.shuffle(indices)
    
    split_idx = int(n * (1 - test_size))
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]
    
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def normalize_features(X: np.ndarray, min_val: float = 0, max_val: float = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normaliza features manualmente (sem sklearn).
    
    Args:
        X: matriz de entrada
        min_val: valor mínimo do intervalo
        max_val: valor máximo do intervalo
    
    Returns:
        X_norm: dados normalizados
        X_min: valores mínimos originais
        X_range: amplitude dos dados originais
    """
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X_range = X_max - X_min
    
    # Evita divisão por zero
    X_range[X_range == 0] = 1
    
    X_norm = (X - X_min) / X_range * (max_val - min_val) + min_val
    
    return X_norm, X_min, X_range


def denormalize_features(
    X_norm: np.ndarray,
    X_min: np.ndarray,
    X_range: np.ndarray,
    min_val: float = 0,
    max_val: float = 1
) -> np.ndarray:
    """
    Reverte normalização dos dados.
    
    Args:
        X_norm: dados normalizados
        X_min: valores mínimos originais
        X_range: amplitude dos dados originais
        min_val: valor mínimo usado na normalização
        max_val: valor máximo usado na normalização
    
    Returns:
        X: dados desnormalizados
    """
    X = (X_norm - min_val) / (max_val - min_val) * X_range + X_min
    return X
