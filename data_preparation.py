"""
Módulo: Preparação de Dados
Funções para construção de janelas temporais e split temporal.
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WindowSpec:
    """Especificação da janela temporal para séries temporais."""
    target_col: str                 # coluna alvo, ex: "precip"
    feature_cols: List[str]         # colunas de entrada
    H: int = 3                      # número de lags (ex.: H=3 => t, t-1, t-2, t-3)
    tau: int = 1                    # passo do lag (em unidades de amostragem)
    P: int = 1                      # horizonte de previsão (y em t+P)

    def n_features(self) -> int:
        """Calcula número total de features após janelamento."""
        return len(self.feature_cols) * (self.H + 1)


def build_supervised_windows(
    df: pd.DataFrame,
    spec: WindowSpec,
    dropna: bool = True,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """
    Constrói X, y via janela deslizante para séries temporais.
    
    Estrutura:
      X_t = [v1(t), v1(t-tau), ..., v1(t-H*tau), v2(t), ..., vM(t-H*tau)]
      y_t = target(t+P)

    Args:
        df: DataFrame com índice temporal e colunas das features
        spec: especificação da janela (WindowSpec)
        dropna: se True, remove linhas com NaN
    
    Returns:
        X: matriz de entrada (n_samples, n_features)
        y: vetor alvo (n_samples,)
        t_index: índice temporal alinhado
    """
    if not isinstance(df.index, (pd.DatetimeIndex, pd.Index)):
        raise ValueError("df precisa ter índice temporal (DatetimeIndex recomendado).")

    required = set(spec.feature_cols + [spec.target_col])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltam colunas no df: {sorted(missing)}")

    # Garante ordenação temporal
    df = df.sort_index()

    # Cria matriz de features com lags
    X_parts = []
    for col in spec.feature_cols:
        for h in range(spec.H + 1):
            X_parts.append(
                df[col].shift(h * spec.tau).rename(f"{col}_lag{h}")
            )

    X_df = pd.concat(X_parts, axis=1)

    # Cria alvo no futuro (t+P)
    y_s = df[spec.target_col].shift(-spec.P).rename("y")

    data = pd.concat([X_df, y_s], axis=1)

    if dropna:
        data = data.dropna()

    X = data.drop(columns=["y"]).to_numpy(dtype=float)
    y = data["y"].to_numpy(dtype=float)
    t_index = data.index  # timestamp associado ao t base

    return X, y, t_index


def temporal_split(
    X: np.ndarray,
    y: np.ndarray,
    t_index: pd.DatetimeIndex,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> dict:
    """
    Split temporal (sem shuffle) dos dados.
    
    Divisão:
      treino: [0 : train_end)
      validação: [train_end : val_end)
      teste: [val_end : end)
    
    Args:
        X: matriz de entrada (n_samples, n_features)
        y: vetor alvo (n_samples,)
        t_index: índice temporal
        train_frac: fração para treino (default 0.70)
        val_frac: fração para validação (default 0.15)
    
    Returns:
        dict com chaves 'train', 'val', 'test', cada uma contendo (X, y, t_index)
    """
    if not (0 < train_frac < 1) or not (0 <= val_frac < 1):
        raise ValueError("train_frac e val_frac devem estar em (0,1).")

    n = len(y)
    if n < 50:
        raise ValueError(
            f"Poucas amostras após janelamento: n={n}. "
            f"Ajuste H/tau/P ou revise dados."
        )

    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    out = {
        "train": (X[:train_end], y[:train_end], t_index[:train_end]),
        "val": (X[train_end:val_end], y[train_end:val_end], t_index[train_end:val_end]),
        "test": (X[val_end:], y[val_end:], t_index[val_end:]),
    }
    return out
