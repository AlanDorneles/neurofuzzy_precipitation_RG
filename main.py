"""
Módulo: Main
Exemplo completo de uso do ANFIS para previsão de séries temporais.
"""

import numpy as np
import pandas as pd
from data_preparation import WindowSpec, build_supervised_windows, temporal_split
from normalization import DataNormalizer
from anfis import ANFIS


def main():
    """Executa exemplo completo de treino e avaliação do ANFIS."""
    
    print("=" * 60)
    print("ANFIS - Adaptive Neuro-Fuzzy Inference System")
    print("Exemplo: Previsão de Série Temporal")
    print("=" * 60)
    
    # 1. PREPARAÇÃO DOS DADOS
    print("\n[1] Preparando dados de exemplo...")
    np.random.seed(42)
    n_samples = 200
    
    # Simula série temporal com 4 variáveis
    df_example = pd.DataFrame({
        "temp": np.sin(np.linspace(0, 4*np.pi, n_samples)) + np.random.randn(n_samples)*0.1,
        "press": np.cos(np.linspace(0, 4*np.pi, n_samples)) + np.random.randn(n_samples)*0.1,
        "ur": np.linspace(0, 1, n_samples) + np.random.randn(n_samples)*0.1,
        "precip": np.sin(np.linspace(0, 4*np.pi, n_samples) + 0.5) + np.random.randn(n_samples)*0.15,
    }, index=pd.date_range("2020-01-01", periods=n_samples, freq="D"))
    
    print(f"   - DataFrame shape: {df_example.shape}")
    print(f"   - Período: {df_example.index[0]} a {df_example.index[-1]}")
    
    # 2. CONSTRUIR JANELAS TEMPORAIS
    print("\n[2] Construindo janelas temporais...")
    spec = WindowSpec(
        target_col="precip",
        feature_cols=["temp", "press", "ur"],
        H=3,  # 3 lags
        tau=1,  # passo 1
        P=1   # prever 1 passo à frente
    )
    
    X, y, t_index = build_supervised_windows(df_example, spec)
    print(f"   - X.shape: {X.shape} (n_samples, n_features)")
    print(f"   - y.shape: {y.shape}")
    print(f"   - Número de features: {spec.n_features()}")
    
    # 3. NORMALIZAÇÃO
    print("\n[3] Normalizando dados...")
    normalizer = DataNormalizer(feature_range=(0, 1))
    X_norm, y_norm = normalizer.fit_transform(X, y)
    print(f"   - X normalizado: min={X_norm.min():.4f}, max={X_norm.max():.4f}")
    print(f"   - y normalizado: min={y_norm.min():.4f}, max={y_norm.max():.4f}")
    
    # 4. SPLIT TEMPORAL
    print("\n[4] Dividindo dados (treino/validação/teste)...")
    splits = temporal_split(X_norm, y_norm, t_index, train_frac=0.70, val_frac=0.15)
    X_train, y_train, t_train = splits["train"]
    X_val, y_val, t_val = splits["val"]
    X_test, y_test, t_test = splits["test"]
    
    print(f"   - Treino:  {X_train.shape[0]} amostras")
    print(f"   - Validação: {X_val.shape[0]} amostras")
    print(f"   - Teste:   {X_test.shape[0]} amostras")
    
    # 5. CRIAR E TREINAR ANFIS
    print("\n[5] Treinando modelo ANFIS...")
    anfis = ANFIS(
        n_features=X_train.shape[1],
        n_mfs_per_feature=3,
        learning_rate=0.01
    )
    
    print(f"   - Configuração: {anfis.get_rules_info()}")
    anfis.train(X_train, y_train, epochs=100, verbose=False)
    print(f"   - Treinamento concluído!")
    
    # 6. AVALIAÇÃO
    print("\n[6] Avaliando modelo...")
    y_train_pred = anfis.predict(X_train)
    y_val_pred = anfis.predict(X_val)
    y_test_pred = anfis.predict(X_test)
    
    mse_train = np.mean((y_train - y_train_pred) ** 2)
    mse_val = np.mean((y_val - y_val_pred) ** 2)
    mse_test = np.mean((y_test - y_test_pred) ** 2)
    
    rmse_train = np.sqrt(mse_train)
    rmse_val = np.sqrt(mse_val)
    rmse_test = np.sqrt(mse_test)
    
    print(f"   - MSE  - Train: {mse_train:.6f}, Val: {mse_val:.6f}, Test: {mse_test:.6f}")
    print(f"   - RMSE - Train: {rmse_train:.6f}, Val: {rmse_val:.6f}, Test: {rmse_test:.6f}")
    
    # 7. CONVERTER PARA ESCALA ORIGINAL
    print("\n[7] Convertendo predições para escala original...")
    y_train_original = normalizer.inverse_transform_y(y_train_pred)
    y_test_original = normalizer.inverse_transform_y(y_test_pred)
    
    mse_train_original = np.mean((normalizer.inverse_transform_y(y_train) - y_train_original) ** 2)
    mse_test_original = np.mean((normalizer.inverse_transform_y(y_test) - y_test_original) ** 2)
    
    print(f"   - MSE (escala original) - Train: {mse_train_original:.6f}, Test: {mse_test_original:.6f}")
    print(f"   - Primeiras 5 predições (escala original): {y_test_original[:5]}")
    
    print("\n" + "=" * 60)
    print("Exemplo concluído com sucesso!")
    print("=" * 60)


if __name__ == "__main__":
    main()
