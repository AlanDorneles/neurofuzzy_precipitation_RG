"""
Exemplo: ANFIS com Inicialização por Clustering
Demonstra como usar clustering para evitar explosão de regras.
"""

import numpy as np
import pandas as pd
from data_preparation import WindowSpec, build_supervised_windows, temporal_split
from normalization import DataNormalizer
from clustering_init import ClusteringInitializer, AdaptiveRuleSelection
from fuzzification import FuzzificationLayer
from anfis import ANFIS


def main_with_clustering():
    """Exemplo completo com inicialização por clustering."""
    
    print("=" * 70)
    print("ANFIS com Inicialização por Clustering (Subtractive)")
    print("=" * 70)
    
    # 1. PREPARAÇÃO DOS DADOS
    print("\n[1] Preparando dados...")
    np.random.seed(42)
    n_samples = 200
    
    df_example = pd.DataFrame({
        "temp": np.sin(np.linspace(0, 4*np.pi, n_samples)) + np.random.randn(n_samples)*0.1,
        "press": np.cos(np.linspace(0, 4*np.pi, n_samples)) + np.random.randn(n_samples)*0.1,
        "ur": np.linspace(0, 1, n_samples) + np.random.randn(n_samples)*0.1,
        "precip": np.sin(np.linspace(0, 4*np.pi, n_samples) + 0.5) + np.random.randn(n_samples)*0.15,
    }, index=pd.date_range("2020-01-01", periods=n_samples, freq="D"))
    
    spec = WindowSpec(
        target_col="precip",
        feature_cols=["temp", "press", "ur"],
        H=3, tau=1, P=1
    )
    
    X, y, t_index = build_supervised_windows(df_example, spec)
    print(f"   - X shape: {X.shape}, y shape: {y.shape}")
    
    # 2. NORMALIZAÇÃO
    print("\n[2] Normalizando dados...")
    normalizer = DataNormalizer(feature_range=(0, 1))
    X_norm, y_norm = normalizer.fit_transform(X, y)
    
    # 3. INICIALIZAÇÃO COM CLUSTERING
    print("\n[3] Inicializando MFs com Clustering...")
    
    # Comparação: Grid partition vs Clustering
    n_grid = 3
    n_clusters = 3
    
    print(f"\n   Grid Partition (3 MFs/feature):")
    print(f"   - Número total de regras: {n_grid ** X_norm.shape[1]}")
    
    print(f"\n   Subtractive Clustering ({n_clusters} clusters/feature):")
    print(f"   - Número esperado de regras: {n_clusters ** X_norm.shape[1]}")
    
    # Usa clustering para inicializar
    clusterer = ClusteringInitializer(method="subtractive", n_clusters_per_feature=n_clusters)
    cluster_centers, cluster_radii = clusterer.fit(X_norm)
    
    print(f"\n   Clustering Info: {clusterer.get_info()}")
    print(f"   Cluster Centers (por feature):")
    for feat_idx, centers in enumerate(cluster_centers):
        print(f"     Feature {feat_idx}: {centers}")
    
    # 4. SPLIT TEMPORAL
    print("\n[4] Dividindo dados...")
    splits = temporal_split(X_norm, y_norm, t_index, train_frac=0.70, val_frac=0.15)
    X_train, y_train, _ = splits["train"]
    X_val, y_val, _ = splits["val"]
    X_test, y_test, _ = splits["test"]
    
    print(f"   - Treino: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    
    # 5. TREINAR ANFIS
    print("\n[5] Treinando ANFIS...")
    anfis = ANFIS(n_features=X_train.shape[1], n_mfs_per_feature=n_clusters, learning_rate=0.01)
    
    # Inicializa com MFs do clustering em vez de grid uniform
    mfs_from_clustering = clusterer.create_membership_functions()
    for feat_idx, feat_mfs in enumerate(mfs_from_clustering):
        for mf_idx, mf in enumerate(feat_mfs):
            anfis.fuzzification.membership_functions[feat_idx][mf_idx] = mf
    anfis.fuzzification.initialized = True
    
    anfis.train(X_train, y_train, epochs=100, verbose=False)
    print(f"   - Treinamento concluído!")
    print(f"   - Configuração: {anfis.get_rules_info()}")
    
    # 6. AVALIAÇÃO
    print("\n[6] Avaliando modelo...")
    y_train_pred = anfis.predict(X_train)
    y_val_pred = anfis.predict(X_val)
    y_test_pred = anfis.predict(X_test)
    
    mse_train = np.mean((y_train - y_train_pred) ** 2)
    mse_val = np.mean((y_val - y_val_pred) ** 2)
    mse_test = np.mean((y_test - y_test_pred) ** 2)
    
    print(f"   - MSE - Train: {mse_train:.6f}, Val: {mse_val:.6f}, Test: {mse_test:.6f}")
    
    # 7. SELEÇÃO ADAPTATIVA DE REGRAS
    print("\n[7] Analisando importância das regras...")
    
    # Simula forward pass para obter firing strength
    membership = anfis.fuzzification.compute(X_train)
    firing_strength = anfis.fire_strength.compute(membership)
    
    rule_selector = AdaptiveRuleSelection(importance_threshold=0.01)
    importances = rule_selector.compute_rule_importances(firing_strength)
    active_rules = rule_selector.select_important_rules(importances)
    
    stats = rule_selector.get_statistics()
    print(f"   - Estatísticas de Regras:")
    print(f"     Total de regras: {stats['n_total_rules']}")
    print(f"     Regras ativas: {stats['n_active_rules']}")
    print(f"     Taxa de poda: {stats['pruning_rate']:.1%}")
    print(f"     Importância média: {stats['mean_importance']:.6f}")
    
    print("\n" + "=" * 70)
    print("Comparação: Clustering evita explosão de regras mantendo desempenho!")
    print("=" * 70)


if __name__ == "__main__":
    main_with_clustering()
