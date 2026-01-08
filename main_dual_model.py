"""
Exemplo Prático: Dual Model para Previsão de Precipitação (1 dia)
Classifica: Vai chover amanhã?
Regride: Se chover, quanto vai cair?
"""

import numpy as np
import pandas as pd
from data_preparation import WindowSpec, build_supervised_windows, temporal_split
from normalization import DataNormalizer
from imbalanced_data import DualModelPrecipitation, TemporalStratification
from anfis import ANFIS
from utils import calculate_metrics


def main_dual_model_1day():
    """Previsão de precipitação para 1 dia usando Dual Model."""
    
    print("=" * 75)
    print("PREVISÃO DE PRECIPITAÇÃO (1 DIA) - DUAL MODEL ANFIS")
    print("=" * 75)
    
    # ========================================================================
    # 1. GERAÇÃO DE DADOS REALISTAS COM ZEROS
    # ========================================================================
    print("\n[1] Gerando série temporal com precipitação realista...")
    np.random.seed(42)
    n_samples = 365  # 1 ano de dados
    
    # Padrão sazonal de chuva
    dias = np.arange(n_samples)
    
    # Dados climáticos com padrão sazonal
    df_data = pd.DataFrame({
        "temp": 20 + 8*np.sin(2*np.pi*dias/365) + np.random.randn(n_samples)*2,
        "press": 1013 + 2*np.sin(2*np.pi*dias/365 + 1) + np.random.randn(n_samples)*1,
        "ur": 70 + 15*np.sin(2*np.pi*dias/365 + 2) + np.random.randn(n_samples)*3,
    }, index=pd.date_range("2023-01-01", periods=n_samples, freq="D"))
    
    # Precipitação: MUITO desbalanceada (muitos zeros!)
    precip = np.zeros(n_samples)
    # 70% sem chuva (zeros)
    rain_days = np.random.choice(n_samples, size=int(n_samples*0.3), replace=False)
    # Dias com chuva: distribuição exponencial
    precip[rain_days] = np.random.exponential(scale=8, size=len(rain_days))
    # Alguns eventos intensos (>20mm)
    intense_idx = np.random.choice(rain_days, size=max(1, len(rain_days)//10), replace=False)
    precip[intense_idx] = np.random.exponential(scale=30, size=len(intense_idx))
    
    df_data["precip"] = np.clip(precip, 0, 150)  # Limita em 150mm
    
    print(f"   Série temporal: {len(df_data)} dias")
    print(f"   Período: {df_data.index[0]} a {df_data.index[-1]}")
    print(f"\n   Estatísticas de precipitação:")
    print(f"   - Dias com chuva (>0.1mm): {(df_data['precip'] > 0.1).sum()}/{len(df_data)} ({(df_data['precip'] > 0.1).sum()/len(df_data)*100:.1f}%)")
    print(f"   - Dias sem chuva (=0): {(df_data['precip'] == 0).sum()}/{len(df_data)} ({(df_data['precip'] == 0).sum()/len(df_data)*100:.1f}%)")
    print(f"   - Média precipitação: {df_data['precip'].mean():.2f}mm")
    print(f"   - Max precipitação: {df_data['precip'].max():.2f}mm")
    
    # ========================================================================
    # 2. CONSTRUÇÃO DE JANELAS TEMPORAIS (H=3, P=1)
    # ========================================================================
    print("\n[2] Construindo janelas temporais (H=3 lags, P=1 dia)...")
    
    spec = WindowSpec(
        target_col="precip",
        feature_cols=["temp", "press", "ur"],
        H=3,      # 3 dias anteriores
        tau=1,    # diários
        P=1       # prever 1 dia à frente
    )
    
    X, y, t_index = build_supervised_windows(df_data, spec)
    print(f"   - Janelas construídas: X shape {X.shape}, y shape {y.shape}")
    print(f"   - Features por amostra: {spec.n_features()}")
    print(f"   - Valores y: min={y.min():.2f}, max={y.max():.2f}, mean={y.mean():.2f}")
    
    # ========================================================================
    # 3. NORMALIZAÇÃO
    # ========================================================================
    print("\n[3] Normalizando dados...")
    normalizer = DataNormalizer(feature_range=(0, 1))
    X_norm, y_norm = normalizer.fit_transform(X, y)
    print(f"   - X normalizado: [{X_norm.min():.3f}, {X_norm.max():.3f}]")
    print(f"   - y normalizado: [{y_norm.min():.3f}, {y_norm.max():.3f}]")
    
    # ========================================================================
    # 4. SPLIT TEMPORAL COM ESTRATIFICAÇÃO
    # ========================================================================
    print("\n[4] Dividindo dados temporalmente com estratificação...")
    
    stratifier = TemporalStratification(threshold_light=5.0)
    splits = stratifier.stratify_temporal(
        X_norm, y_norm, t_index,
        train_frac=0.60, val_frac=0.20
    )
    
    X_train, y_train, t_train = splits["train"]
    X_val, y_val, t_val = splits["val"]
    X_test, y_test, t_test = splits["test"]
    
    print(f"   - Treino: {len(X_train)} amostras ({len(X_train)/len(X_norm)*100:.1f}%)")
    print(f"   - Validação: {len(X_val)} amostras ({len(X_val)/len(X_norm)*100:.1f}%)")
    print(f"   - Teste: {len(X_test)} amostras ({len(X_test)/len(X_norm)*100:.1f}%)")
    
    # ========================================================================
    # 5. CRIAR MODELOS ANFIS
    # ========================================================================
    print("\n[5] Criando modelos ANFIS...")
    
    # Classificador: Detecta presença de chuva
    print("\n   [5a] Classificador (vai chover sim/não?)")
    classifier = ANFIS(
        n_features=X_train.shape[1],
        n_mfs_per_feature=3,
        learning_rate=0.01
    )
    
    # Regressor: Estima quantidade de chuva
    print("   [5b] Regressor (quanto vai chover?)")
    regressor = ANFIS(
        n_features=X_train.shape[1],
        n_mfs_per_feature=3,
        learning_rate=0.01
    )
    
    # ========================================================================
    # 6. INICIALIZAR DUAL MODEL
    # ========================================================================
    print("\n[6] Inicializando Dual Model...")
    dual_model = DualModelPrecipitation(classifier, regressor)
    
    # ========================================================================
    # 7. TREINAR CLASSIFICADOR
    # ========================================================================
    print("\n[7] Treinando Classificador (binary: chuva sim/não)...")
    
    X_class, y_class = dual_model.prepare_classification_data(X_train, y_train)
    print(f"   Distribuição treino: {dual_model.classifier.fuzzification}")
    print(f"   Classes no treino: {np.bincount(y_class)}")
    
    dual_model.train_classifier(X_train, y_train, epochs=150)
    print("   ✓ Classificador treinado!")
    
    # ========================================================================
    # 8. TREINAR REGRESSOR
    # ========================================================================
    print("\n[8] Treinando Regressor (quantidade em dias chuvosos)...")
    
    dual_model.train_regressor(X_train, y_train, epochs=150)
    print("   ✓ Regressor treinado!")
    
    # ========================================================================
    # 9. AVALIAR NO CONJUNTO DE VALIDAÇÃO
    # ========================================================================
    print("\n[9] Avaliando no conjunto de Validação...")
    
    eval_results = dual_model.evaluate(X_val, y_val)
    print(f"\n   Matriz de Confusão (Classificador):")
    print(f"   {eval_results['confusion_matrix']}")
    print(f"   MSE Global (Val): {eval_results['mse_overall']:.6f}")
    print(f"   MSE Dias Chuvosos (Val): {eval_results['mse_rainy_days']:.6f}")
    print(f"   Amostras chuvosas: {eval_results['rainy_samples']}/{len(y_val)}")
    
    # ========================================================================
    # 10. PREVISÕES NO CONJUNTO DE TESTE
    # ========================================================================
    print("\n[10] Fazendo previsões no conjunto de Teste...")
    
    y_pred = dual_model.predict(X_test)
    y_pred_denorm = normalizer.inverse_transform_y(y_pred)
    y_test_denorm = normalizer.inverse_transform_y(y_test)
    
    # Métricas gerais
    mse_test = np.mean((y_test_denorm - y_pred_denorm) ** 2)
    rmse_test = np.sqrt(mse_test)
    mae_test = np.mean(np.abs(y_test_denorm - y_pred_denorm))
    
    print(f"\n   Métricas Gerais (Teste):")
    print(f"   - MSE: {mse_test:.4f}")
    print(f"   - RMSE: {rmse_test:.4f} mm")
    print(f"   - MAE: {mae_test:.4f} mm")
    
    # Métricas por classe
    rain_mask = y_test_denorm > 0.1
    if rain_mask.sum() > 0:
        mse_rain_test = np.mean((y_test_denorm[rain_mask] - y_pred_denorm[rain_mask]) ** 2)
        mae_rain_test = np.mean(np.abs(y_test_denorm[rain_mask] - y_pred_denorm[rain_mask]))
        print(f"\n   Dias com Chuva (Teste, n={rain_mask.sum()}):")
        print(f"   - MSE: {mse_rain_test:.4f}")
        print(f"   - MAE: {mae_rain_test:.4f} mm")
    
    no_rain_mask = y_test_denorm == 0
    if no_rain_mask.sum() > 0:
        mse_norain_test = np.mean((y_test_denorm[no_rain_mask] - y_pred_denorm[no_rain_mask]) ** 2)
        mae_norain_test = np.mean(np.abs(y_test_denorm[no_rain_mask] - y_pred_denorm[no_rain_mask]))
        print(f"\n   Dias sem Chuva (Teste, n={no_rain_mask.sum()}):")
        print(f"   - MSE: {mse_norain_test:.4f}")
        print(f"   - MAE: {mae_norain_test:.4f} mm")
    
    # ========================================================================
    # 11. EXEMPLOS DE PREVISÃO (ÚLTIMAS 5 AMOSTRAS)
    # ========================================================================
    print("\n[11] Exemplos de Previsão (últimas 5 dias de teste):")
    print("\n   Data         | Y_Real | Y_Pred | Erro  | Status")
    print("   " + "-" * 60)
    
    for i in range(max(0, len(X_test)-5), len(X_test)):
        data = t_test[i].strftime("%Y-%m-%d")
        y_real = y_test_denorm[i]
        y_pred = y_pred_denorm[i]
        erro = y_real - y_pred
        
        if y_real > 0.1:
            status = "🌧️  Chuva"
        else:
            status = "☀️  Sem chuva"
        
        print(f"   {data} | {y_real:6.1f} | {y_pred:6.1f} | {erro:6.1f} | {status}")
    
    # ========================================================================
    # 12. RESUMO FINAL
    # ========================================================================
    print("\n" + "=" * 75)
    print("RESUMO DO DUAL MODEL")
    print("=" * 75)
    print(f"""
    ✓ Classificador: Detecta presença de chuva
      - Accuracy: {(eval_results['confusion_matrix'].trace() / eval_results['confusion_matrix'].sum() * 100):.1f}%
    
    ✓ Regressor: Estima quantidade nos dias chuvosos
      - RMSE dias chuvosos: {np.sqrt(eval_results['mse_rainy_days']):.2f} mm
    
    ✓ Previsão Dual:
      - RMSE geral: {rmse_test:.2f} mm
      - MAE geral: {mae_test:.2f} mm
      
    ✓ Vantagens:
      - Preserva temporalidade (sem shuffle)
      - Lida bem com zeros (70% dos dados)
      - Interpretável: primeiro "vai chover?", depois "quanto?"
      - Não sofre com desbalanceamento
    """)
    
    print("=" * 75)
    print("Previsão para o próximo dia está pronta!")
    print("=" * 75)


if __name__ == "__main__":
    main_dual_model_1day()
