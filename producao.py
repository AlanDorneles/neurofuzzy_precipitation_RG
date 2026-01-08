"""
Exemplo de Produção: Usar Dual Model Treinado para Prever Amanhã
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from data_preparation import WindowSpec, build_supervised_windows
from normalization import DataNormalizer
from imbalanced_data import DualModelPrecipitation
from anfis import ANFIS
import pickle


class PrecipitationForecast:
    """
    Sistema de previsão de precipitação em produção.
    Treina uma vez, prediz muitas vezes.
    """
    
    def __init__(self, window_spec: WindowSpec):
        """
        Args:
            window_spec: especificação da janela (H, tau, P)
        """
        self.window_spec = window_spec
        self.normalizer = None
        self.dual_model = None
        self.is_trained = False
    
    def train_model(self, df_train: pd.DataFrame, epochs: int = 150):
        """
        Treina o modelo com dados históricos.
        
        Args:
            df_train: DataFrame com 'temp', 'press', 'ur', 'precip'
            epochs: épocas de treinamento
        """
        print("[Treino] Preparando dados...")
        
        # Construir janelas
        X, y, t_index = build_supervised_windows(df_train, self.window_spec)
        
        # Normalizar
        self.normalizer = DataNormalizer(feature_range=(0, 1))
        X_norm, y_norm = self.normalizer.fit_transform(X, y)
        
        # Criar modelos
        classifier = ANFIS(
            n_features=X_norm.shape[1],
            n_mfs_per_feature=3,
            learning_rate=0.01
        )
        regressor = ANFIS(
            n_features=X_norm.shape[1],
            n_mfs_per_feature=3,
            learning_rate=0.01
        )
        
        # Treinar
        self.dual_model = DualModelPrecipitation(classifier, regressor)
        print("[Treino] Treinando classificador...")
        self.dual_model.train_classifier(X_norm, y_norm, epochs=epochs)
        
        print("[Treino] Treinando regressor...")
        self.dual_model.train_regressor(X_norm, y_norm, epochs=epochs)
        
        self.is_trained = True
        print("[Treino] ✓ Modelo treinado com sucesso!")
    
    def save_model(self, filepath: str):
        """Salva modelo em arquivo."""
        data = {
            "normalizer": self.normalizer,
            "dual_model": self.dual_model,
            "is_trained": self.is_trained,
            "window_spec": self.window_spec
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Modelo salvo em: {filepath}")
    
    def load_model(self, filepath: str):
        """Carrega modelo de arquivo."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.normalizer = data["normalizer"]
        self.dual_model = data["dual_model"]
        self.is_trained = data["is_trained"]
        self.window_spec = data["window_spec"]
        print(f"Modelo carregado de: {filepath}")
    
    def predict_next_day(self, df_recent: pd.DataFrame) -> dict:
        """
        Prevê precipitação para o próximo dia.
        
        Args:
            df_recent: DataFrame com últimos H dias de dados
                      Colunas: 'temp', 'press', 'ur', 'precip'
                      Índice: DatetimeIndex
        
        Returns:
            dict com:
            - 'data': data da previsão
            - 'prob_chuva': P(chuva) [0-1]
            - 'quantidade': quantidade estimada em mm
            - 'categorizado': "Sem chuva" / "Leve" / "Intensa"
        """
        if not self.is_trained:
            raise ValueError("Modelo não foi treinado! Use train_model() primeiro.")
        
        if len(df_recent) < self.window_spec.H + 1:
            raise ValueError(
                f"Precisa de pelo menos {self.window_spec.H + 1} dias de dados. "
                f"Recebido: {len(df_recent)}"
            )
        
        # Pega últimos H dias
        df_janela = df_recent.iloc[-(self.window_spec.H + 1):]
        
        # Construir vetor de features manualmente
        features = []
        for col in self.window_spec.feature_cols:
            for h in range(self.window_spec.H + 1):
                features.append(df_janela[col].iloc[-(h + 1)])
        
        X = np.array(features).reshape(1, -1)
        
        # Normalizar
        X_norm, _ = self.normalizer.transform(X)
        
        # Prever com classificador
        prob_chuva = self.dual_model.classifier.predict(X_norm)[0]
        
        # Prever com regressor
        quantidade_norm = self.dual_model.regressor.predict(X_norm)[0]
        quantidade = self.normalizer.inverse_transform_y(np.array([quantidade_norm]))[0]
        
        # Aplicar lógica dual
        if prob_chuva > 0.5:
            # Se classificador prevê chuva, usa regressor
            previsao_final = max(0, quantidade)
        else:
            # Senão, força zero
            previsao_final = 0.0
        
        # Categorizar
        if previsao_final == 0:
            categoria = "☀️ Sem chuva"
        elif previsao_final <= 5:
            categoria = "🌧️ Chuva leve"
        else:
            categoria = "⛈️ Chuva intensa"
        
        return {
            "data": df_recent.index[-1] + timedelta(days=1),
            "prob_chuva": prob_chuva,
            "quantidade_mm": previsao_final,
            "categoria": categoria,
        }
    
    def forecast_7days(self, df_recent: pd.DataFrame) -> pd.DataFrame:
        """
        Prevê para os próximos 7 dias.
        (Usa dados conhecidos + previsões iterativas)
        
        Args:
            df_recent: últimos H dias conhecidos
        
        Returns:
            DataFrame com previsões
        """
        forecasts = []
        df_atual = df_recent.copy()
        
        for day in range(7):
            # Faz previsão para próximo dia
            pred = self.predict_next_day(df_atual)
            
            # Dados climáticos para o próximo dia (usar climatologia ou modelo de clima)
            # Por simplicidade, usa médias históricas
            nova_temp = df_atual['temp'].mean()
            nova_press = df_atual['press'].mean()
            nova_ur = df_atual['ur'].mean()
            
            # Adiciona previsão
            novo_dia = pd.DataFrame({
                'temp': [nova_temp],
                'press': [nova_press],
                'ur': [nova_ur],
                'precip': [pred['quantidade_mm']]
            }, index=[pred['data']])
            
            forecasts.append(novo_dia)
            df_atual = pd.concat([df_atual, novo_dia])
        
        result = pd.concat(forecasts)
        result['categoria'] = result['precip'].apply(
            lambda x: "☀️ Sem chuva" if x == 0 else 
                     "🌧️ Leve" if x <= 5 else 
                     "⛈️ Intensa"
        )
        
        return result


# ============================================================================
# EXEMPLO DE USO EM PRODUÇÃO
# ============================================================================

def exemplo_producao():
    """Exemplo de como usar o modelo em produção."""
    
    print("=" * 70)
    print("SISTEMA DE PREVISÃO DE PRECIPITAÇÃO (1 DIA)")
    print("=" * 70)
    
    # 1. DADOS HISTÓRICOS (treino offline)
    print("\n[FASE 1: TREINO OFFLINE]")
    print("-" * 70)
    
    np.random.seed(42)
    n_days = 365
    dias = np.arange(n_days)
    
    df_historico = pd.DataFrame({
        "temp": 20 + 8*np.sin(2*np.pi*dias/365) + np.random.randn(n_days)*2,
        "press": 1013 + 2*np.sin(2*np.pi*dias/365 + 1) + np.random.randn(n_days)*1,
        "ur": 70 + 15*np.sin(2*np.pi*dias/365 + 2) + np.random.randn(n_days)*3,
    }, index=pd.date_range("2023-01-01", periods=n_days, freq="D"))
    
    precip = np.zeros(n_days)
    rain_days = np.random.choice(n_days, size=int(n_days*0.3), replace=False)
    precip[rain_days] = np.random.exponential(scale=8, size=len(rain_days))
    intense_idx = np.random.choice(rain_days, size=max(1, len(rain_days)//10), replace=False)
    precip[intense_idx] = np.random.exponential(scale=30, size=len(intense_idx))
    df_historico["precip"] = np.clip(precip, 0, 150)
    
    print(f"Dados históricos: {len(df_historico)} dias")
    print(f"Período: {df_historico.index[0].date()} a {df_historico.index[-1].date()}")
    
    # 2. TREINAR MODELO
    print("\n[Treinando modelo (pode levar alguns segundos)...]")
    
    window_spec = WindowSpec(
        target_col="precip",
        feature_cols=["temp", "press", "ur"],
        H=3, tau=1, P=1
    )
    
    forecast_system = PrecipitationForecast(window_spec)
    forecast_system.train_model(df_historico, epochs=100)
    
    # 3. SALVAR MODELO (opcional)
    # forecast_system.save_model("modelo_precipitacao.pkl")
    
    # ========================================================================
    # 4. USAR EM PRODUÇÃO (dados recentes)
    # ========================================================================
    print("\n" + "=" * 70)
    print("[FASE 2: PREVISÃO EM TEMPO REAL]")
    print("=" * 70)
    
    # Simula dados dos últimos 3 dias
    df_recentes = df_historico.iloc[-3:].copy()
    
    print(f"\nDados recentes (últimos 3 dias):")
    print(df_recentes)
    
    # 5. PREVISÃO PARA AMANHÃ
    print("\n" + "-" * 70)
    print("PREVISÃO PARA AMANHÃ")
    print("-" * 70)
    
    pred = forecast_system.predict_next_day(df_recentes)
    
    print(f"\nData: {pred['data'].date()}")
    print(f"Probabilidade de chuva: {pred['prob_chuva']*100:.1f}%")
    print(f"Quantidade prevista: {pred['quantidade_mm']:.1f} mm")
    print(f"Situação: {pred['categoria']}")
    
    # 6. PREVISÃO PARA 7 DIAS (BONUS)
    print("\n" + "-" * 70)
    print("PREVISÃO PARA PRÓXIMOS 7 DIAS")
    print("-" * 70)
    
    forecast_7 = forecast_system.forecast_7days(df_recentes)
    
    print("\nData       | Precip (mm) | Categoria")
    print("-" * 50)
    for idx, row in forecast_7.iterrows():
        print(f"{idx.date()} | {row['precip']:11.1f} | {row['categoria']}")
    
    print("\n" + "=" * 70)
    print("Previsão concluída!")
    print("=" * 70)


if __name__ == "__main__":
    exemplo_producao()
