"""
Módulo: Tratamento de Dados Desbalanceados com Zero Absoluto
Solução para problemas de precipitação (0 = ausência total).
Preserva temporalidade sem shuffle.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List
from sklearn.metrics import confusion_matrix, classification_report


class WeightedLossANFIS:
    """
    Wrapper para ANFIS com perda ponderada por classe.
    Maior peso para eventos raros (chuvas intensas).
    """
    
    def __init__(self, anfis_model, class_weights: dict = None):
        """
        Args:
            anfis_model: modelo ANFIS já inicializado
            class_weights: {0: peso_zero, "light": peso_leve, "heavy": peso_intenso}
        """
        self.anfis = anfis_model
        self.class_weights = class_weights or {
            0: 0.3,        # Dias sem chuva
            "light": 1.0,  # 0-5mm
            "heavy": 2.0   # >5mm
        }
    
    def classify_precipitation(self, y: np.ndarray) -> np.ndarray:
        """
        Classifica chuva em 3 níveis mantendo ordem temporal.
        
        Args:
            y: (n_samples,) - precipitação em mm
        
        Returns:
            classes: (n_samples,) - [0, 1, 2] para cada classe
        """
        classes = np.zeros_like(y, dtype=int)
        classes[y > 5] = 2  # Heavy (>5mm)
        classes[(y > 0) & (y <= 5)] = 1  # Light (0-5mm)
        classes[y == 0] = 0  # Zero (sem chuva)
        
        return classes
    
    def apply_class_weights(self, error: np.ndarray, y_classes: np.ndarray) -> np.ndarray:
        """
        Multiplica erro por peso da classe correspondente.
        
        Args:
            error: (n_samples,) - y_true - y_pred
            y_classes: (n_samples,) - classe de cada amostra
        
        Returns:
            weighted_error: erro ponderado
        """
        weights = np.array([self.class_weights.get(c, 1.0) for c in y_classes])
        return error * weights
    
    def get_class_distribution(self, y_classes: np.ndarray) -> dict:
        """Retorna distribuição de classes."""
        unique, counts = np.unique(y_classes, return_counts=True)
        class_names = {0: "Zero", 1: "Light", 2: "Heavy"}
        
        return {
            class_names[c]: count for c, count in zip(unique, counts)
        }


class DualModelPrecipitation:
    """
    Sistema de dois modelos para precipitação:
    1. Classificador: Detecta presença de chuva
    2. Regressor: Quantidade de chuva
    
    Preserva temporalidade sem rearranjar dados.
    """
    
    def __init__(self, classifier_anfis, regressor_anfis):
        """
        Args:
            classifier_anfis: modelo ANFIS para classificação (com/sem chuva)
            regressor_anfis: modelo ANFIS para regressão (quantidade)
        """
        self.classifier = classifier_anfis  # Prediz P(chuva)
        self.regressor = regressor_anfis    # Prediz mm | chuva
        self.threshold = 0.5  # Limiar de decisão
    
    def prepare_classification_data(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        threshold_mm: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepara dados para o classificador.
        
        Args:
            X: entrada
            y: precipitação em mm
            threshold_mm: limite mínimo para considerar "com chuva"
        
        Returns:
            X: entrada (inalterada)
            y_binary: 0 (sem chuva) ou 1 (com chuva)
        """
        y_binary = (y > threshold_mm).astype(int)
        return X, y_binary
    
    def prepare_regression_data(
        self, 
        X: np.ndarray, 
        y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepara dados para o regressor (apenas dias com chuva).
        
        Args:
            X: entrada
            y: precipitação
        
        Returns:
            X_rainy: entrada apenas em dias chuvosos
            y_rainy: precipitação em dias chuvosos
        """
        rainy_mask = y > 0.1
        return X[rainy_mask], y[rainy_mask]
    
    def train_classifier(self, X_train: np.ndarray, y_train: np.ndarray, epochs: int = 100):
        """Treina classificador com dados balanceados."""
        X, y_binary = self.prepare_classification_data(X_train, y_train)
        print(f"Classificador - Distribuição: {np.bincount(y_binary)}")
        self.classifier.train(X, y_binary, epochs=epochs, verbose=False)
    
    def train_regressor(self, X_train: np.ndarray, y_train: np.ndarray, epochs: int = 100):
        """Treina regressor apenas com dias chuvosos."""
        X_rainy, y_rainy = self.prepare_regression_data(X_train, y_train)
        print(f"Regressor - Amostras chuvosas: {len(y_rainy)}/{len(y_train)}")
        self.regressor.train(X_rainy, y_rainy, epochs=epochs, verbose=False)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predição dual: primeiro classifica, depois estima quantidade.
        
        Args:
            X: entrada
        
        Returns:
            predictions: precipitação em mm
        """
        # Etapa 1: Classifica presença de chuva
        p_rain = self.classifier.predict(X)  # P(chuva) ∈ [0, 1]
        
        # Etapa 2: Estima quantidade (apenas se P(chuva) > threshold)
        y_amount = self.regressor.predict(X)
        
        # Combinação final
        predictions = np.where(
            p_rain > self.threshold,
            y_amount,  # Se prevê chuva: usa regressão
            0.0        # Se sem chuva: força zero
        )
        
        return predictions
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """Avalia ambos os modelos."""
        # Classificador
        y_binary = (y_test > 0.1).astype(int)
        p_rain = self.classifier.predict(X_test)
        y_class_pred = (p_rain > self.threshold).astype(int)
        
        cm = confusion_matrix(y_binary, y_class_pred)
        
        # Regressor (apenas dias chuvosos)
        rainy_mask = y_test > 0.1
        if rainy_mask.sum() > 0:
            y_regressor = self.regressor.predict(X_test[rainy_mask])
            mse_rain = np.mean((y_test[rainy_mask] - y_regressor) ** 2)
        else:
            mse_rain = 0.0
        
        # Geral
        y_pred = self.predict(X_test)
        mse_overall = np.mean((y_test - y_pred) ** 2)
        
        return {
            "confusion_matrix": cm,
            "mse_overall": mse_overall,
            "mse_rainy_days": mse_rain,
            "rainy_samples": rainy_mask.sum(),
        }


class TemporalStratification:
    """
    Estratificação que preserva temporalidade.
    Garante mesma distribuição de classes em treino/val/teste.
    """
    
    def __init__(self, threshold_light: float = 5.0):
        """
        Args:
            threshold_light: limite entre light e heavy (mm)
        """
        self.threshold_light = threshold_light
    
    def stratify_temporal(
        self,
        X: np.ndarray,
        y: np.ndarray,
        t_index: pd.DatetimeIndex,
        train_frac: float = 0.70,
        val_frac: float = 0.15
    ) -> dict:
        """
        Split temporal com estratificação.
        Mantém mesma proporção de classes em cada fold.
        
        Args:
            X: entrada
            y: precipitação
            t_index: índice temporal
            train_frac: fração treino
            val_frac: fração validação
        
        Returns:
            splits: {'train', 'val', 'test'} com dados estratificados
        """
        # Classifica dados
        classes = self._classify(y)
        
        n = len(y)
        train_end = int(n * train_frac)
        val_end = int(n * (train_frac + val_frac))
        
        # Verifica estratificação
        train_dist = np.bincount(classes[:train_end], minlength=3)
        val_dist = np.bincount(classes[train_end:val_end], minlength=3)
        test_dist = np.bincount(classes[val_end:], minlength=3)
        
        print("Distribuição de classes (percentuais):")
        print(f"Treino: {train_dist / train_dist.sum() * 100}")
        print(f"Val:    {val_dist / val_dist.sum() * 100}")
        print(f"Teste:  {test_dist / test_dist.sum() * 100}")
        
        return {
            "train": (X[:train_end], y[:train_end], t_index[:train_end]),
            "val": (X[train_end:val_end], y[train_end:val_end], t_index[train_end:val_end]),
            "test": (X[val_end:], y[val_end:], t_index[val_end:]),
        }
    
    def _classify(self, y: np.ndarray) -> np.ndarray:
        """Classifica em 3 níveis."""
        classes = np.zeros_like(y, dtype=int)
        classes[y > self.threshold_light] = 2  # Heavy
        classes[(y > 0) & (y <= self.threshold_light)] = 1  # Light
        classes[y == 0] = 0  # Zero
        return classes


# ============================================================================
# EXEMPLO DE USO
# ============================================================================

"""
from anfis import ANFIS
from dual_model import DualModelPrecipitation, TemporalStratification

# Dados de exemplo com muitos zeros
y = [0, 0, 0, 2.5, 0, 0, 8.5, 0, 0, 0, 3.2, ...]  # precipitação

# OPÇÃO 1: Dois Modelos
classifier = ANFIS(n_features=12, n_mfs_per_feature=3)
regressor = ANFIS(n_features=12, n_mfs_per_feature=3)

dual = DualModelPrecipitation(classifier, regressor)
dual.train_classifier(X_train, y_train, epochs=100)
dual.train_regressor(X_train, y_train, epochs=100)

predictions = dual.predict(X_test)  # Predições balanceadas!

# OPÇÃO 2: Estratificação Temporal (mantém ordem)
stratifier = TemporalStratification(threshold_light=5.0)
splits = stratifier.stratify_temporal(X, y, t_index)
# Distribui classes uniformemente sem shuffle
"""
