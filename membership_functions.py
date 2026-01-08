"""
Módulo: Funções de Pertinência
Implementa as funções de pertinência (MF) para fuzzificação.
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple


class MembershipFunction(ABC):
    """Classe abstrata para funções de pertinência."""
    
    @abstractmethod
    def compute(self, x: np.ndarray) -> np.ndarray:
        """Calcula grau de pertinência."""
        pass
    
    @abstractmethod
    def derivative(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula derivadas em relação aos parâmetros.
        
        Returns:
            (dm_da, dm_db, dm_dc) - derivadas em relação a a, b, c
        """
        pass


class TriangularMF(MembershipFunction):
    """Função de pertinência triangular."""
    
    def __init__(self, a: float, b: float, c: float):
        """
        Args:
            a: ponto esquerdo
            b: pico (máximo)
            c: ponto direito
        """
        self.a = a
        self.b = b
        self.c = c
    
    def compute(self, x: np.ndarray) -> np.ndarray:
        """
        Triangular: 
        - 0 se x <= a ou x >= c
        - (x-a)/(b-a) se a < x <= b
        - (c-x)/(c-b) se b < x < c
        """
        y = np.zeros_like(x, dtype=float)
        mask1 = (x > self.a) & (x <= self.b)
        mask2 = (x > self.b) & (x < self.c)
        
        y[mask1] = (x[mask1] - self.a) / (self.b - self.a) if self.b != self.a else 0
        y[mask2] = (self.c - x[mask2]) / (self.c - self.b) if self.c != self.b else 0
        
        return y
    
    def derivative(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula derivadas parciais da função triangular.
        
        ∂μ/∂a = -1/(b-a) para a < x <= b, 0 caso contrário
        ∂μ/∂b = (x-a)/(b-a)² para a < x <= b, (c-x)/(c-b)² para b < x < c
        ∂μ/∂c = 1/(c-b) para b < x < c, 0 caso contrário
        
        Returns:
            (dm_da, dm_db, dm_dc)
        """
        dm_da = np.zeros_like(x, dtype=float)
        dm_db = np.zeros_like(x, dtype=float)
        dm_dc = np.zeros_like(x, dtype=float)
        
        mask1 = (x > self.a) & (x <= self.b)
        mask2 = (x > self.b) & (x < self.c)
        
        # Derivadas para a
        if self.b != self.a:
            dm_da[mask1] = -1.0 / (self.b - self.a)
        
        # Derivadas para b
        if self.b != self.a:
            dm_db[mask1] = -(x[mask1] - self.a) / ((self.b - self.a) ** 2)
        if self.c != self.b:
            dm_db[mask2] = -(self.c - x[mask2]) / ((self.c - self.b) ** 2)
        
        # Derivadas para c
        if self.c != self.b:
            dm_dc[mask2] = 1.0 / (self.c - self.b)
        
        return dm_da, dm_db, dm_dc


class GaussianMF(MembershipFunction):
    """Função de pertinência gaussiana."""
    
    def __init__(self, mean: float, sigma: float):
        """
        Args:
            mean: média (centro)
            sigma: desvio padrão (largura)
        """
        self.mean = mean
        self.sigma = sigma
    
    def compute(self, x: np.ndarray) -> np.ndarray:
        """Gaussiana: exp(-(x-mean)²/(2*sigma²))"""
        return np.exp(-((x - self.mean) ** 2) / (2 * self.sigma ** 2))
    
    def derivative(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula derivadas parciais da função gaussiana.
        
        ∂μ/∂mean = (x-mean)/sigma² * μ(x)
        ∂μ/∂sigma = (x-mean)²/sigma³ * μ(x)
        
        Returns:
            (dm_dmean, dm_dsigma, dm_dsigma) - as duas últimas são iguais
        """
        mu = self.compute(x)
        
        # Para compatibilidade com triangular (3 parâmetros)
        dm_dmean = (x - self.mean) / (self.sigma ** 2) * mu
        dm_dsigma = ((x - self.mean) ** 2) / (self.sigma ** 3) * mu
        
        return dm_dmean, dm_dsigma, dm_dsigma


class TrapezoidalMF(MembershipFunction):
    """Função de pertinência trapezoidal."""
    
    def __init__(self, a: float, b: float, c: float, d: float):
        """
        Args:
            a: ponto esquerdo (início)
            b: início do platô
            c: fim do platô
            d: ponto direito (final)
        """
        self.a = a
        self.b = b
        self.c = c
        self.d = d
    
    def compute(self, x: np.ndarray) -> np.ndarray:
        """
        Trapezoidal:
        - 0 se x <= a ou x >= d
        - (x-a)/(b-a) se a < x < b
        - 1 se b <= x <= c
        - (d-x)/(d-c) se c < x < d
        """
        y = np.zeros_like(x, dtype=float)
        mask1 = (x > self.a) & (x < self.b)
        mask2 = (x >= self.b) & (x <= self.c)
        mask3 = (x > self.c) & (x < self.d)
        
        y[mask1] = (x[mask1] - self.a) / (self.b - self.a) if self.b != self.a else 0
        y[mask2] = 1.0
        y[mask3] = (self.d - x[mask3]) / (self.d - self.c) if self.d != self.c else 0
        
        return y
    
    def derivative(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula derivadas parciais da função trapezoidal.
        
        Returns:
            (dm_da, dm_db, dm_dc) - derivadas em relação aos parâmetros
        """
        dm_da = np.zeros_like(x, dtype=float)
        dm_db = np.zeros_like(x, dtype=float)
        dm_dc = np.zeros_like(x, dtype=float)
        
        mask1 = (x > self.a) & (x < self.b)
        mask2 = (x >= self.b) & (x <= self.c)
        mask3 = (x > self.c) & (x < self.d)
        
        if self.b != self.a:
            dm_da[mask1] = -1.0 / (self.b - self.a)
        if self.b != self.a:
            dm_db[mask1] = -(x[mask1] - self.a) / ((self.b - self.a) ** 2)
        if self.d != self.c:
            dm_dc[mask3] = -(self.d - x[mask3]) / ((self.d - self.c) ** 2)
        
        return dm_da, dm_db, dm_dc
