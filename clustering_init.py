"""
Módulo: Inicialização com Clustering
Usa Subtractive Clustering ou Fuzzy C-Means para posicionar MFs de forma inteligente,
evitando explosão de regras.
"""

import numpy as np
from typing import Tuple, List
from sklearn.cluster import KMeans
from membership_functions import TriangularMF


class ClusteringInitializer:
    """
    Inicializa MFs baseado em clustering automático dos dados.
    Evita grid partition e explosão de regras.
    """
    
    def __init__(self, method: str = "kmeans", n_clusters_per_feature: int = 3):
        """
        Args:
            method: "kmeans" ou "subtractive"
            n_clusters_per_feature: número de clusters por feature
        """
        self.method = method
        self.n_clusters_per_feature = n_clusters_per_feature
        self.cluster_centers = None
        self.cluster_radii = None
    
    def fit(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encontra centros de cluster nos dados.
        
        Args:
            X: matriz de entrada (n_samples, n_features)
        
        Returns:
            cluster_centers: (n_features, n_clusters)
            cluster_radii: (n_features, n_clusters) - largura estimada
        """
        n_features = X.shape[1]
        self.cluster_centers = np.zeros((n_features, self.n_clusters_per_feature))
        self.cluster_radii = np.zeros((n_features, self.n_clusters_per_feature))
        
        if self.method == "kmeans":
            self._fit_kmeans(X)
        elif self.method == "subtractive":
            self._fit_subtractive(X)
        else:
            raise ValueError(f"Method '{self.method}' não suportado")
        
        return self.cluster_centers, self.cluster_radii
    
    def _fit_kmeans(self, X: np.ndarray):
        """Usa K-Means para clustering por feature."""
        for feat_idx in range(X.shape[1]):
            x_feat = X[:, feat_idx:feat_idx+1]
            
            kmeans = KMeans(
                n_clusters=self.n_clusters_per_feature,
                random_state=42,
                n_init=10
            )
            kmeans.fit(x_feat)
            
            centers = kmeans.cluster_centers_.ravel()
            self.cluster_centers[feat_idx] = np.sort(centers)
            
            # Raio = distância média ao centro mais próximo
            distances = np.abs(x_feat - self.cluster_centers[feat_idx])
            self.cluster_radii[feat_idx] = distances.mean(axis=0)
    
    def _fit_subtractive(self, X: np.ndarray):
        """
        Subtractive Clustering - mais eficiente que K-Means.
        Identifica pontos potenciais como centros.
        """
        for feat_idx in range(X.shape[1]):
            x_feat = X[:, feat_idx].flatten()
            
            # Normaliza dados
            x_min, x_max = x_feat.min(), x_feat.max()
            x_norm = (x_feat - x_min) / (x_max - x_min + 1e-10)
            
            # Raio de vizinhança
            ra = 0.5  # raio de influência
            
            # Calcula potencial de cada ponto
            centers = []
            potentials = np.ones(len(x_norm))
            
            for _ in range(self.n_clusters_per_feature):
                if len(x_norm) == 0:
                    break
                
                # Encontra ponto com maior potencial
                idx = np.argmax(potentials)
                center = x_norm[idx]
                centers.append(center)
                
                # Reduz potencial dos vizinhos
                distances = np.abs(x_norm - center)
                potentials *= np.exp(-(distances ** 2) / (ra ** 2))
            
            # Desnormaliza centros
            centers = np.array(centers) * (x_max - x_min) + x_min
            self.cluster_centers[feat_idx] = np.sort(centers)
            
            # Estima raios
            for i, center in enumerate(self.cluster_centers[feat_idx]):
                distances = np.abs(x_feat - center)
                self.cluster_radii[feat_idx, i] = distances.mean()
    
    def create_membership_functions(self) -> List[List[TriangularMF]]:
        """
        Cria funções de pertinência triangulares baseadas nos clusters.
        
        Returns:
            List[List[TriangularMF]] - MFs para cada feature
        """
        mfs = []
        
        for feat_idx in range(self.cluster_centers.shape[0]):
            feat_mfs = []
            centers = self.cluster_centers[feat_idx]
            radii = self.cluster_radii[feat_idx]
            
            for i, (center, radius) in enumerate(zip(centers, radii)):
                # Cria triangular: a (esq), b (pico), c (dir)
                a = center - radius
                b = center
                c = center + radius
                
                # Garante que triangles se sobrepõem
                if i > 0:
                    # Sobrepõe com o anterior
                    prev_center = centers[i-1]
                    prev_radius = radii[i-1]
                    a = max(a, prev_center)
                
                if i < len(centers) - 1:
                    # Sobrepõe com o próximo
                    next_center = centers[i+1]
                    next_radius = radii[i+1]
                    c = min(c, next_center)
                
                feat_mfs.append(TriangularMF(a, b, c))
            
            mfs.append(feat_mfs)
        
        return mfs
    
    def get_n_rules(self) -> int:
        """Retorna número esperado de regras."""
        return self.n_clusters_per_feature ** self.cluster_centers.shape[0]
    
    def get_info(self) -> dict:
        """Retorna informações sobre o clustering."""
        return {
            "method": self.method,
            "n_clusters_per_feature": self.n_clusters_per_feature,
            "n_rules": self.get_n_rules(),
            "cluster_centers_shape": self.cluster_centers.shape if self.cluster_centers is not None else None,
        }


class AdaptiveRuleSelection:
    """
    Seleciona automaticamente quais regras manter baseado em importância.
    Reduz explosão de regras.
    """
    
    def __init__(self, importance_threshold: float = 0.01):
        """
        Args:
            importance_threshold: limiar mínimo de importância (0-1)
        """
        self.importance_threshold = importance_threshold
        self.rule_importances = None
        self.active_rules = None
    
    def compute_rule_importances(self, firing_strength: np.ndarray) -> np.ndarray:
        """
        Calcula importância de cada regra como média do firing strength.
        
        Args:
            firing_strength: (n_samples, n_rules)
        
        Returns:
            importances: (n_rules,) - importância de cada regra
        """
        importances = firing_strength.mean(axis=0)
        importances = importances / (importances.sum() + 1e-10)
        return importances
    
    def select_important_rules(
        self, importances: np.ndarray
    ) -> np.ndarray:
        """
        Seleciona regras com importância acima do limiar.
        
        Args:
            importances: (n_rules,)
        
        Returns:
            active_rules: (n_active_rules,) - índices das regras ativas
        """
        self.rule_importances = importances
        self.active_rules = np.where(importances > self.importance_threshold)[0]
        return self.active_rules
    
    def get_statistics(self) -> dict:
        """Retorna estatísticas de seleção de regras."""
        if self.rule_importances is None:
            return {}
        
        return {
            "n_total_rules": len(self.rule_importances),
            "n_active_rules": len(self.active_rules) if self.active_rules is not None else 0,
            "pruning_rate": (1 - len(self.active_rules) / len(self.rule_importances)) if self.active_rules is not None else 0,
            "mean_importance": self.rule_importances.mean(),
            "max_importance": self.rule_importances.max(),
        }
