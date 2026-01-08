"""
Módulo: Backward Pass (Retropropagação Completa)
Implementa o backward pass completo para otimizar todos os parâmetros do ANFIS.
"""

import numpy as np
from typing import Tuple, Dict


class BackwardPass:
    """
    Implementa a retropropagação completa do ANFIS (Hybrid Learning).
    
    Atualiza:
    - Parâmetros de consequente (via gradient descent)
    - Parâmetros de MFs (premissas) (via gradient descent)
    """
    
    def __init__(self, learning_rate_consequent: float = 0.01, 
                 learning_rate_mf: float = 0.001):
        """
        Args:
            learning_rate_consequent: taxa de aprendizado para consequentes
            learning_rate_mf: taxa de aprendizado para MFs
        """
        self.learning_rate_consequent = learning_rate_consequent
        self.learning_rate_mf = learning_rate_mf
    
    def compute_consequent_gradients(
        self,
        X: np.ndarray,
        error: np.ndarray,
        rule_weights: np.ndarray,
        rule_outputs: np.ndarray
    ) -> np.ndarray:
        """
        Calcula gradientes para os parâmetros de consequente.
        
        ∂L/∂c_ij = -2 * error * w_i * x_j
        
        Args:
            X: entrada (n_samples, n_features)
            error: (n_samples,) - y_true - y_pred
            rule_weights: (n_samples, n_rules) - pesos normalizados
            rule_outputs: (n_samples, n_rules) - saída de cada regra
        
        Returns:
            consequent_gradients: (n_rules, n_features + 1)
        """
        n_samples, n_features = X.shape
        n_rules = rule_weights.shape[1]
        
        consequent_gradients = np.zeros((n_rules, n_features + 1))
        
        for rule_idx in range(n_rules):
            for i in range(n_samples):
                x_aug = np.concatenate([[1], X[i]])
                # Gradiente: -2 * erro * peso * entrada
                gradient = -2 * error[i] * rule_weights[i, rule_idx] * x_aug
                consequent_gradients[rule_idx] += gradient
        
        # Média dos gradientes
        consequent_gradients /= n_samples
        
        return consequent_gradients
    
    def compute_membership_gradients(
        self,
        X: np.ndarray,
        error: np.ndarray,
        rule_weights: np.ndarray,
        rule_outputs: np.ndarray,
        membership: np.ndarray,
        firing_strength: np.ndarray,
        firing_strength_sum: np.ndarray,
        mf_derivatives: np.ndarray,
        n_mfs_per_feature: int
    ) -> Dict[str, np.ndarray]:
        """
        Calcula gradientes para os parâmetros das MFs.
        
        Usa chain rule para propagação do erro através da rede.
        
        Args:
            X: entrada (n_samples, n_features)
            error: (n_samples,) - y_true - y_pred
            rule_weights: (n_samples, n_rules)
            rule_outputs: (n_samples, n_rules)
            membership: (n_samples, n_features, n_mfs)
            firing_strength: (n_samples, n_rules)
            firing_strength_sum: (n_samples,)
            mf_derivatives: derivadas das MFs
            n_mfs_per_feature: número de MFs por feature
        
        Returns:
            dict com gradientes para cada parâmetro de MF
        """
        n_samples, n_features = X.shape
        n_rules = rule_weights.shape[1]
        
        # Gradiente em relação ao firing strength
        # ∂L/∂f_i = ∂L/∂y * ∂y/∂w_i * ∂w_i/∂f_i
        dL_dfs = np.zeros((n_samples, n_rules))
        
        for i in range(n_samples):
            for rule_idx in range(n_rules):
                # ∂L/∂y = -2 * error
                dL_dy = -2 * error[i]
                
                # ∂y/∂w_i = y_i (saída da regra i)
                dy_dwi = rule_outputs[i, rule_idx]
                
                # ∂w_i/∂f_i (derivada da normalização)
                # w_i = f_i / Σf_j
                # ∂w_i/∂f_i = (Σf_j - f_i) / (Σf_j)²
                fs_sum = firing_strength_sum[i]
                dw_dfi = (fs_sum - firing_strength[i, rule_idx]) / (fs_sum ** 2 + 1e-10)
                
                dL_dfs[i, rule_idx] = dL_dy * dy_dwi * dw_dfi
        
        # Gradientes das MFs
        mf_gradients = {}
        
        for feat_idx in range(n_features):
            for mf_idx in range(n_mfs_per_feature):
                gradient_a = 0.0
                gradient_b = 0.0
                gradient_c = 0.0
                
                for rule_idx in range(n_rules):
                    # Encontra se essa MF está nessa regra
                    mf_indices = np.unravel_index(
                        rule_idx, (n_mfs_per_feature,) * n_features
                    )
                    
                    if mf_indices[feat_idx] == mf_idx:
                        # Essa MF contribui para essa regra
                        for i in range(n_samples):
                            # ∂L/∂μ = ∂L/∂f * ∂f/∂μ
                            dL_dmu = dL_dfs[i, rule_idx]
                            
                            # ∂f/∂μ = produto das outras MFs
                            dfi_dmu = 1.0
                            for other_feat_idx in range(n_features):
                                if other_feat_idx != feat_idx:
                                    other_mf_idx = mf_indices[other_feat_idx]
                                    dfi_dmu *= membership[i, other_feat_idx, other_mf_idx]
                            
                            # ∂μ/∂a, ∂μ/∂b, ∂μ/∂c (derivadas da triangular)
                            dm_da, dm_db, dm_dc = mf_derivatives[i, feat_idx, mf_idx]
                            
                            gradient_a += dL_dmu * dfi_dmu * dm_da
                            gradient_b += dL_dmu * dfi_dmu * dm_db
                            gradient_c += dL_dmu * dfi_dmu * dm_dc
                
                # Média
                gradient_a /= n_samples
                gradient_b /= n_samples
                gradient_c /= n_samples
                
                key = f"mf_{feat_idx}_{mf_idx}"
                mf_gradients[key] = {
                    "a": gradient_a,
                    "b": gradient_b,
                    "c": gradient_c,
                }
        
        return mf_gradients
    
    def update_consequent_params(
        self,
        params: np.ndarray,
        gradients: np.ndarray
    ) -> np.ndarray:
        """
        Atualiza parâmetros de consequente usando gradient descent.
        
        Args:
            params: (n_rules, n_features + 1)
            gradients: (n_rules, n_features + 1)
        
        Returns:
            params_updated: parâmetros atualizados
        """
        return params - self.learning_rate_consequent * gradients
    
    def update_mf_params(
        self,
        mf_centers: np.ndarray,
        mf_widths_left: np.ndarray,
        mf_widths_right: np.ndarray,
        mf_gradients: Dict
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Atualiza parâmetros das MFs usando gradient descent.
        
        Args:
            mf_centers: (n_features, n_mfs) - parâmetro b (pico)
            mf_widths_left: (n_features, n_mfs) - parâmetro a (esquerda)
            mf_widths_right: (n_features, n_mfs) - parâmetro c (direita)
            mf_gradients: dict com gradientes
        
        Returns:
            mf_centers_updated, mf_widths_left_updated, mf_widths_right_updated
        """
        mf_centers_updated = mf_centers.copy()
        mf_widths_left_updated = mf_widths_left.copy()
        mf_widths_right_updated = mf_widths_right.copy()
        
        for key, grads in mf_gradients.items():
            parts = key.split("_")
            feat_idx = int(parts[1])
            mf_idx = int(parts[2])
            
            # Atualiza parâmetros
            mf_widths_left_updated[feat_idx, mf_idx] -= self.learning_rate_mf * grads["a"]
            mf_centers_updated[feat_idx, mf_idx] -= self.learning_rate_mf * grads["b"]
            mf_widths_right_updated[feat_idx, mf_idx] -= self.learning_rate_mf * grads["c"]
        
        return mf_centers_updated, mf_widths_left_updated, mf_widths_right_updated
