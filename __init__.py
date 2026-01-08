"""
ANFIS - Adaptive Neuro-Fuzzy Inference System
Módulo principal para previsão de séries temporais
"""

from .membership_functions import MembershipFunction, TriangularMF, GaussianMF, TrapezoidalMF
from .fuzzification import FuzzificationLayer
from .fire_strength import FireStrengthLayer
from .rule_normalization import RuleNormalizationLayer
from .consequent import ConsequentLayer
from .backward_pass import BackwardPass
from .clustering_init import ClusteringInitializer, AdaptiveRuleSelection
from .imbalanced_data import WeightedLossANFIS, DualModelPrecipitation, TemporalStratification
from .data_preparation import WindowSpec, build_supervised_windows, temporal_split
from .normalization import DataNormalizer
from .anfis import ANFIS
from .utils import calculate_metrics, print_metrics, train_test_split

__version__ = "1.0.0"
__author__ = "ANFIS Implementation"

__all__ = [
    # Membership Functions
    "MembershipFunction",
    "TriangularMF",
    "GaussianMF",
    "TrapezoidalMF",
    # Fuzzification
    "FuzzificationLayer",
    # Fire-Strength
    "FireStrengthLayer",
    # Rule Normalization
    "RuleNormalizationLayer",
    # Consequent
    "ConsequentLayer",
    # Backward Pass
    "BackwardPass",
    # Clustering & Rule Selection
    "ClusteringInitializer",
    "AdaptiveRuleSelection",
    # Imbalanced Data
    "WeightedLossANFIS",
    "DualModelPrecipitation",
    "TemporalStratification",
    # Data Preparation
    "WindowSpec",
    "build_supervised_windows",
    "temporal_split",
    # Data Normalization
    "DataNormalizer",
    # ANFIS Model
    "ANFIS",
    # Utils
    "calculate_metrics",
    "print_metrics",
    "train_test_split",
]
