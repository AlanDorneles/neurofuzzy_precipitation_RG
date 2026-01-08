"""
Arquivo de Configuração Centralizado para o Sistema ANFIS
Ajuste aqui sem tocar no código!
"""

import os
from pathlib import Path


# ============================================================================
# ESTRUTURA DE DIRETÓRIOS
# ============================================================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"

# Criar diretórios se não existirem
for directory in [DATA_DIR, MODELS_DIR, RESULTS_DIR, LOGS_DIR]:
    directory.mkdir(exist_ok=True)


# ============================================================================
# CONFIGURAÇÃO DE DADOS (Data Preparation)
# ============================================================================

class DataConfig:
    """Configurações de preparação e normalização de dados."""
    
    # Colunas esperadas no DataFrame
    FEATURE_COLUMNS = ["temp", "press", "ur"]  # Temperatura, Pressão, Umidade
    TARGET_COLUMN = "precip"  # Precipitação (alvo)
    
    # Janela temporal (Time Series)
    HISTORY_LENGTH = 3           # H = quantos dias passados usar
    TIME_INTERVAL = 1            # tau = intervalo entre amostras (dias)
    PREDICTION_HORIZON = 1       # P = quantos dias à frente prever
    
    # Normalização
    NORMALIZATION_RANGE = (0, 1)  # Range para MinMaxScaler
    
    # Split de dados
    TRAIN_RATIO = 0.6           # 60% treino
    VAL_RATIO = 0.2             # 20% validação
    TEST_RATIO = 0.2            # 20% teste
    RANDOM_SEED = 42
    
    # Para dados desbalanceados (precipitação)
    ZERO_THRESHOLD = 0.1        # Valores <= 0.1 mm considerados como "sem chuva"


# ============================================================================
# CONFIGURAÇÃO DO MODELO ANFIS
# ============================================================================

class ANFISConfig:
    """Configurações do modelo ANFIS base."""
    
    # Arquitetura fuzzy
    N_MFS_PER_FEATURE = 3        # Número de funções de pertencimento por feature
    MF_TYPE = "triangular"       # triangular, gaussian, trapezoidal
    
    # Aprendizado (Hybrid Learning)
    LEARNING_RATE = 0.01         # Taxa de aprendizado para gradientes
    EPOCHS = 150                 # Épocas de treinamento
    BATCH_SIZE = 32              # Tamanho do lote (opcional)
    MOMENTUM = 0.9               # Momentum para otimização
    
    # Early stopping (opcional)
    EARLY_STOPPING_PATIENCE = 20 # Parar se val_loss não melhora em N épocas
    EARLY_STOPPING_THRESHOLD = 1e-5
    
    # Regularização
    WEIGHT_DECAY = 0.0           # L2 regularization
    MF_REGULARIZATION = 0.001    # Regularização para parâmetros das funções
    
    # Inicialização
    INITIALIZE_WITH_CLUSTERING = True  # Usar clustering em vez de grid
    CLUSTERING_METHOD = "subtractive"  # subtractive, kmeans
    MAX_RULES = 50               # Número máximo de regras
    
    # Validação
    COMPUTE_VALIDATION_LOSS = True
    VERBOSE = True               # Imprimir progresso durante treino


# ============================================================================
# CONFIGURAÇÃO DO DUAL MODEL (Imbalanced Data)
# ============================================================================

class DualModelConfig:
    """Configurações para o Dual Model de precipitação."""
    
    # Classificação (detecção de chuva)
    CLASSIFIER_EPOCHS = 100
    CLASSIFIER_LEARNING_RATE = 0.01
    CLASSIFIER_THRESHOLD = 0.5   # Threshold para classificar como "chuva"
    
    # Regressão (estimativa de quantidade)
    REGRESSOR_EPOCHS = 100
    REGRESSOR_LEARNING_RATE = 0.01
    
    # Pesos de classe (para desbalanceamento)
    CLASS_WEIGHT_NO_RAIN = 1.0   # Peso para a classe "sem chuva"
    CLASS_WEIGHT_RAIN = 3.0      # Peso maior para "com chuva"
    
    # Categorização da previsão
    LIGHT_RAIN_THRESHOLD = 5.0   # mm (abaixo disso = chuva leve)
    INTENSE_RAIN_THRESHOLD = 25.0  # mm (acima disso = chuva intensa)


# ============================================================================
# CONFIGURAÇÃO DE CLUSTERING
# ============================================================================

class ClusteringConfig:
    """Configurações para inicialização com clustering."""
    
    # Subtractive Clustering
    RADIUS = 0.5                 # Raio do cluster
    SQUASH_FACTOR = 1.25         # Fator de compressão
    THRESHOLD = 0.5              # Threshold para considerar novo cluster
    
    # K-Means
    KMEANS_INIT = "k-means++"    # Inicialização
    KMEANS_N_INIT = 10           # Número de tentativas
    KMEANS_RANDOM_STATE = 42
    
    # Seleção adaptativa de regras
    MIN_FIRING_STRENGTH = 0.01   # Mínima ativação de regra
    RULE_PRUNING_ENABLED = True  # Remover regras inativas


# ============================================================================
# CONFIGURAÇÃO DE PREVISÃO EM PRODUÇÃO
# ============================================================================

class ProductionConfig:
    """Configurações para produção."""
    
    # Modelo salvo
    MODEL_NAME = "model_precipitacao.pkl"
    MODEL_PATH = MODELS_DIR / MODEL_NAME
    
    # Previsão
    FORECAST_DAYS = 7            # Prever N dias à frente
    USE_CLIMATOLOGY_FOR_FEATURES = True  # Usar climatologia para variáveis climáticas
    
    # Logging e salvar resultados
    SAVE_PREDICTIONS = True
    SAVE_INTERVALS = 24           # Salvar a cada N horas
    
    # Monitoramento
    MONITOR_MODEL_PERFORMANCE = True
    PERFORMANCE_THRESHOLD = 0.8   # RMSE threshold (ajustar conforme necessário)


# ============================================================================
# CONFIGURAÇÃO DE AVALIAÇÃO
# ============================================================================

class EvaluationConfig:
    """Configurações para métricas e avaliação."""
    
    # Métricas
    METRICS = ["rmse", "mae", "mape"]  # Métricas a calcular
    
    # Para classificação
    CLASSIFICATION_METRICS = ["precision", "recall", "f1", "confusion_matrix"]
    
    # Visualização (opcional)
    PLOT_RESULTS = True
    PLOT_FORMAT = "png"
    SAVE_PLOTS = True


# ============================================================================
# CONFIGURAÇÃO DE LOGGING
# ============================================================================

class LoggingConfig:
    """Configurações de logging."""
    
    LOG_LEVEL = "INFO"            # DEBUG, INFO, WARNING, ERROR
    LOG_FILE = LOGS_DIR / "anfis.log"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    SAVE_LOG_TO_FILE = True


# ============================================================================
# DICIONÁRIO DE TODAS AS CONFIGS
# ============================================================================

CONFIG = {
    "data": DataConfig,
    "anfis": ANFISConfig,
    "dual_model": DualModelConfig,
    "clustering": ClusteringConfig,
    "production": ProductionConfig,
    "evaluation": EvaluationConfig,
    "logging": LoggingConfig,
}


# ============================================================================
# FUNÇÕES AUXILIARES
# ============================================================================

def get_config(section: str = None):
    """
    Retorna configuração de uma seção.
    
    Args:
        section: Nome da seção (None = todas)
    
    Returns:
        Config dict ou classe específica
    """
    if section is None:
        return CONFIG
    return CONFIG.get(section, {})


def print_config(section: str = None):
    """
    Imprime configuração de forma legível.
    
    Args:
        section: Nome da seção (None = todas)
    """
    if section is None:
        sections_to_print = CONFIG.keys()
    else:
        sections_to_print = [section]
    
    for sec in sections_to_print:
        print(f"\n{'='*70}")
        print(f"CONFIGURAÇÃO: {sec.upper()}")
        print('='*70)
        
        config_class = CONFIG[sec]
        for attr in dir(config_class):
            if not attr.startswith('_'):
                value = getattr(config_class, attr)
                if not callable(value):
                    print(f"  {attr:<40} = {value}")


def validate_config():
    """Valida se as configurações estão corretas."""
    errors = []
    
    # Verificar ranges
    if not (0 < DataConfig.TRAIN_RATIO < 1):
        errors.append("TRAIN_RATIO deve estar entre 0 e 1")
    
    if DataConfig.TRAIN_RATIO + DataConfig.VAL_RATIO + DataConfig.TEST_RATIO != 1.0:
        errors.append("TRAIN_RATIO + VAL_RATIO + TEST_RATIO deve ser 1.0")
    
    if ANFISConfig.LEARNING_RATE <= 0:
        errors.append("LEARNING_RATE deve ser positivo")
    
    if ANFISConfig.EPOCHS <= 0:
        errors.append("EPOCHS deve ser positivo")
    
    if DualModelConfig.CLASSIFIER_THRESHOLD < 0 or DualModelConfig.CLASSIFIER_THRESHOLD > 1:
        errors.append("CLASSIFIER_THRESHOLD deve estar entre 0 e 1")
    
    if DualModelConfig.LIGHT_RAIN_THRESHOLD >= DualModelConfig.INTENSE_RAIN_THRESHOLD:
        errors.append("LIGHT_RAIN_THRESHOLD deve ser < INTENSE_RAIN_THRESHOLD")
    
    return errors


# ============================================================================
# EXEMPLO DE USO
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("VISUALIZANDO CONFIGURAÇÕES DO SISTEMA")
    print("="*70)
    
    # Imprimir todas as configurações
    print_config()
    
    # Validar
    print("\n" + "="*70)
    print("VALIDAÇÃO DE CONFIGURAÇÕES")
    print("="*70)
    
    errors = validate_config()
    if errors:
        print("\n❌ ERROS ENCONTRADOS:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("\n✅ Todas as configurações estão válidas!")
    
    # Mostrar estrutura de diretórios
    print("\n" + "="*70)
    print("ESTRUTURA DE DIRETÓRIOS")
    print("="*70)
    print(f"  BASE_DIR:    {BASE_DIR}")
    print(f"  DATA_DIR:    {DATA_DIR}")
    print(f"  MODELS_DIR:  {MODELS_DIR}")
    print(f"  RESULTS_DIR: {RESULTS_DIR}")
    print(f"  LOGS_DIR:    {LOGS_DIR}")
