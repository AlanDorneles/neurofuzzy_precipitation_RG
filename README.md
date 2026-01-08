"""
Arquivo: README.md
Documentação do projeto ANFIS para Neurofuzzy
"""

# ANFIS - Adaptive Neuro-Fuzzy Inference System

Sistema implementado em Python para previsão de séries temporais usando o modelo ANFIS (Adaptive Neuro-Fuzzy Inference System).

## Estrutura do Projeto

```
Neurofuzzy/
├── membership_functions.py    # Funções de pertinência (Triangular, Gaussiana, etc)
├── fuzzification.py            # Camada 1: Fuzzificação das entradas
├── data_preparation.py         # Preparação e janelamento de dados temporais
├── normalization.py            # Normalização de dados (escala 0-1)
├── anfis.py                    # Modelo ANFIS (5 camadas)
├── utils.py                    # Funções utilitárias
├── main.py                     # Exemplo de uso completo
└── README.md                   # Este arquivo
```

## Componentes

### 1. **membership_functions.py**
Define as funções de pertinência (Membership Functions - MFs):
- `TriangularMF`: Função triangular
- `GaussianMF`: Função gaussiana
- `TrapezoidalMF`: Função trapezoidal

### 2. **fuzzification.py**
Implementa a Camada 1 do ANFIS:
- `FuzzificationLayer`: Converte entradas crisp em fuzzy
- Inicializa automaticamente MFs baseado nos dados

### 3. **data_preparation.py**
Preparação de dados para séries temporais:
- `WindowSpec`: Especifica a janela temporal
- `build_supervised_windows()`: Cria X, y com lags
- `temporal_split()`: Divide dados mantendo ordem temporal

### 4. **normalization.py**
Normaliza dados para [0,1]:
- `DataNormalizer`: Mantém scalers para transformação inversa
- Essencial para ANFIS funcionar corretamente

### 5. **anfis.py**
Modelo ANFIS completo com 5 camadas:
- Camada 1: Fuzzificação
- Camada 2: Regras fuzzy (AND)
- Camada 3: Normalização
- Camada 4: Saída linear (Takagi-Sugeno)
- Camada 5: Aggregação ponderada

### 6. **utils.py**
Funções utilitárias:
- `calculate_metrics()`: MSE, RMSE, MAE, MAPE
- `train_test_split()`: Split aleatório
- Funções de normalização manual

### 7. **main.py**
Exemplo prático com todas as etapas:
1. Geração de dados de exemplo
2. Construção de janelas temporais
3. Normalização
4. Split temporal
5. Treinamento do ANFIS
6. Avaliação e métricas

## Como Usar

### Instalação de Dependências

```bash
pip install numpy pandas scikit-learn
```

### Exemplo Básico

```python
from data_preparation import WindowSpec, build_supervised_windows, temporal_split
from normalization import DataNormalizer
from anfis import ANFIS
import pandas as pd
import numpy as np

# 1. Preparar DataFrame com série temporal
df = pd.DataFrame({...}, index=pd.date_range(...))

# 2. Construir janelas
spec = WindowSpec(target_col="target", feature_cols=["feat1", "feat2"], H=3)
X, y, t_index = build_supervised_windows(df, spec)

# 3. Normalizar
normalizer = DataNormalizer()
X_norm, y_norm = normalizer.fit_transform(X, y)

# 4. Split temporal
splits = temporal_split(X_norm, y_norm, t_index)
X_train, y_train, _ = splits["train"]

# 5. Treinar ANFIS
anfis = ANFIS(n_features=X_train.shape[1], n_mfs_per_feature=3)
anfis.train(X_train, y_train, epochs=100)

# 6. Prever
predictions = anfis.predict(X_norm)
```

### Executar Exemplo

```bash
python main.py
```

## Parâmetros Importantes

### WindowSpec
- `H`: número de lags (quantos passos anteriores usar)
- `tau`: intervalo dos lags
- `P`: horizonte de previsão (quantos passos à frente prever)

Exemplo: `H=3, tau=1, P=1` 
- Usa valores em t, t-1, t-2, t-3
- Prevê o valor em t+1

### ANFIS
- `n_mfs_per_feature`: número de funções de pertinência por feature
  - Valor maior = modelo mais complexo, mais regras
  - Total de regras = n_mfs^n_features
- `learning_rate`: taxa de aprendizado (default 0.01)
  - Maior = aprendizado rápido mas pode não convergir
  - Menor = aprendizado lento mas mais estável

## Fórmulas Matemáticas

### Fuzzificação (Triangular)
$$\mu(x) = \begin{cases}
0 & \text{se } x \leq a \text{ ou } x \geq c \\
\frac{x-a}{b-a} & \text{se } a < x \leq b \\
\frac{c-x}{c-b} & \text{se } b < x < c
\end{cases}$$

### Força de Ativação (AND Fuzzy)
$$w_i = \mu_{A_1}(x_1) \times \mu_{A_2}(x_2) \times ... \times \mu_{A_n}(x_n)$$

### Saída Takagi-Sugeno
$$y = \frac{\sum_{i=1}^{R} w_i y_i}{\sum_{i=1}^{R} w_i}$$

onde $y_i = c_{i0} + c_{i1}x_1 + ... + c_{in}x_n$

## Métricas de Avaliação

- **MSE** (Mean Squared Error): $\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$
- **RMSE** (Root MSE): $\sqrt{MSE}$
- **MAE** (Mean Absolute Error): $\frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$
- **MAPE** (Mean Absolute Percentage Error): $100\% \times \frac{1}{n}\sum_{i=1}^{n}\frac{|y_i - \hat{y}_i|}{y_i}$

## Limitações e Melhorias Futuras

### Limitações Atuais
- Backward pass simplificado (apenas parâmetros de consequente)
- Sem otimização de parâmetros de MFs durante treinamento
- Sem validação cruzada

### Melhorias Possíveis
- Implementar backward pass completo (hybrid learning)
- Otimização de MFs (premissas) durante treinamento
- Validação cruzada temporal
- Diferentes tipos de MFs (gaussiana, trapezoidal, etc)
- Regularização L1/L2
- Early stopping

## Referências

1. Jang, J. R. (1993). "ANFIS: adaptive-network-based fuzzy inference system"
2. Neurofuzzy and Soft Computing - Jang, Sun, Mizutani
3. Fuzzy Logic Toolbox - MATLAB Documentation

## Autor

Implementado em Python com fins educacionais para o modelo ANFIS.

## Licença

Aberto para uso acadêmico e pessoal.
