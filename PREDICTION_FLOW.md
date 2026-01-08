"""
Documentação: Fluxo de Previsão do ANFIS
Explicação detalhada de como o modelo funciona end-to-end.
"""

# ============================================================================
# FLUXO COMPLETO DE PREVISÃO - ANFIS
# ============================================================================

# ENTRADA: Série temporal (Exemplo com 3 features)
# ├─ Temperatura (temp)
# ├─ Pressão (press)  
# └─ Umidade Relativa (ur)

# SAÍDA: Predição de Precipitação (precip)

# ============================================================================
# ETAPA 1: PREPARAÇÃO DE DADOS
# ============================================================================

# 1.1 Construção de Janelas Temporais (data_preparation.py)
#     WindowSpec(H=3, tau=1, P=1)
#
#     Entrada original (série temporal):
#     t=1:   temp[1], press[1], ur[1], precip[1]
#     t=2:   temp[2], press[2], ur[2], precip[2]
#     ...
#
#     Transformado em Janelas:
#     X[0] = [temp[1], temp[0], temp[-1], temp[-2],
#             press[1], press[0], press[-1], press[-2],
#             ur[1], ur[0], ur[-1], ur[-2]]     # 12 features
#     y[0] = precip[2]  # previsão 1 passo à frente
#
#     H=3: usa 3 lags (t, t-1, t-2, t-3)
#     P=1: prevê y em t+1

# 1.2 Normalização (normalization.py)
#     X_norm = (X - X_min) / (X_max - X_min)  # escala [0, 1]
#     y_norm = (y - y_min) / (y_max - y_min)

# 1.3 Split Temporal (data_preparation.py)
#     70% Treino, 15% Validação, 15% Teste
#     (sem shuffle - mantém ordem temporal)

# ============================================================================
# ETAPA 2: INICIALIZAÇÃO DE MFs
# ============================================================================

# Opção A: Grid Partition (uniforme)
#   3 MFs por feature × 12 features = 3^12 = 531.441 regras ❌ EXPLOSÃO!
#
# Opção B: Clustering (recomendado)
#   - Subtractive Clustering ou K-Means
#   - Posiciona MFs apenas onde há dados
#   - 3 MFs por feature × 12 features = 3^12 PORÉM com poda = ~50-100 regras ✅

# Exemplo com 2 features simplificado:
#
#   Feature 1 (temp):  [MF_LOW, MF_MED, MF_HIGH]
#   Feature 2 (press): [MF_LOW, MF_MED, MF_HIGH]
#   
#   Regras geradas:
#   R1: IF (temp = LOW AND press = LOW) THEN y_1
#   R2: IF (temp = LOW AND press = MED) THEN y_2
#   ...
#   R9: IF (temp = HIGH AND press = HIGH) THEN y_9

# ============================================================================
# ETAPA 3: FORWARD PASS (Inferência / Predição)
# ============================================================================

# Entrada: X_norm (amostra normalizada)
# Exemplo: X = [0.3, 0.2, 0.1, 0.4, 0.5, 0.6, 0.7, 0.1, 0.2, 0.3, 0.4, 0.5]

# --- CAMADA 1: FUZZIFICAÇÃO ---
# Converte valores crisp em graus de pertinência fuzzy
#
# Cada entrada é mapeada em múltiplas MFs:
#
#   X[0]=0.3 (temp) → μ_LOW=0.2, μ_MED=0.8, μ_HIGH=0.0
#   X[4]=0.5 (press)→ μ_LOW=0.0, μ_MED=1.0, μ_HIGH=0.0
#   ...
#   X[11]=0.5(ur) → μ_LOW=0.0, μ_MED=0.8, μ_HIGH=0.2
#
# Saída: membership[0] = matriz (12 features × 3 MFs) com graus

# --- CAMADA 2: FIRE-STRENGTH (Força de Ativação) ---
# Calcula o grau de ativação de cada regra
# Fórmula: f_i = μ₁ᵃ × μ₂ᵇ × ... × μₙᶜ  (produto das pertinências)
#
# Exemplo para R2 (temp=LOW, press=MED):
#   f_R2 = μ_temp_LOW × μ_press_MED × (outras features)
#   f_R2 = 0.2 × 1.0 × ... = valor entre 0 e 1
#
# Saída: firing_strength[0] = vetor (N_rules,) com força de cada regra

# --- CAMADA 3: NORMALIZAÇÃO DE PESOS ---
# Normaliza as forças para somar 1 (como probabilidades)
# Fórmula: w_i = f_i / Σf_j
#
# Exemplo:
#   f = [0.05, 0.12, 0.03, ..., 0.02]  (soma = 1.0)
#   w = [0.05, 0.12, 0.03, ..., 0.02]  (já normalizado)
#
# Saída: rule_weights[0] = vetor (N_rules,) normalizado

# --- CAMADA 4: SAÍDA LINEAR (Takagi-Sugeno) ---
# Cada regra tem um modelo linear local
# Fórmula para regra i: y_i = c_i0 + c_i1×x₁ + c_i2×x₂ + ... + c_in×xₙ
#
# Exemplo:
#   R1: y_1 = 0.1 + 0.5×X[0] + 0.3×X[1] - 0.2×X[2] + ...
#   R2: y_2 = -0.2 + 0.4×X[0] + 0.6×X[1] + 0.1×X[2] + ...
#   ...
#
# Os parâmetros c_ij são aprendidos durante o treinamento
#
# Saída: rule_outputs[0] = vetor (N_rules,) com saída de cada regra

# --- CAMADA 5: AGREGAÇÃO (Média Ponderada) ---
# Combina saídas de todas as regras usando os pesos
# Fórmula: y_final = Σ(w_i × y_i) / Σ(w_i)  [pesos já normalizados]
#
# Exemplo:
#   y_final = 0.05×y_1 + 0.12×y_2 + 0.03×y_3 + ... + 0.02×y_9
#   y_final = 0.35 (valor normalizado [0,1])
#
# Saída: output[0] = 0.35 (uma predição por amostra)

# ============================================================================
# ETAPA 4: DESNORMALIZAÇÃO
# ============================================================================

# Converte predição normalizada de volta para escala original:
#
#   y_pred_original = y_pred_norm × (y_max - y_min) + y_min
#   y_pred_original = 0.35 × (100 - 0) + 0 = 35 mm (chuva em mm)

# ============================================================================
# ETAPA 5: TREINAMENTO (Hybrid Learning)
# ============================================================================

# Algoritmo:
# Para cada epoch:
#   1. Forward pass (etapas 1-5 acima)
#   2. Calcula erro: e = y_true - y_pred
#   3. Backward pass:
#      a) Gradientes dos consequentes (∂L/∂c_ij)
#         Atualiza parâmetros lineares: c_ij ← c_ij - α × ∂L/∂c_ij
#      
#      b) Gradientes das MFs (∂L/∂a, ∂L/∂b, ∂L/∂c)
#         Atualiza parâmetros triangulares: a ← a - β × ∂L/∂a
#                                           b ← b - β × ∂L/∂b
#                                           c ← c - β × ∂L/∂c
#   
#   4. Repete até convergência (MSE mínimo)

# ============================================================================
# EXEMPLO COMPLETO DE UM PASSO
# ============================================================================

"""
Entrada: [temp=25°C, press=1013hPa, ur=70%, histórico de 3 dias]

PASSO 1: Normalização
X_norm = [0.3, 0.2, 0.1, 0.4, 0.5, 0.6, 0.7, 0.1, 0.2, 0.3, 0.4, 0.5]

PASSO 2: Camada 1 - Fuzzificação
X[0]=0.3 → MFs: [LOW=0.2, MED=0.8, HIGH=0.0]
X[1]=0.2 → MFs: [LOW=0.4, MED=0.6, HIGH=0.0]
... (12 features)

PASSO 3: Camada 2 - Fire-Strength
R1 (LOW, LOW, ...): 0.2 × 0.4 × ... = 0.05
R2 (LOW, MED, ...): 0.2 × 0.6 × ... = 0.12
R3 (LOW, HIGH, ...): 0.2 × 0.0 × ... = 0.00
... (27+ regras)

PASSO 4: Camada 3 - Normalização
w1 = 0.05/1.0 = 0.05
w2 = 0.12/1.0 = 0.12
...

PASSO 5: Camada 4 - Saída Linear
R1: y_1 = 0.1 + 0.5×0.3 + ... = 0.25
R2: y_2 = -0.2 + 0.4×0.3 + ... = 0.35
...

PASSO 6: Camada 5 - Agregação
y_final = 0.05×0.25 + 0.12×0.35 + ... = 0.35 (normalizado)

PASSO 7: Desnormalização
y_original = 0.35 × (100 - 0) + 0 = 35 mm

PREDIÇÃO: "Precipitação de 35mm amanhã"
"""

# ============================================================================
# DIAGRAMA DE FLUXO
# ============================================================================

"""
ENTRADA (Série Temporal)
    ↓
[Data Preparation] → Janelas + Lags (H=3)
    ↓
[Normalização] → [0, 1]
    ↓
[Inicialização] → MFs (Clustering ou Grid)
    ↓
[FORWARD PASS] ← Treinamento
    ├─ Camada 1: Fuzzificação
    ├─ Camada 2: Fire-Strength
    ├─ Camada 3: Normalização
    ├─ Camada 4: Consequentes (TS)
    └─ Camada 5: Agregação
    ↓
[Predição Normalizada] 
    ↓
[Desnormalização] → Escala Original
    ↓
[Erro = y_true - y_pred]
    ↓
[BACKWARD PASS] ← Durante Treinamento
    ├─ Gradientes Consequentes
    └─ Gradientes MFs
    ↓
[Update Parâmetros]
    ↓
SAÍDA (Predição)
"""

# ============================================================================
# COMPARAÇÃO: Com vs Sem Treinamento
# ============================================================================

"""
SEM TREINAMENTO (apenas forward):
- MFs fixas no início
- Consequentes aleatórios
- Predições ruins

COM TREINAMENTO (hybrid learning):
- MFs adaptam-se aos dados (premissas)
- Consequentes aprendem padrões (conclusões)
- Predições melhoram com epochs

Análogo a:
- Treinamento neural: rede aprende pesos
- ANFIS: rede fuzzy aprende MFs + consequentes
"""

# ============================================================================
# PARÂMETROS-CHAVE
# ============================================================================

"""
1. H (número de lags): Quanto do passado usar
   H=3 → usa 4 valores (t, t-1, t-2, t-3)
   
2. P (horizonte): Quanto para frente prever
   P=1 → prevê próximo dia
   P=7 → prevê 7 dias à frente
   
3. n_mfs_per_feature: Número de MFs por entrada
   3 → 27 regras (3³)
   4 → 64 regras (4³)
   
4. learning_rate: Velocidade de aprendizado
   0.01 (MFs mais lento)
   0.1 (consequentes mais rápido)
   
5. epochs: Iterações de treinamento
   100 → convergência rápida
   1000 → ajuste fino
"""

# ============================================================================
# PERFORMANCE ESPERADA
# ============================================================================

"""
MSE em cada etapa:
Epoch 1:   MSE = 0.250 (aleatório)
Epoch 10:  MSE = 0.080
Epoch 50:  MSE = 0.035
Epoch 100: MSE = 0.020 (convergido)

RMSE = √0.020 = 0.141 (escala normalizada)

Convertido para escala original (precip 0-100mm):
RMSE = 0.141 × 100 = 14.1 mm de erro médio
"""
