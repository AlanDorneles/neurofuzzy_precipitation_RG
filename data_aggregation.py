"""
Agregação de Dados: Converter dados horários em diários (ou qualquer granularidade)
Essencial para alinhamento de frequência temporal
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Literal
from pathlib import Path


class DataAggregator:
    """
    Converte dados de uma frequência temporal para outra.
    Ex: horários → diários, minutos → horas, etc.
    """
    
    def __init__(self, agg_rules: Dict[str, str] = None):
        """
        Args:
            agg_rules: Dict com {coluna: métrica}
                      Ex: {"temp": "mean", "precip": "sum", "ur": "mean"}
                      
                      Métricas comuns:
                      - sum: soma
                      - mean: média
                      - median: mediana
                      - max: máximo
                      - min: mínimo
                      - std: desvio padrão
        """
        self.agg_rules = agg_rules or {}
    
    def aggregate(self, df: pd.DataFrame, freq: str) -> pd.DataFrame:
        """
        Agrega DataFrame para nova frequência.
        
        Args:
            df: DataFrame com DatetimeIndex
            freq: Frequência alvo. Exemplos:
                  - 'D': diária
                  - 'W': semanal
                  - 'H': horária
                  - '6H': a cada 6 horas
                  - 'MS': início do mês
        
        Returns:
            DataFrame agregado
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame deve ter DatetimeIndex")
        
        if not self.agg_rules:
            raise ValueError("Defina agg_rules antes de agregar!")
        
        # Resample e aplicar regras de agregação
        resampled = df.resample(freq).agg(self.agg_rules)
        
        # Remover NaNs (podem aparecer em períodos sem dados)
        resampled = resampled.dropna(how='all')
        
        return resampled
    
    @staticmethod
    def set_default_rules(feature_cols: List[str], target_col: str = "precip") -> Dict[str, str]:
        """
        Define regras de agregação padrão baseadas em tipo de variável.
        
        Args:
            feature_cols: Lista de colunas de features
            target_col: Coluna alvo
        
        Returns:
            Dict com regras prontas
        """
        rules = {}
        
        # Variáveis climáticas (média)
        climate_vars = ["temp", "temperatura", "temperature", "tmax", "tmin",
                       "press", "pressure", "ur", "umidade", "humidity",
                       "ws", "wind_speed", "vento"]
        
        for col in feature_cols:
            col_lower = col.lower()
            if any(var in col_lower for var in climate_vars):
                rules[col] = "mean"
            elif "wind" in col_lower or "direction" in col_lower:
                rules[col] = "mean"
            else:
                rules[col] = "mean"  # Default para features
        
        # Alvo (precipitação = soma!)
        if target_col.lower() in ["precip", "precipitation", "chuva", "rainfall"]:
            rules[target_col] = "sum"
        else:
            rules[target_col] = "mean"
        
        return rules


# ============================================================================
# EXEMPLO: CONVERTER DADOS HORÁRIOS PARA DIÁRIOS
# ============================================================================

def exemplo_agregacao_horaria_para_diaria():
    """Exemplo prático com dados horários."""
    
    print("="*70)
    print("EXEMPLO: AGREGAR DADOS HORÁRIOS EM DIÁRIOS")
    print("="*70)
    
    # 1. GERAR DADOS HORÁRIOS SINTÉTICOS (365 dias × 24 horas)
    print("\n[1] Gerando dados horários sintéticos...")
    
    n_hours = 365 * 24
    dates = pd.date_range("2023-01-01", periods=n_hours, freq="H")
    
    # Criar padrão diário (mais quente à tarde, mais frio à noite)
    hora_do_dia = dates.hour
    
    df_hourly = pd.DataFrame({
        "temp": 15 + 8*np.sin(2*np.pi*(np.arange(n_hours)/365/24)) + 
                3*np.sin(2*np.pi*(hora_do_dia/24)) + np.random.randn(n_hours)*0.5,
        "press": 1013 + 2*np.sin(2*np.pi*(np.arange(n_hours)/365/24)) + np.random.randn(n_hours)*0.3,
        "ur": 70 + 15*np.sin(2*np.pi*(np.arange(n_hours)/365/24)) + 
              10*np.sin(2*np.pi*(hora_do_dia/24)) + np.random.randn(n_hours)*1,
    }, index=dates)
    
    # Precipitação horária (mais comum em certos dias)
    precip = np.zeros(n_hours)
    rain_days = np.random.choice(365, size=110, replace=False)
    for rain_day in rain_days:
        # Gera chuva espalhada ao longo do dia
        rain_hours = np.random.choice(24, size=np.random.randint(1, 12), replace=False)
        for hour in rain_hours:
            idx = rain_day * 24 + hour
            precip[idx] = np.random.exponential(scale=2)  # Chuva horária em mm
    
    df_hourly["precip"] = np.clip(precip, 0, 20)
    
    print(f"Dados horários criados: {len(df_hourly)} registros")
    print(f"Período: {df_hourly.index[0]} a {df_hourly.index[-1]}")
    print(f"\nPrimeiras 48 horas (2 dias):")
    print(df_hourly.head(48))
    
    # 2. CONFIGURAR REGRAS DE AGREGAÇÃO
    print("\n" + "-"*70)
    print("[2] Configurando regras de agregação...")
    print("-"*70)
    
    rules = {
        "temp": "mean",      # Temperatura média diária
        "press": "mean",     # Pressão média diária
        "ur": "mean",        # Umidade média diária
        "precip": "sum"      # IMPORTANTE: Precipitação é SOMA (total diário)
    }
    
    print("Regras de agregação:")
    for col, rule in rules.items():
        print(f"  {col:15} → {rule}")
    
    # 3. APLICAR AGREGAÇÃO
    print("\n" + "-"*70)
    print("[3] Agregando para dados diários...")
    print("-"*70)
    
    aggregator = DataAggregator(agg_rules=rules)
    df_daily = aggregator.aggregate(df_hourly, freq="D")
    
    print(f"Dados diários resultantes: {len(df_daily)} registros")
    print(f"\nPrimeiros 10 dias:")
    print(df_daily.head(10))
    
    # 4. COMPARAÇÃO
    print("\n" + "-"*70)
    print("[4] Comparação horário vs diário")
    print("-"*70)
    
    # Pega primeiro dia
    first_day = df_hourly.loc["2023-01-01":"2023-01-01 23:59"]
    first_day_agg = df_daily.loc["2023-01-01"]
    
    print("\nPRIMEIRO DIA (2023-01-01):")
    print(f"\nDados horários (24 registros):")
    print(f"  Temp: min={first_day['temp'].min():.2f}°C, "
          f"max={first_day['temp'].max():.2f}°C, "
          f"média={first_day['temp'].mean():.2f}°C")
    print(f"  Precip: total={first_day['precip'].sum():.2f}mm")
    
    print(f"\nDado agregado (1 registro):")
    print(f"  Temp: {first_day_agg['temp']:.2f}°C")
    print(f"  Precip: {first_day_agg['precip']:.2f}mm")
    
    # 5. MÉTRICAS DE VALIDAÇÃO
    print("\n" + "-"*70)
    print("[5] Verificação de integridade dos dados")
    print("-"*70)
    
    print(f"\nDados originais (horários):")
    print(f"  Shape: {df_hourly.shape}")
    print(f"  Precip total: {df_hourly['precip'].sum():.2f}mm")
    print(f"  Data range: {df_hourly.index[0]} a {df_hourly.index[-1]}")
    
    print(f"\nDados agregados (diários):")
    print(f"  Shape: {df_daily.shape}")
    print(f"  Precip total: {df_daily['precip'].sum():.2f}mm ✓ (deve ser igual)")
    print(f"  Data range: {df_daily.index[0]} a {df_daily.index[-1]}")
    
    # Salvar exemplo
    output_path = Path("data/exemplo_agregacao.csv")
    output_path.parent.mkdir(exist_ok=True)
    df_daily.to_csv(output_path)
    print(f"\nArquivo salvo em: {output_path}")
    
    return df_hourly, df_daily


# ============================================================================
# BOAS PRÁTICAS E ALERTAS
# ============================================================================

def check_aggregation_quality(df_hourly: pd.DataFrame, 
                              df_daily: pd.DataFrame,
                              precip_col: str = "precip") -> Dict[str, any]:
    """
    Valida qualidade da agregação.
    
    Args:
        df_hourly: Dados originais (horários)
        df_daily: Dados agregados (diários)
        precip_col: Nome da coluna de precipitação
    
    Returns:
        Dict com alertas
    """
    alerts = {}
    
    # 1. Verificar se total de precipitação é preservado
    total_hourly = df_hourly[precip_col].sum()
    total_daily = df_daily[precip_col].sum()
    
    if not np.isclose(total_hourly, total_daily):
        alerts["precip_mismatch"] = (
            f"⚠️ Total de precipitação não conferiu! "
            f"Horários: {total_hourly:.2f}mm, Diários: {total_daily:.2f}mm"
        )
    else:
        alerts["precip_mismatch"] = "✓ Precipitação preservada corretamente"
    
    # 2. Verificar NaNs
    nan_count_daily = df_daily.isna().sum().sum()
    if nan_count_daily > 0:
        alerts["nans"] = f"⚠️ Encontrados {nan_count_daily} NaNs nos dados diários"
    else:
        alerts["nans"] = "✓ Sem valores faltantes"
    
    # 3. Verificar cobertura temporal
    expected_days = (df_hourly.index[-1] - df_hourly.index[0]).days + 1
    actual_days = len(df_daily)
    
    if expected_days != actual_days:
        alerts["coverage"] = (
            f"⚠️ Cobertura incompleta: esperado {expected_days} dias, "
            f"obtido {actual_days} dias"
        )
    else:
        alerts["coverage"] = f"✓ Cobertura temporal completa ({actual_days} dias)"
    
    # 4. Verificar distribuição
    if (df_daily[precip_col] == 0).sum() / len(df_daily) > 0.8:
        alerts["sparsity"] = "⚠️ Dados muito esparsos (>80% zeros)"
    else:
        alerts["sparsity"] = f"✓ Distribuição razoável ({(df_daily[precip_col] == 0).sum()/len(df_daily)*100:.1f}% zeros)"
    
    return alerts


# ============================================================================
# GUIA DE MÉTRICAS POR TIPO DE VARIÁVEL
# ============================================================================

AGGREGATION_GUIDE = """
╔════════════════════════════════════════════════════════════════════════════╗
║                 GUIA DE AGREGAÇÃO POR TIPO DE VARIÁVEL                    ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                            ║
║  PRECIPITAÇÃO / CHUVA:                                                    ║
║    Métrica: SUM (somar horários)                                          ║
║    Razão: Você quer o TOTAL de chuva do dia                             ║
║    Exemplo: 24 horas com 0.5mm cada = 12mm diários                      ║
║                                                                            ║
║  TEMPERATURA (T, Tmax, Tmin):                                             ║
║    Métrica: MEAN (média)                                                  ║
║    Razão: Temperatura média é mais representativa                         ║
║    Opção: Usar máx e mín separadamente                                   ║
║    Exemplo: [10, 15, 20, 18, 12] → média = 15°C                         ║
║                                                                            ║
║  PRESSÃO ATMOSFÉRICA:                                                     ║
║    Métrica: MEAN (média)                                                  ║
║    Razão: Varia pouco, média é estável                                   ║
║    Exemplo: [1012, 1013, 1013.5] → 1012.8 hPa                           ║
║                                                                            ║
║  UMIDADE RELATIVA (UR):                                                   ║
║    Métrica: MEAN (média)                                                  ║
║    Razão: Variação ao longo do dia é suavizada                           ║
║    Opção: Usar máx/mín em contextos específicos                          ║
║    Exemplo: [50%, 60%, 70%] → 60%                                        ║
║                                                                            ║
║  VELOCIDADE DO VENTO (WS):                                                ║
║    Métrica: MEAN ou MEDIAN                                                ║
║    Razão: Vento tem picos; MEDIAN é mais robusto                         ║
║    Cuidado: MAX não é bom para treinar modelos                           ║
║                                                                            ║
║  RADIAÇÃO SOLAR:                                                          ║
║    Métrica: MEAN (média) ou SUM (total diário)                           ║
║    Razão: Depende do contexto (energia vs temperatura)                   ║
║                                                                            ║
║  IRRADIÂNCIA (W/m²):                                                      ║
║    Métrica: MEAN (média diária)                                           ║
║    Razão: Fotossíntese responde à média                                  ║
║                                                                            ║
╠════════════════════════════════════════════════════════════════════════════╣
║                            ALERTAS IMPORTANTES                            ║
╠════════════════════════════════════════════════════════════════════════════╣
║                                                                            ║
║  1. NÃO MIX GRANULARIDADES                                                ║
║     ❌ Não misture dados horários com dados diários no treinamento       ║
║     ✅ Sempre agregue para uma única frequência                          ║
║                                                                            ║
║  2. VALIDAR INTEGRIDADE                                                   ║
║     Soma de precipitação diária = soma de precipitação horária           ║
║     Usar check_aggregation_quality()                                     ║
║                                                                            ║
║  3. CUIDADO COM VALORES FALTANTES                                         ║
║     Se há gaps nos dados horários:                                       ║
║     - Preencher com interpolação ANTES de agregar                        ║
║     - Ou remover dias incompletos                                        ║
║                                                                            ║
║  4. TIMESTAMP ALINHAMENTO                                                 ║
║     Verificar timezone e daylight saving time                            ║
║                                                                            ║
║  5. OUTLIERS                                                              ║
║     Use MEDIAN em vez de MEAN se há outliers                             ║
║     Ex: vento com picos, pode usar MEDIAN                                ║
║                                                                            ║
╚════════════════════════════════════════════════════════════════════════════╝
"""


if __name__ == "__main__":
    print(AGGREGATION_GUIDE)
    
    print("\n" + "="*70)
    print("EXECUTANDO EXEMPLO")
    print("="*70 + "\n")
    
    df_hourly, df_daily = exemplo_agregacao_horaria_para_diaria()
    
    # Validar qualidade
    print("\n" + "="*70)
    print("[6] VALIDAÇÃO DE QUALIDADE")
    print("="*70)
    alerts = check_aggregation_quality(df_hourly, df_daily)
    for alert_name, alert_msg in alerts.items():
        print(f"\n{alert_msg}")
