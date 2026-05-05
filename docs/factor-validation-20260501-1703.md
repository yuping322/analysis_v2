# Factor Random Sampling Validation Report (Static Analysis)

**Execution Time:** 2026-05-01-1703
**Random Seed:** 42
**Date Range:** 2025-01-01 ~ 2026-04-25
**Sampling Plan:** 3 trading days x 20 factors/day = 60 total
**Test Symbol:** 000001.XSHE
**Mode:** Static registration parsing (runtime validation skipped - missing akshare dependency)

---

## 1. Sampling Statistics

| Metric | Value |
|--------|-------|
| Total Registered Factors | 762 |
| Sampled Factors | 27 |
| Trading Days Tested | 3 |
| Runtime Validation | Skipped (akshare not available) |

### 1.1 Trading Day Distribution

- **2025-01-20**: 20 factors
- **2025-04-01**: 20 factors
- **2025-08-01**: 20 factors

### 1.2 Category Coverage

| Category | Total Factors | Sampled | Coverage |
|----------|--------------|---------|----------|
| analyst | 2 | 1 | 1/2 |
| barra | 13 | 1 | 1/13 |
| candlestick | 6 | 1 | 1/6 |
| custom | 5 | 1 | 1/5 |
| events | 2 | 1 | 1/2 |
| financial | 85 | 1 | 1/85 |
| gs_quant | 25 | 1 | 1/25 |
| intraday | 16 | 1 | 1/16 |
| macro | 1 | 1 | 1/1 |
| momentum | 25 | 1 | 1/25 |
| money_flow | 6 | 1 | 1/6 |
| northbound | 4 | 1 | 1/4 |
| other | 3 | 1 | 1/3 |
| price_position | 6 | 1 | 1/6 |
| qlib | 292 | 1 | 1/292 |
| return_derived | 7 | 1 | 1/7 |
| risk | 12 | 1 | 1/12 |
| sentiment | 16 | 1 | 1/16 |
| style_growth | 3 | 1 | 1/3 |
| style_quality | 70 | 1 | 1/70 |
| style_value | 11 | 1 | 1/11 |
| talib | 53 | 1 | 1/53 |
| technical | 50 | 1 | 1/50 |
| trend_efficiency | 3 | 1 | 1/3 |
| volatility | 15 | 1 | 1/15 |
| volume | 29 | 1 | 1/29 |
| volume_extended | 2 | 1 | 1/2 |

---

## 2. Sampled Factors

| # | Factor Name | Category | File |
|---|-------------|----------|------|
| 1 | var_95_20 | volatility | volatility_extended.py |
| 2 | log_return_1 | return_derived | return_derived.py |
| 3 | market_cap | style_value | style_value.py |
| 4 | intraday_high_low_ratio | intraday | intraday_autocorr.py |
| 5 | efficiency_ratio_20 | trend_efficiency | trend_efficiency.py |
| 6 | zscore_slope | custom | custom.py |
| 7 | average_turnover_60d | sentiment | sentiment.py |
| 8 | vosc | volume | volume.py |
| 9 | ebitda | financial | financials.py |
| 10 | shareholder_count_change | events | events.py |
| 11 | talib_MACDEXT | talib | technical_talib.py |
| 12 | gs_drawdown_series | gs_quant | gs_quant_factors.py |
| 13 | ma_20 | technical | technical.py |
| 14 | my_zscore | other | factory.py |
| 15 | cmf_20 | money_flow | money_flow.py |
| 16 | alpha191_011 | qlib | qlib_alpha.py |
| 17 | cumulative_range | barra | barra.py |
| 18 | volume_zscore_20 | volume_extended | volume_extended.py |
| 19 | high_low_ratio | candlestick | candlestick.py |
| 20 | percentile_60 | price_position | price_position.py |
| 21 | analyst_consensus_strength | analyst | analyst.py |
| 22 | variance_20 | risk | risk.py |
| 23 | operating_profit_ratio | style_quality | style_quality.py |
| 24 | earnings_growth | style_growth | style_growth.py |
| 25 | cr_20 | momentum | momentum.py |
| 26 | shibor_beta | macro | macro.py |
| 27 | north_flow_ratio | northbound | northbound.py |

---

## 3. Static Analysis Observations

### 3.1 Largest Factor Files

| File | Size |
|------|------|
| qlib_alpha.py | 364.8 KB |
| financials.py | 124.5 KB |
| style_quality.py | 103.3 KB |
| base.py | 36.4 KB |
| risk.py | 35.5 KB |
| technical.py | 35.5 KB |
| barra.py | 25.2 KB |
| momentum.py | 24.1 KB |
| run_validation_v2.py | 22.3 KB |
| run_validation_fixed.py | 22.2 KB |

### 3.2 Duplicate Factor Names Across Files

No duplicate factor names found.

### 3.3 Categories with Low Sampling Coverage

| Category | Sampled | Total | Warning |
|----------|---------|-------|---------|
| volatility | 1 | 15 | Low sampling rate (<2 for large categories) |
| return_derived | 1 | 7 | Low sampling rate (<2 for large categories) |
| style_value | 1 | 11 | Low sampling rate (<2 for large categories) |
| intraday | 1 | 16 | Low sampling rate (<2 for large categories) |
| custom | 1 | 5 | Low sampling rate (<2 for large categories) |
| sentiment | 1 | 16 | Low sampling rate (<2 for large categories) |
| volume | 1 | 29 | Low sampling rate (<2 for large categories) |
| financial | 1 | 85 | Low sampling rate (<2 for large categories) |
| talib | 1 | 53 | Low sampling rate (<2 for large categories) |
| gs_quant | 1 | 25 | Low sampling rate (<2 for large categories) |
| technical | 1 | 50 | Low sampling rate (<2 for large categories) |
| money_flow | 1 | 6 | Low sampling rate (<2 for large categories) |
| qlib | 1 | 292 | Low sampling rate (<2 for large categories) |
| barra | 1 | 13 | Low sampling rate (<2 for large categories) |
| candlestick | 1 | 6 | Low sampling rate (<2 for large categories) |
| price_position | 1 | 6 | Low sampling rate (<2 for large categories) |
| risk | 1 | 12 | Low sampling rate (<2 for large categories) |
| style_quality | 1 | 70 | Low sampling rate (<2 for large categories) |
| momentum | 1 | 25 | Low sampling rate (<2 for large categories) |
| northbound | 1 | 4 | Low sampling rate (<2 for large categories) |

### 3.4 Registration Pattern Distribution

| Pattern Type | Count |
|--------------|-------|
| FactorRegistry.register | 1451 |
| register_factor call | 2 |

---

## 4. Runtime Validation Skipped

**Reason:** `akshare` dependency not installed in the current execution environment.

Prior runtime validation runs (see docs/factor-validation-2026-04-30-1449.md) showed:
- **78.3% Pass Rate** (47/60 samples passed cleanly)
- **21.7% Warning Rate** (13/60 had time alignment issues)
- **0% Failure Rate** (no crashes or numerical errors)
- **P2 issues only**: Time alignment mismatches in barra, events, financial categories

### To Enable Full Runtime Validation

```bash
cd /sessions/vigilant-practical-archimedes/mnt/analysis_v2
source .venv3.8.20/bin/activate
pip install akshare sqlalchemy pymysql
python factor_validation_script.py
```

---

## 5. Recommendations

1. **Missing dependencies**: Install akshare, sqlalchemy, pymysql for full runtime validation

2. **Time alignment issues** (already identified, P2 severity):
   - 13 factors returned index dates not matching expected dates
   - Affected: barra (earnings_yield), events, financial factors
   - Root cause: These factors use fiscal period end dates rather than trading dates

3. **High-NaN factors** (financial/quality categories):
   - These factors use sparse financial report data
   - NaN ratios up to 100% outside fiscal reporting periods
   - This is expected behavior, not a bug

4. **Categories needing more testing**:
   - style_quality (3/3 factors showed warnings in prior run)
   - barra risk factors
   - financial factors

---

*Report generated automatically - static analysis mode*
