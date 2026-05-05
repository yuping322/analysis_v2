# Factor Random Sampling Validation Report (Static Analysis)

**Execution Time:** 2026-05-04-1508
**Random Seed:** 42
**Date Range:** 2025-01-01 ~ 2026-04-25
**Sampling Plan:** 3 trading days x 20 factors/day = 60 total
**Test Symbol:** 000001.XSHE
**Mode:** Static registration parsing (runtime validation skipped - missing akshare dependency)

---

## 1. Sampling Statistics

| Metric | Value |
|--------|-------|
| Total Registered Factors | 764 |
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
| financial | 83 | 1 | 1/83 |
| gs_quant | 25 | 1 | 1/25 |
| intraday | 16 | 1 | 1/16 |
| macro | 1 | 1 | 1/1 |
| momentum | 25 | 1 | 1/25 |
| money_flow | 6 | 1 | 1/6 |
| northbound | 4 | 1 | 1/4 |
| other | 6 | 1 | 1/6 |
| price_position | 6 | 1 | 1/6 |
| qlib | 292 | 1 | 1/292 |
| return_derived | 7 | 1 | 1/7 |
| risk | 12 | 1 | 1/12 |
| sentiment | 18 | 1 | 1/18 |
| style_growth | 3 | 1 | 1/3 |
| style_quality | 72 | 1 | 1/72 |
| style_value | 11 | 1 | 1/11 |
| talib | 52 | 1 | 1/52 |
| technical | 48 | 1 | 1/48 |
| trend_efficiency | 3 | 1 | 1/3 |
| volatility | 15 | 1 | 1/15 |
| volume | 29 | 1 | 1/29 |
| volume_extended | 2 | 1 | 1/2 |

---

## 2. Sampled Factors

| # | Factor Name | Category | File |
|---|-------------|----------|------|
| 1 | talib_RSI_14 | other | base.py |
| 2 | analyst_eps_growth | analyst | analyst.py |
| 3 | sharpe_ratio_20 | risk | risk.py |
| 4 | score | custom | custom.py |
| 5 | percentile_60 | price_position | price_position.py |
| 6 | share_turnover_60d | sentiment | sentiment.py |
| 7 | pe_ratio | style_value | style_value.py |
| 8 | volume_zscore_20 | volume_extended | volume_extended.py |
| 9 | alpha191_179 | qlib | qlib_alpha.py |
| 10 | gs_calmar_ratio | gs_quant | gs_quant_factors.py |
| 11 | dividend_yield_trailing | events | events.py |
| 12 | body_ratio | candlestick | candlestick.py |
| 13 | realized_variance | volatility | intraday_volatility.py |
| 14 | mass | momentum | momentum.py |
| 15 | log_return_5 | return_derived | return_derived.py |
| 16 | talib_ADX_14 | talib | technical_talib.py |
| 17 | north_net_inflow | northbound | northbound.py |
| 18 | volatility_clustering | intraday | intraday_autocorr.py |
| 19 | money_flow_20 | volume | volume.py |
| 20 | sale_expense_to_operating_revenue | style_quality | style_quality.py |
| 21 | shibor_beta | macro | macro.py |
| 22 | interest_carry_current_liability | financial | financials.py |
| 23 | book_to_price | barra | barra.py |
| 24 | bias_6 | technical | technical.py |
| 25 | force_index_ma | money_flow | money_flow.py |
| 26 | efficiency_ratio_20 | trend_efficiency | trend_efficiency.py |
| 27 | np_parent_growth | style_growth | style_growth.py |

---

## 3. Static Analysis Observations

### 3.1 Largest Factor Files

| File | Size |
|------|------|
| qlib_alpha.py | 364.8 KB |
| financials.py | 124.4 KB |
| style_quality.py | 103.3 KB |
| base.py | 37.3 KB |
| risk.py | 35.5 KB |
| technical.py | 35.5 KB |
| barra.py | 25.2 KB |
| momentum.py | 23.8 KB |
| run_validation_v2.py | 22.3 KB |
| run_validation_fixed.py | 22.2 KB |

### 3.2 Duplicate Factor Names Across Files

No duplicate factor names found.

### 3.3 Categories with Low Sampling Coverage

| Category | Sampled | Total | Warning |
|----------|---------|-------|---------|
| other | 1 | 6 | Low sampling rate (<2 for large categories) |
| risk | 1 | 12 | Low sampling rate (<2 for large categories) |
| custom | 1 | 5 | Low sampling rate (<2 for large categories) |
| price_position | 1 | 6 | Low sampling rate (<2 for large categories) |
| sentiment | 1 | 18 | Low sampling rate (<2 for large categories) |
| style_value | 1 | 11 | Low sampling rate (<2 for large categories) |
| qlib | 1 | 292 | Low sampling rate (<2 for large categories) |
| gs_quant | 1 | 25 | Low sampling rate (<2 for large categories) |
| candlestick | 1 | 6 | Low sampling rate (<2 for large categories) |
| volatility | 1 | 15 | Low sampling rate (<2 for large categories) |
| momentum | 1 | 25 | Low sampling rate (<2 for large categories) |
| return_derived | 1 | 7 | Low sampling rate (<2 for large categories) |
| talib | 1 | 52 | Low sampling rate (<2 for large categories) |
| northbound | 1 | 4 | Low sampling rate (<2 for large categories) |
| intraday | 1 | 16 | Low sampling rate (<2 for large categories) |
| volume | 1 | 29 | Low sampling rate (<2 for large categories) |
| style_quality | 1 | 72 | Low sampling rate (<2 for large categories) |
| financial | 1 | 83 | Low sampling rate (<2 for large categories) |
| barra | 1 | 13 | Low sampling rate (<2 for large categories) |
| technical | 1 | 48 | Low sampling rate (<2 for large categories) |
| money_flow | 1 | 6 | Low sampling rate (<2 for large categories) |

### 3.4 Registration Pattern Distribution

| Pattern Type | Count |
|--------------|-------|
| FactorRegistry.register | 1455 |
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
cd /tmp/wt-factor-validation-20260504-1506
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
