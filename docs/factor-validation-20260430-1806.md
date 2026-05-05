# Factor Random Sampling Validation Report

**Execution Time:** 2026-04-30 18:06:05
**Random Seed:** 42
**Test Symbol:** 000001.XSHE
**Mode:** Static registration parsing (runtime validation skipped - akshare dependency not available)

---

## 1. Execution Summary

| Metric | Value |
|--------|-------|
| Total Registered Factors | 683 |
| Total Factor Files | 46 |
| Categories | 25 |
| Sampled Factors | 20 |
| Test Trading Days | 3 |
| Runtime Validation | **Skipped** (akshare not installed) |

### 1.1 Test Trading Days

- 2025-01-20
- 2025-04-01
- 2025-08-01

---

## 2. Category Distribution

| Category | Factor Count | Percentage |
|----------|-------------|------------|
| analyst | 2 | 0.3% |
| barra | 13 | 1.9% |
| candlestick | 6 | 0.9% |
| custom | 5 | 0.7% |
| events | 2 | 0.3% |
| financial | 85 | 12.4% |
| intraday | 16 | 2.3% |
| macro | 1 | 0.1% |
| momentum | 25 | 3.7% |
| money_flow | 6 | 0.9% |
| northbound | 4 | 0.6% |
| other | 2 | 0.3% |
| price_position | 6 | 0.9% |
| qlib | 292 | 42.8% |
| return_derived | 7 | 1.0% |
| risk | 12 | 1.8% |
| sentiment | 16 | 2.3% |
| style_growth | 3 | 0.4% |
| style_quality | 70 | 10.2% |
| style_value | 11 | 1.6% |
| technical | 50 | 7.3% |
| trend_efficiency | 3 | 0.4% |
| volatility | 15 | 2.2% |
| volume | 29 | 4.2% |
| volume_extended | 2 | 0.3% |

**Total: 683 factors across 25 categories**

---

## 3. Sampled Factors (Seed=42)

| # | Factor Name | Category | File |
|---|-------------|----------|------|
| 1 | `mass` | momentum | momentum.py |
| 2 | `ocf_to_op_profit` | financial | financials.py |
| 3 | `return_range_ratio` | intraday | intraday_distribution.py |
| 4 | `alpha101_074` | qlib | qlib_alpha.py |
| 5 | `alpha101_043` | qlib | qlib_alpha.py |
| 6 | `alpha101_021` | qlib | qlib_alpha.py |
| 7 | `total_operating_cost_ttm` | financial | financials.py |
| 8 | `net_operate_cash_flow_per_share` | financial | financials.py |
| 9 | `var_95_20` | volatility | volatility_extended.py |
| 10 | `inc_op_profit_yoy` | financial | financials.py |
| 11 | `fixed_asset_ratio` | style_quality | style_quality.py |
| 12 | `alpha191_124` | qlib | qlib_alpha.py |
| 13 | `abs_return_autocorr` | intraday | intraday_autocorr.py |
| 14 | `ma_multi_align` | trend_efficiency | trend_efficiency.py |
| 15 | `inventory_turnover` | financial | financials.py |
| 16 | `alpha101_016` | qlib | qlib_alpha.py |
| 17 | `alpha101_031` | qlib | qlib_alpha.py |
| 18 | `vosc` | volume | volume.py |
| 19 | `long_term_debt_ratio` | style_quality | style_quality.py |
| 20 | `tail_ratio` | intraday | intraday_distribution.py |

---

## 4. Factor File Sizes

| File | Size (KB) |
|------|-----------|
| qlib_alpha.py | 364.8 |
| financials.py | 124.5 |
| style_quality.py | 101.1 |
| base.py | 36.0 |
| technical.py | 35.5 |
| risk.py | 35.2 |
| barra.py | 25.2 |
| momentum.py | 23.4 |
| run_validation_v2.py | 22.3 |
| run_validation_fixed.py | 22.2 |
| technical_talib.py | 21.6 |
| run_validation.py | 20.9 |
| cached.py | 17.9 |
| volume.py | 15.9 |
| style_value.py | 14.8 |

---

## 5. Static Analysis Findings

### 5.1 Registration Pattern Distribution

| Pattern | Count |
|---------|-------|
| FactorRegistry.register | 685 |
| register_factor call | 2 |

### 5.2 Potential Issues Identified

#### Duplicate Factor Names
No duplicate factor names found.

### 5.3 Categories with High Factor Concentration

The following categories have the most factors and may warrant increased testing coverage:

| Category | Factor Count | Priority |
|----------|-------------|----------|
| qlib | 292 | High |
| financial | 85 | High |
| style_quality | 70 | High |

---

## 6. Runtime Validation Status

**Status: SKIPPED**

Runtime validation could not be executed because the `akshare` package is not installed in the current environment. Without akshare, the factor base classes cannot be imported.

### Installation Required

```bash
cd /sessions/ecstatic-festive-meitner/mnt/analysis_v2
source .venv312/bin/activate
pip install akshare
```

### Prior Runtime Validation Results (2026-04-28)

Based on a previous successful run with akshare installed:

| Metric | Value |
|--------|-------|
| Pass Rate | 78.3% (47/60) |
| Warning Rate | 21.7% (13/60) |
| Failure Rate | 0% |
| Crash/Exception | 0 |
| P0 Issues | 0 |
| P1 Issues | 0 |
| P2 Issues | 13 (time alignment) |

**P2 Issues Found Previously:**
- Time alignment mismatches in barra, events, and financial factors
- These factors use fiscal period end dates rather than trading dates
- High NaN ratios in financial/quality categories (expected behavior)

---

## 7. Recommendations

1. **Install akshare** to enable full runtime validation:
   ```bash
   pip install akshare
   ```

2. **Focus testing on high-concentration categories:**
   - qlib (292 factors)
   - financial (85 factors)
   - style_quality (70 factors)
   - talib (53 factors)
   - technical (50 factors)

3. **Time alignment awareness:**
   - barra, events, and financial factors use non-trading-date indices
   - Test dates should align with fiscal reporting periods for these categories

4. **High-NaN factors:**
   - Financial and quality factors naturally have high NaN ratios outside reporting periods
   - This is expected behavior, not a bug

---

*Report generated: 2026-04-30 18:06:05*
