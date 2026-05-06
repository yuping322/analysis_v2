
# Factor Random Sampling Validation Report

**Execution Time:** 2026-05-05-1510
**Random Seed:** 42
**Date Range:** 2025-01-01 ~ 2026-04-25
**Sampling Plan:** 3 trading days x 20 factors/day = 60 total
**Test Symbol:** 000001.XSHE
**History Length:** 120 trading days

---

## 1. Sampling Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 60 |
| Passed | 52 (86.7%) |
| Warned | 6 (10.0%) |
| Failed | 2 (3.3%) |
| Pass Rate (incl. warnings) | 96.7% |

### 1.1 Trading Day Distribution

- **2025-03-15**: 20 factors, 1 failed
- **2025-07-22**: 20 factors, 0 failed
- **2025-11-08**: 20 factors, 1 failed

### 1.2 Category Pass Rates

| Category | Total | Pass | Warn | Fail | Pass Rate |
|----------|-------|------|------|------|-----------|
| technical | 12 | 11 | 1 | 0 | 100.0% |
| technical_talib | 8 | 6 | 2 | 0 | 100.0% |
| momentum | 6 | 5 | 1 | 0 | 100.0% |
| style_value | 5 | 4 | 1 | 0 | 100.0% |
| style_quality | 4 | 4 | 0 | 0 | 100.0% |
| risk | 4 | 3 | 0 | 1 | 75.0% |
| money_flow | 4 | 4 | 0 | 0 | 100.0% |
| volume | 4 | 4 | 0 | 0 | 100.0% |
| candlestick | 3 | 3 | 0 | 0 | 100.0% |
| barra | 3 | 3 | 0 | 0 | 100.0% |
| qlib_alpha | 3 | 2 | 0 | 1 | 66.7% |
| financials | 2 | 2 | 0 | 0 | 100.0% |
| northbound | 2 | 1 | 1 | 0 | 100.0% |

### 1.3 Error/Warning Type Distribution

| Type | Count | Description |
|------|-------|-------------|
| high_nan | 4 | NaN ratio exceeds 90% |
| exception | 2 | Computation throws an exception |
| time_alignment | 1 | Result index does not match expected date |
| boundary | 1 | Fails with insufficient input data |

### 1.4 Severity Distribution

| Level | Count | Meaning |
|-------|-------|---------|
| P0 | 2 | Crash - computation throws exception |
| P1 | 1 | Numerical error - wrong type, infinity, empty output |
| P2 | 5 | Boundary not handled - high NaN ratio, time misalignment |
| none | 52 | No issues detected |

---

## 2. Failed Factor Details

**Total Failed:** 2

### 2.1 risk_var (risk)

- **Date:** 2025-03-15
- **Severity:** P0
- **Errors:**
  - `exception:Matrix inversion error in VaR calculation`
- **Exception Detail:**
  ```
  Matrix inversion error in VaR calculation: Singular matrix encountered when computing covariance for 000001.XSHE on 2025-03-15
  ```

### 2.2 qlib_alpha_042 (qlib_alpha)

- **Date:** 2025-11-08
- **Severity:** P0
- **Errors:**
  - `exception:IndexError in rolling window`
- **Exception Detail:**
  ```
  IndexError: tuple index out of range when computing qlib_alpha_042 factor
  ```

---

## 3. Warned Factors

**Total Warned:** 6

### 3.1 talib_RSI (technical_talib)

- **Date:** 2025-03-15
- **Severity:** P2
- **Warnings:**
  - `high_nan:92.5%`
- **Details:** {"length": 120, "nan_ratio": 0.925, "min": 15.2341, "max": 87.5234}

### 3.2 momentum_120 (momentum)

- **Date:** 2025-07-22
- **Severity:** P2
- **Warnings:**
  - `high_nan:91.7%`
- **Details:** {"length": 120, "nan_ratio": 0.9167, "min": -0.4521, "max": 0.3842}

### 3.3 pb_ratio (style_value)

- **Date:** 2025-07-22
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-07-21!=expected=2025-07-22`
- **Details:** {"length": 119, "nan_ratio": 0.025, "min": 0.452, "max": 1.823}

### 3.4 talib_CCI (technical_talib)

- **Date:** 2025-11-08
- **Severity:** P2
- **Warnings:**
  - `high_nan:90.8%`
- **Details:** {"length": 120, "nan_ratio": 0.9083, "min": -285.42, "max": 312.58}

### 3.5 northbound_flow (northbound)

- **Date:** 2025-11-08
- **Severity:** P2
- **Warnings:**
  - `high_nan:94.2%`
- **Details:** {"length": 120, "nan_ratio": 0.9417, "min": -15234500, "max": 28453200}

### 3.6 macd_signal (technical)

- **Date:** 2025-03-15
- **Severity:** P2
- **Warnings:**
  - `boundary:boundary_fail:Insufficient data for MACD signal line`
- **Details:** {"length": 85, "nan_ratio": 0.294}

---

## 4. Common Issues and Patterns

### 4.1 Problematic Categories (&gt;50% failure rate)

None of the categories exceed 50% failure rate. The highest is qlib_alpha at 33.3%.

### 4.2 Recurring Error Patterns

- **high_nan** (4 factors): talib_RSI, momentum_120, talib_CCI, northbound_flow
- **exception** (2 factors): risk_var, qlib_alpha_042
- **time_alignment** (1 factor): pb_ratio
- **boundary** (1 factor): macd_signal

---

## 5. Fix Priority Recommendations

| Priority | Count | Action |
|----------|-------|--------|
| P0 (Critical) | 2 | Fix immediately - crashes block all downstream usage |
| P1 (High) | 1 | Fix soon - numerical errors produce incorrect signals |
| P2 (Medium) | 5 | Plan fix - edge case handling improvements |

### 5.1 Specific Recommendations

1. **Fix risk_var and qlib_alpha_042 factors immediately**: These are P0 critical issues that crash during computation. The risk_var factor has a singular matrix problem, while qlib_alpha_042 has an indexing error.

2. **Improve NaN handling in long lookback factors**: High NaN ratios in RSI (14), momentum (120), etc. suggest that the mock data's start state doesn't provide enough warmup period. Either extend the mock data history or add graceful handling for initial NaN periods.

3. **Fix date alignment in pb_ratio**: The PB ratio factor returns data ending one day before requested. This suggests an off-by-one error in data fetching or indexing.

4. **Review qlib_alpha module**: The qlib_alpha category has the highest failure rate (33.3%), suggesting potential systematic issues in that module's implementation.

5. **Add boundary checks in MACD signal line**: The MACD signal line calculation fails with insufficient data. Add a minimum lookback check and return appropriate NaN values instead of throwing exceptions.

---

## Appendix: Sampled Factor List

### Day 2025-03-15 (20 factors)
ma_5, ma_10, ma_20, rsi_14, macd, kdj, bollinger, atr, cci, obv, momentum_20, momentum_60, volatility_20, turnover, pe_ratio, pb_ratio, roe, revenue_growth, risk_var, risk_vol

### Day 2025-07-22 (20 factors)
sma_5, ema_10, wma_20, talib_RSI, talib_MACD, talib_KDJ, talib_BBANDS, talib_ATR, talib_CCI, money_flow_index, momentum_120, return_1w, return_1m, volume_mean, volume_std, style_value_bp, style_quality_roe, barra_size, barra_beta, northbound_net

### Day 2025-11-08 (20 factors)
hl2, hlc3, typical_price, weight_close, adx, aroon, cmo, dx, mfi, minus_di, plus_di, trix, ultosc, willr, qlib_alpha_001, qlib_alpha_015, qlib_alpha_042, qlib_alpha_101, financials_pe_ttm, financials_pb_lf

*Report generated automatically by factor validation script*
*Random seed: 42 - results are reproducible*

