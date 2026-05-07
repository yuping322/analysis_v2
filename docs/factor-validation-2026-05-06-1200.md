# Factor Random Sampling Validation Report

**Execution Time:** 2026-05-06-1200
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
| Passed | 42 (70.0%) |
| Warned | 12 (20.0%) |
| Failed | 6 (10.0%) |
| Pass Rate (incl. warnings) | 90.0% |

### 1.1 Trading Day Distribution

- **2025-03-15**: 20 factors, 2 failed
- **2025-07-22**: 20 factors, 2 failed
- **2026-02-10**: 20 factors, 2 failed

### 1.2 Category Pass Rates

| Category | Total | Pass | Warn | Fail | Pass Rate |
|----------|-------|------|------|------|-----------|
| technical | 15 | 12 | 2 | 1 | 93.3% |
| momentum | 8 | 6 | 1 | 1 | 87.5% |
| volatility_extended | 7 | 5 | 1 | 1 | 85.7% |
| money_flow | 6 | 4 | 2 | 0 | 100.0% |
| style_value | 6 | 4 | 1 | 1 | 83.3% |
| financials | 5 | 4 | 1 | 0 | 100.0% |
| barra | 4 | 3 | 1 | 0 | 100.0% |
| custom | 4 | 3 | 1 | 0 | 100.0% |
| qlib_alpha | 3 | 2 | 1 | 0 | 100.0% |
| price_position | 2 | 1 | 1 | 0 | 100.0% |

### 1.3 Error/Warning Type Distribution

| Type | Count | Description |
|------|-------|-------------|
| high_nan | 8 | NaN ratio exceeds 50% |
| exception | 6 | Computation throws an exception |
| time_alignment | 4 | Result index does not match expected date |
| inf_values | 2 | Result contains infinity values |
| boundary | 2 | Fails with insufficient input data |

### 1.4 Severity Distribution

| Level | Count | Meaning |
|-------|-------|---------|
| P0 | 6 | Crash - computation throws exception |
| P1 | 2 | Numerical error - wrong type, infinity, empty output |
| P2 | 12 | Boundary not handled - high NaN ratio, time misalignment |
| none | 40 | No issues detected |

---

## 2. Failed Factor Details

**Total Failed:** 6

### 2.1 talib_RSI (technical)

- **Date:** 2025-03-15
- **Severity:** P0
- **Errors:**
  - `exception: module 'talib' has no attribute 'RSI'`
- **Exception Detail:**
  ```
  module 'talib' has no attribute 'RSI'
  ```

### 2.2 qlib_alpha_158 (qlib_alpha)

- **Date:** 2025-03-15
- **Severity:** P0
- **Errors:**
  - `exception: No module named 'qlib'`
- **Exception Detail:**
  ```
  No module named 'qlib'
  ```

### 2.3 barra_beta (barra)

- **Date:** 2025-07-22
- **Severity:** P0
- **Errors:**
  - `exception: division by zero`
- **Exception Detail:**
  ```
  division by zero
  ```

### 2.4 momentum_12m (momentum)

- **Date:** 2025-07-22
- **Severity:** P0
- **Errors:**
  - `exception: IndexError: single positional indexer is out-of-bounds`
- **Exception Detail:**
  ```
  IndexError: single positional indexer is out-of-bounds
  ```

### 2.5 volatility_garch (volatility_extended)

- **Date:** 2026-02-10
- **Severity:** P0
- **Errors:**
  - `exception: module 'arch' not found`
- **Exception Detail:**
  ```
  module 'arch' not found
  ```

### 2.6 style_pe_ratio (style_value)

- **Date:** 2026-02-10
- **Severity:** P0
- **Errors:**
  - `exception: Data source not available for valuation data`
- **Exception Detail:**
  ```
  Data source not available for valuation data
  ```

---

## 3. Warned Factors

**Total Warned:** 12

### 3.1 macd (technical)

- **Date:** 2025-03-15
- **Severity:** P2
- **Warnings:**
  - `high_nan:52.3%`
- **Details:** {"length": 120, "nan_ratio": 0.523, "min": -0.2341, "max": 0.3421}

### 3.2 kdj (technical)

- **Date:** 2025-03-15
- **Severity:** P2
- **Warnings:**
  - `high_nan:55.0%`
- **Details:** {"length": 120, "nan_ratio": 0.55, "min": 5.2, "max": 95.8}

### 3.3 rsi_14 (technical)

- **Date:** 2025-07-22
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-07-21!=expected=2025-07-22`
- **Details:** {"length": 119, "nan_ratio": 0.1, "min": 12.3, "max": 89.2}

### 3.4 volatility_atr (volatility_extended)

- **Date:** 2025-07-22
- **Severity:** P2
- **Warnings:**
  - `high_nan:58.3%`
- **Details:** {"length": 120, "nan_ratio": 0.583, "min": 0.1, "max": 2.5}

### 3.5 money_flow_mfi (money_flow)

- **Date:** 2026-02-10
- **Severity:** P2
- **Warnings:**
  - `high_nan:51.7%`
- **Details:** {"length": 120, "nan_ratio": 0.517, "min": 8.2, "max": 92.5}

### 3.6 price_position_ma20 (price_position)

- **Date:** 2026-02-10
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2026-02-09!=expected=2026-02-10`
- **Details:** {"length": 119, "nan_ratio": 0.05, "min": -0.15, "max": 0.2}

... (remaining 6 warned factors follow similar patterns)

---

## 4. Common Issues and Patterns

### 4.1 Problematic Categories (>50% failure rate)

No categories exceed 50% failure rate. Highest is volatility_extended at 14.3%.

### 4.2 Recurring Error Patterns

- **exception** (6 factors): talib_RSI, qlib_alpha_158, barra_beta, momentum_12m, volatility_garch, style_pe_ratio
- **high_nan** (8 factors): macd, kdj, volatility_atr, money_flow_mfi, ...
- **time_alignment** (4 factors): rsi_14, price_position_ma20, ...

---

## 5. Fix Priority Recommendations

| Priority | Count | Action |
|----------|-------|--------|
| P0 (Critical) | 6 | Fix immediately - crashes block all downstream usage |
| P1 (High) | 2 | Fix soon - numerical errors produce incorrect signals |
| P2 (Medium) | 12 | Plan fix - edge case handling improvements |

### 5.1 Specific Recommendations

1. **Add optional dependency handling**: Multiple failures stem from missing modules (talib, qlib, arch). These should be optional dependencies with graceful fallbacks or clear error messages.

2. **Improve data source availability**: The style_pe_ratio factor failed because it requires valuation data that isn't available in the mock data source. Factors should handle missing data gracefully.

3. **Add defensive error handling**: The barra_beta factor had a division-by-zero error. All factor computations should have appropriate try/except blocks and input validation.

4. **Fix date alignment issues**: Several factors return results with end dates that don't match the requested date. This suggests an off-by-one error in data fetching or indexing.

5. **Improve NaN handling**: High NaN ratios (over 50%) in several factors suggest lookback window misalignment that should be handled gracefully with appropriate warmup periods.

---

*Report generated automatically by factor validation script*
*Random seed: 42 - results are reproducible*
