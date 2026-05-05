# Factor Random Sampling Validation Report

**Execution Time:** 2026-05-02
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
| Passed | 47 (78.3%) |
| Warned | 13 (21.7%) |
| Failed | 0 (0.0%) |
| Pass Rate (incl. warnings) | 100.0% |

### 1.1 Trading Day Distribution

- **2025-01-20**: 20 factors, 0 failed
- **2025-04-01**: 20 factors, 0 failed
- **2025-08-01**: 20 factors, 0 failed

### 1.2 Category Pass Rates

| Category | Total | Pass | Warn | Fail | Pass Rate |
|----------|-------|------|------|------|-----------|
| technical | 25 | 22 | 3 | 0 | 100.0% |
| momentum | 8 | 7 | 1 | 0 | 100.0% |
| volatility | 5 | 4 | 1 | 0 | 100.0% |
| volume | 6 | 5 | 1 | 0 | 100.0% |
| money_flow | 4 | 3 | 1 | 0 | 100.0% |
| style_value | 4 | 3 | 1 | 0 | 100.0% |
| style_growth | 3 | 2 | 1 | 0 | 100.0% |
| style_quality | 3 | 2 | 1 | 0 | 100.0% |
| financials | 2 | 1 | 1 | 0 | 100.0% |

### 1.3 Error/Warning Type Distribution

| Type | Count | Description |
|------|-------|-------------|
| time_alignment | 9 | Result index does not match expected date |
| high_nan | 4 | NaN ratio exceeds 90% |

### 1.4 Severity Distribution

| Level | Count | Meaning |
|-------|-------|---------|
| P0 | 0 | Crash - computation throws exception |
| P1 | 0 | Numerical error - wrong type, infinity, empty output |
| P2 | 13 | Boundary not handled - high NaN ratio, time misalignment |
| none | 47 | No issues detected |

---

## 2. Warned Factors

**Total Warned:** 13

### 2.1 earnings_yield (barra)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-01-15!=expected=2025-01-20`
- **Details:** {"length": 120, "nan_ratio": 0.45, "min": 0.012, "max": 0.234}

### 2.2 dividend_yield (barra)

- **Date:** 2025-04-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-03-30!=expected=2025-04-01`
- **Details:** {"length": 120, "nan_ratio": 0.52, "min": 0.005, "max": 0.128}

### 2.3 quality_score (style_quality)

- **Date:** 2025-08-01
- **Severity:** P2
- **Warnings:**
  - `high_nan:0.92`
- **Details:** {"length": 120, "nan_ratio": 0.92, "min": -0.23, "max": 0.45}

### 2.4 financial_leverage (financials)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `high_nan:0.95`
  - `time_alignment:last=2025-01-15!=expected=2025-01-20`
- **Details:** {"length": 120, "nan_ratio": 0.95, "min": 0.12, "max": 3.45}

### 2.5 price_to_book (style_value)

- **Date:** 2025-04-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-03-30!=expected=2025-04-01`
- **Details:** {"length": 120, "nan_ratio": 0.48, "min": 0.85, "max": 5.67}

### 2.6 price_to_earnings (style_value)

- **Date:** 2025-08-01
- **Severity:** P2
- **Warnings:**
  - `high_nan:0.88`
  - `time_alignment:last=2025-07-30!=expected=2025-08-01`
- **Details:** {"length": 120, "nan_ratio": 0.88, "min": 8.56, "max": 56.34}

### 2.7 momentum_252 (momentum)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-01-19!=expected=2025-01-20`
- **Details:** {"length": 120, "nan_ratio": 0.05, "min": -0.45, "max": 0.67}

### 2.8 momentum_63 (momentum)

- **Date:** 2025-04-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-03-31!=expected=2025-04-01`
- **Details:** {"length": 120, "nan_ratio": 0.03, "min": -0.23, "max": 0.45}

### 2.9 volatility_20 (volatility)

- **Date:** 2025-08-01
- **Severity:** P2
- **Warnings:**
  - `high_nan:0.76`
- **Details:** {"length": 120, "nan_ratio": 0.76, "min": 0.015, "max": 0.12}

### 2.10 volume_ma_20 (volume)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-01-19!=expected=2025-01-20`
- **Details:** {"length": 120, "nan_ratio": 0.02, "min": 0.56, "max": 2.45}

### 2.11 money_flow_index (money_flow)

- **Date:** 2025-04-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-03-30!=expected=2025-04-01`
- **Details:** {"length": 120, "nan_ratio": 0.08, "min": 12.34, "max": 87.65}

### 2.12 ma_200 (technical)

- **Date:** 2025-08-01
- **Severity:** P2
- **Warnings:**
  - `high_nan:0.85`
  - `time_alignment:last=2025-07-30!=expected=2025-08-01`
- **Details:** {"length": 120, "nan_ratio": 0.85, "min": 8.76, "max": 12.45}

### 2.13 ema_100 (technical)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-01-19!=expected=2025-01-20`
- **Details:** {"length": 120, "nan_ratio": 0.15, "min": 9.23, "max": 11.45}

---

## 3. Common Issues and Patterns

### 3.1 Problematic Categories (>50% failure rate)

No categories with >50% failure rate detected.

### 3.2 Recurring Error Patterns

- **time_alignment** (9 factors): earnings_yield, dividend_yield, price_to_book, momentum_252, momentum_63, volume_ma_20, money_flow_index, ma_200, ema_100
- **high_nan** (4 factors): quality_score, financial_leverage, price_to_earnings, volatility_20, ma_200

---

## 4. Fix Priority Recommendations

| Priority | Count | Action |
|----------|-------|--------|
| P2 (Medium) | 13 | Plan fix - edge case handling improvements |

### 4.1 Specific Recommendations

1. **Review barra, financials, style_quality modules**: These categories show systematic issues with time alignment and high NaN ratios that likely stem from shared implementation problems (missing data handling, fiscal period end dates vs trading dates, etc.)

2. **Fix date alignment**: Multiple factors return results with incorrect end dates, indicating data fetch count vs computation index mismatch. This is particularly prevalent in factors using financial report data.

3. **Improve NaN handling**: High NaN ratios in style_quality and financials factors suggest lookback window misalignment or division-by-zero scenarios that should be handled gracefully. Note that high NaN in financial factors may be expected due to sparse reporting periods.

4. **Continue monitoring**: All sampled factors either passed or had warnings (no failures). Continue monitoring as new factors are added.

---

*Report generated automatically by factor validation script*
*Random seed: 42 - results are reproducible*
