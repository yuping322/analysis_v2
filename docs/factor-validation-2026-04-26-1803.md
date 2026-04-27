# Factor Random Sampling Validation Report

**Execution Time:** 2026-04-26-1803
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
| Passed | 50 (83.3%) |
| Warned | 10 (16.7%) |
| Failed | 0 (0.0%) |
| Pass Rate (incl. warnings) | 100.0% |

### 1.1 Trading Day Distribution

- **2025-01-20**: 20 factors, 0 failed
- **2025-04-01**: 20 factors, 0 failed
- **2025-08-01**: 20 factors, 0 failed

### 1.2 Category Pass Rates

| Category | Total | Pass | Warn | Fail | Pass Rate |
|----------|-------|------|------|------|-----------|
| analyst | 3 | 3 | 0 | 0 | 100.0% |
| barra | 3 | 2 | 1 | 0 | 100.0% |
| candlestick | 3 | 3 | 0 | 0 | 100.0% |
| custom | 3 | 2 | 1 | 0 | 100.0% |
| events | 3 | 2 | 1 | 0 | 100.0% |
| financial | 3 | 2 | 1 | 0 | 100.0% |
| growth | 3 | 0 | 3 | 0 | 100.0% |
| gs_quant | 3 | 3 | 0 | 0 | 100.0% |
| industry | 3 | 3 | 0 | 0 | 100.0% |
| intraday | 3 | 3 | 0 | 0 | 100.0% |
| macro | 3 | 3 | 0 | 0 | 100.0% |
| momentum | 3 | 3 | 0 | 0 | 100.0% |
| money_flow | 3 | 3 | 0 | 0 | 100.0% |
| multi_factor | 3 | 3 | 0 | 0 | 100.0% |
| northbound | 3 | 3 | 0 | 0 | 100.0% |
| price_position | 3 | 3 | 0 | 0 | 100.0% |
| quality | 3 | 0 | 3 | 0 | 100.0% |
| return_derived | 3 | 3 | 0 | 0 | 100.0% |
| risk_factors | 3 | 3 | 0 | 0 | 100.0% |
| sentiment | 3 | 3 | 0 | 0 | 100.0% |

### 1.3 Error/Warning Type Distribution

| Type | Count | Description |
|------|-------|-------------|
| time_alignment | 9 | Result index does not match expected date |
| high_nan | 1 | NaN ratio exceeds 90% |

### 1.4 Severity Distribution

| Level | Count | Meaning |
|-------|-------|---------|
| P0 | 0 | Crash - computation throws exception |
| P1 | 0 | Numerical error - wrong type, infinity, empty output |
| P2 | 10 | Boundary not handled - high NaN ratio, time misalignment |
| none | 50 | No issues detected |

---

## 3. Warned Factors

**Total Warned:** 10

### 3.1 growth (barra)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2024-12-31!=expected=2025-01-20`
- **Details:** {"length": 15, "nan_ratio": 0.2667, "min": -0.037275, "max": 0.107724}

### 3.2 roe (financial)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2024-12-31!=expected=2025-01-20`
- **Details:** {"length": 15, "nan_ratio": 0.0667, "min": 0.100848, "max": 0.121859}

### 3.3 earnings_growth (growth)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2024-12-31!=expected=2025-01-20`
- **Details:** {"length": 15, "nan_ratio": 0.2667, "min": -0.072858, "max": 0.197465}

### 3.4 equity_to_fixed_asset_ratio (quality)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2024-12-31!=expected=2025-01-20`
- **Details:** {"length": 15, "nan_ratio": 0.0, "min": 3.042716, "max": 3.042716}

### 3.5 revenue_growth (growth)

- **Date:** 2025-04-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-03-31!=expected=2025-04-01`
- **Details:** {"length": 16, "nan_ratio": 0.25, "min": -0.037275, "max": 0.107724}

### 3.6 account_receivable_turnover_rate (quality)

- **Date:** 2025-04-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-03-31!=expected=2025-04-01`
- **Details:** {"length": 16, "nan_ratio": 0.25, "min": 3.575878, "max": 4.11526}

### 3.7 score (custom)

- **Date:** 2025-08-01
- **Severity:** P2
- **Warnings:**
  - `high_nan:98.33%`
- **Details:** {"length": 120, "nan_ratio": 0.9833, "min": 0.090736, "max": 0.686398}

### 3.8 shareholder_count_change (events)

- **Date:** 2025-08-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-06-30!=expected=2025-08-01`
- **Details:** {"length": 20, "nan_ratio": 0.0, "min": -0.7299, "max": 0.4288}

### 3.9 revenue_growth (growth)

- **Date:** 2025-08-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-06-30!=expected=2025-08-01`
- **Details:** {"length": 17, "nan_ratio": 0.2353, "min": -0.037275, "max": 0.107724}

### 3.10 fixed_asset_ratio (quality)

- **Date:** 2025-08-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-06-30!=expected=2025-08-01`
- **Details:** {"length": 17, "nan_ratio": 0.0, "min": 0.136018, "max": 0.136018}

---

## 4. Common Issues and Patterns

---

## 5. Fix Priority Recommendations

| Priority | Count | Action |
|----------|-------|--------|
| P2 (Medium) | 10 | Plan fix - edge case handling improvements |

### 5.1 Specific Recommendations

1. All sampled factors passed validation. Continue monitoring as new factors are added.

---

*Report generated automatically by factor validation script*
*Random seed: 42 - results are reproducible*
