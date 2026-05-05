# Factor Random Sampling Validation Report

**Execution Time:** 2026-05-02-0202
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
| analyst | 3 | 3 | 0 | 0 | 100.0% |
| barra | 3 | 1 | 2 | 0 | 100.0% |
| candlestick | 3 | 3 | 0 | 0 | 100.0% |
| custom | 3 | 3 | 0 | 0 | 100.0% |
| events | 3 | 1 | 2 | 0 | 100.0% |
| financial | 3 | 0 | 3 | 0 | 100.0% |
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
| time_alignment | 13 | Result index does not match expected date |

### 1.4 Severity Distribution

| Level | Count | Meaning |
|-------|-------|---------|
| P0 | 0 | Crash - computation throws exception |
| P1 | 0 | Numerical error - wrong type, infinity, empty output |
| P2 | 13 | Boundary not handled - high NaN ratio, time misalignment |
| none | 47 | No issues detected |

---

## 3. Warned Factors

**Total Warned:** 13

### 3.1 earnings_yield (barra)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2024-12-31!=expected=2025-01-20`
- **Details:** {"length": 19, "nan_ratio": 0.0, "min": 0.043596, "max": 0.187496}

### 3.2 roe (financial)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2024-12-31!=expected=2025-01-20`
- **Details:** {"length": 50, "nan_ratio": 0.02, "min": 0.211427, "max": 0.251599}

### 3.3 earnings_growth (growth)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2024-12-31!=expected=2025-01-20`
- **Details:** {"length": 50, "nan_ratio": 0.08, "min": -0.093946, "max": 0.190109}

### 3.4 equity_to_fixed_asset_ratio (quality)

- **Date:** 2025-01-20
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2024-12-31!=expected=2025-01-20`
- **Details:** {"length": 50, "nan_ratio": 0.0, "min": 2.355842, "max": 2.355842}

### 3.5 earnings_yield (barra)

- **Date:** 2025-04-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-03-31!=expected=2025-04-01`
- **Details:** {"length": 20, "nan_ratio": 0.0, "min": 0.045785, "max": 0.236386}

### 3.6 shareholder_count_change (events)

- **Date:** 2025-04-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-03-31!=expected=2025-04-01`
- **Details:** {"length": 20, "nan_ratio": 0.0, "min": -0.7299, "max": 0.4288}

### 3.7 OperateNetIncome (financial)

- **Date:** 2025-04-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-03-31!=expected=2025-04-01`
- **Details:** {"length": 51, "nan_ratio": 0.0, "min": 26158810602.06, "max": 32848352900.99}

### 3.8 earnings_growth (growth)

- **Date:** 2025-04-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-03-31!=expected=2025-04-01`
- **Details:** {"length": 51, "nan_ratio": 0.0784, "min": -0.093946, "max": 0.190109}

### 3.9 net_operate_cash_flow_to_net_debt (quality)

- **Date:** 2025-04-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-03-31!=expected=2025-04-01`
- **Details:** {"length": 51, "nan_ratio": 0.0, "min": 0.668608, "max": 0.735043}

### 3.10 shareholder_count_change (events)

- **Date:** 2025-08-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-06-30!=expected=2025-08-01`
- **Details:** {"length": 20, "nan_ratio": 0.0, "min": -0.7299, "max": 0.4288}

### 3.11 roa_ttm (financial)

- **Date:** 2025-08-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-06-30!=expected=2025-08-01`
- **Details:** {"length": 52, "nan_ratio": 0.0769, "min": 0.456559, "max": 0.526197}

### 3.12 earnings_growth (growth)

- **Date:** 2025-08-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-06-30!=expected=2025-08-01`
- **Details:** {"length": 52, "nan_ratio": 0.0769, "min": -0.099684, "max": 0.190109}

### 3.13 ROAEBITTTM (quality)

- **Date:** 2025-08-01
- **Severity:** P2
- **Warnings:**
  - `time_alignment:last=2025-06-30!=expected=2025-08-01`
- **Details:** {"length": 52, "nan_ratio": 0.0769, "min": 0.146198, "max": 0.192351}

---

## 4. Common Issues and Patterns

---

## 5. Fix Priority Recommendations

| Priority | Count | Action |
|----------|-------|--------|
| P2 (Medium) | 13 | Plan fix - edge case handling improvements |

### 5.1 Specific Recommendations

1. All sampled factors passed validation. Continue monitoring as new factors are added.

---

*Report generated automatically by factor validation script*
*Random seed: 42 - results are reproducible*
