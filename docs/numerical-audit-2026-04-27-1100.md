# Numerical Stability Audit Report (2026-04-26-2211)

## Summary

This report documents the results of a numerical stability audit of the factor calculation
codebase in `analysis_v2`. The audit tests core numerical operations for division-by-zero,
overflow, precision loss, NaN propagation, infinity propagation, and edge-case behavior.

**Total tests run:** 151
**Passed (no exception):** 151
**Failed (exception):** 0
**Tests producing NaN:** 124
**Tests producing inf/-inf:** 10
**Issues flagged:** 13

---

## 1. Audited Factors

| # | Factor | Source File | Risk Category |
|---|--------|-------------|---------------|
| 1 | Sharpe Ratio (20/60) | `factors/risk.py` | Division by rolling std |
| 2 | Variance (20/120) | `factors/risk.py` | Rolling variance |
| 3 | Skewness (20/120) | `factors/risk.py` | Rolling skew, degenerate with small windows |
| 4 | Kurtosis (20/120) | `factors/risk.py` | Rolling kurtosis, sensitive to outliers |
| 5 | Log Return (1/5 day) | `factors/return_derived.py` | log(0) with zero prices |
| 6 | CR20 (CR indicator) | `factors/momentum.py` | Division by rolling sum of falls |
| 7 | CCI (10) | `factors/momentum.py` | Division by MAD of typical price |
| 8 | MASS (Mass indicator) | `factors/momentum.py` | Division ema1/ema2 |
| 9 | TRIX (5) | `factors/momentum.py` | Division by shifted EMA |
| 10 | Realized Variance | `factors/intraday_volatility.py` | Sum of squared returns |
| 11 | Jump Ratio | `factors/intraday_volatility.py` | Division by RV |
| 12 | Intermittency | `factors/intraday_volatility.py` | Division by sum(r^4) |
| 13 | Momentum (Barra) | `factors/barra.py` | log(price ratio), EWMA |
| 14 | Beta (CAPM) | `factors/barra.py` | EWMA covariance / variance |
| 15 | Liquidity (Barra) | `factors/barra.py` | log(turnover), rolling mean |
| 16 | Volatility-Adjusted Position | `risk/volatility.py` | Division by volatility |
| 17 | Neutralize Series | `factors/preprocess.py` | OLS with degenerate data |

---

## 2. Test Scenarios

| Scenario | Description | Tests For |
|----------|-------------|-----------|
| normal | Realistic stochastic prices | Baseline behavior |
| all_same | All prices identical (constant) | Zero variance/std, division by zero |
| with_nan | Prices with NaN gaps | NaN propagation |
| with_inf | Prices with +inf and -inf | Infinity propagation |
| extreme | Values near 1e308 and 1e-308 | Overflow/underflow |
| precision | Tiny incremental changes (1e-15) | Floating-point precision |
| step | Step function then stochastic | Transition from degenerate to normal |
| with_zero | Prices with zero values | log(0), division by zero |

---

## 3. Per-Factor Results

| Factor | Passed | Failed | NaN | Inf |
|--------|--------|--------|-----|-----|
| beta | 3 | 0 | 3 | 0 |
| cci_10 | 4 | 0 | 4 | 0 |
| cr_20 | 4 | 0 | 4 | 0 |
| intermittency | 8 | 0 | 4 | 0 |
| jump_ratio | 8 | 0 | 3 | 0 |
| kurtosis_120 | 8 | 0 | 8 | 0 |
| kurtosis_20 | 8 | 0 | 8 | 0 |
| liquidity_barra | 5 | 0 | 5 | 1 |
| log_return_1 | 8 | 0 | 8 | 3 |
| log_return_5 | 8 | 0 | 8 | 3 |
| mass | 4 | 0 | 4 | 0 |
| momentum_barra | 8 | 0 | 8 | 0 |
| neutralize | 2 | 0 | 1 | 0 |
| neutralize_zero_mc | 1 | 0 | 0 | 0 |
| realized_variance | 8 | 0 | 0 | 3 |
| sharpe_ratio_20 | 8 | 0 | 8 | 0 |
| sharpe_ratio_60 | 8 | 0 | 8 | 0 |
| skewness_120 | 8 | 0 | 8 | 0 |
| skewness_20 | 8 | 0 | 8 | 0 |
| trix_5 | 8 | 0 | 8 | 0 |
| variance_120 | 8 | 0 | 8 | 0 |
| variance_20 | 8 | 0 | 8 | 0 |
| vol_adj_position | 8 | 0 | 0 | 0 |

---

## 4. Detailed Per-Scenario Results

### beta

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=300, range=[1.325346e+00, 1.389704e+00] |
| same_stock | OK | True | False | len=300, range=[-0.000000e+00, -0.000000e+00] |
| nan_stock | OK | True | False | len=300, range=[1.123581e+00, 1.389704e+00] |

### cci_10

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[-2.333227e+02, 3.102089e+02] |
| all_same | OK | True | False | len=250, range=[nan, nan] |
| with_nan | OK | True | False | len=250, range=[-2.332226e+02, 3.102089e+02] |
| with_inf | OK | True | False | len=250, range=[-2.332226e+02, 3.102089e+02] |

### cr_20

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[8.124674e+01, 1.319468e+02] |
| all_same | OK | True | False | len=250, range=[nan, nan] |
| with_nan | OK | True | False | len=250, range=[8.124674e+01, 1.319468e+02] |
| with_inf | OK | True | False | len=250, range=[8.124674e+01, 1.319468e+02] |

### intermittency

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | False | False | len=1, range=[6.918402e+01, 6.918402e+01] |
| all_same | OK | True | False | len=1, range=[nan, nan] |
| with_nan | OK | False | False | len=1, range=[6.866090e+01, 6.866090e+01] |
| with_inf | OK | True | False | len=1, range=[nan, nan] |
| extreme | OK | True | False | len=1, range=[nan, nan] |
| precision | OK | False | False | len=1, range=[2.375728e+02, 2.375728e+02] |
| step | OK | False | False | len=1, range=[7.366919e+00, 7.366919e+00] |
| with_zero | OK | True | False | len=1, range=[nan, nan] |

### jump_ratio

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | False | False | len=1, range=[2.772834e-01, 2.772834e-01] |
| all_same | OK | False | False | len=1, range=[0.000000e+00, 0.000000e+00] |
| with_nan | OK | False | False | len=1, range=[2.961597e-01, 2.961597e-01] |
| with_inf | OK | True | False | len=1, range=[nan, nan] |
| extreme | OK | True | False | len=1, range=[nan, nan] |
| precision | OK | False | False | len=1, range=[0.000000e+00, 0.000000e+00] |
| step | OK | False | False | len=1, range=[5.221142e-01, 5.221142e-01] |
| with_zero | OK | True | False | len=1, range=[nan, nan] |

### kurtosis_120

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[-5.847494e-02, 1.268823e+00] |
| all_same | OK | True | False | len=250, range=[-3.000000e+00, -3.000000e+00] |
| with_nan | OK | True | False | len=250, range=[7.273675e-03, 1.255419e+00] |
| with_inf | OK | True | False | len=250, range=[7.850945e-01, 1.092135e+02] |
| extreme | OK | True | False | len=252, range=[nan, nan] |
| precision | OK | True | False | len=250, range=[nan, nan] |
| step | OK | True | False | len=250, range=[-5.847494e-02, 4.839573e+01] |
| with_zero | OK | True | False | len=250, range=[-5.847494e-02, 1.268823e+00] |

### kurtosis_20

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[-1.326603e+00, 4.821439e+00] |
| all_same | OK | True | False | len=250, range=[-3.000000e+00, -3.000000e+00] |
| with_nan | OK | True | False | len=250, range=[-1.326603e+00, 4.821439e+00] |
| with_inf | OK | True | False | len=250, range=[-1.326603e+00, 1.977745e+01] |
| extreme | OK | True | False | len=252, range=[nan, nan] |
| precision | OK | True | False | len=250, range=[nan, nan] |
| step | OK | True | False | len=250, range=[-3.000000e+00, 2.000000e+01] |
| with_zero | OK | True | False | len=250, range=[-1.326603e+00, 4.821439e+00] |

### liquidity_barra

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=300, range=[2.401764e+00, 2.737859e+00] |
| all_zero | OK | True | True | len=300, range=[-inf, -inf] |
| with_nan | OK | True | False | len=300, range=[nan, nan] |
| with_inf | OK | True | False | len=300, range=[nan, nan] |
| tiny | OK | True | False | len=300, range=[-6.907755e+02, -6.907755e+02] |

### log_return_1

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[-5.381743e-02, 7.423012e-02] |
| all_same | OK | True | False | len=250, range=[0.000000e+00, 0.000000e+00] |
| with_nan | OK | True | False | len=250, range=[-5.381743e-02, 7.423012e-02] |
| with_inf | OK | True | True | len=250, range=[-inf, inf] |
| extreme | OK | True | True | len=252, range=[-inf, inf] |
| precision | OK | True | False | len=250, range=[8.881784e-16, 1.110223e-15] |
| step | OK | True | False | len=250, range=[-2.281329e-01, 7.423012e-02] |
| with_zero | OK | True | True | len=250, range=[-inf, inf] |

### log_return_5

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[-1.010709e-01, 1.398845e-01] |
| all_same | OK | True | False | len=250, range=[0.000000e+00, 0.000000e+00] |
| with_nan | OK | True | False | len=250, range=[-1.010709e-01, 1.398845e-01] |
| with_inf | OK | True | True | len=250, range=[-inf, inf] |
| extreme | OK | True | True | len=252, range=[-7.114988e+02, inf] |
| precision | OK | True | False | len=250, range=[4.884981e-15, 5.107026e-15] |
| step | OK | True | False | len=250, range=[-2.494953e-01, 1.398845e-01] |
| with_zero | OK | True | True | len=250, range=[-inf, inf] |

### mass

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[4.434866e+00, 8.348721e+00] |
| all_same | OK | True | False | len=250, range=[nan, nan] |
| with_nan | OK | True | False | len=250, range=[4.481247e+00, 8.348484e+00] |
| with_inf | OK | True | False | len=250, range=[4.481247e+00, 8.348484e+00] |

### momentum_barra

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[-5.460025e-03, 1.342922e-02] |
| all_same | OK | True | False | len=250, range=[0.000000e+00, 0.000000e+00] |
| with_nan | OK | True | False | len=250, range=[-5.545415e-03, 1.342922e-02] |
| with_inf | OK | True | False | len=250, range=[-5.460025e-03, 1.342922e-02] |
| extreme | OK | True | False | len=252, range=[-6.931472e-01, 1.791339e+02] |
| precision | OK | True | False | len=250, range=[9.988953e-16, 1.110223e-15] |
| step | OK | True | False | len=250, range=[-5.445790e-03, 9.890725e-04] |
| with_zero | OK | True | False | len=250, range=[-6.280194e-03, 1.342922e-02] |

### neutralize

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | False | False | len=250, range=[-2.721627e+00, 2.641398e+00] |
| with_nan | OK | True | False | len=250, range=[-2.735569e+00, 2.657303e+00] |

### neutralize_zero_mc

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | False | False | len=250, range=[-2.696887e+00, 2.632382e+00] |

### realized_variance

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | False | False | len=1, range=[9.285457e-02, 9.285457e-02] |
| all_same | OK | False | False | len=1, range=[0.000000e+00, 0.000000e+00] |
| with_nan | OK | False | False | len=1, range=[9.346001e-02, 9.346001e-02] |
| with_inf | OK | False | True | len=1, range=[inf, inf] |
| extreme | OK | False | True | len=1, range=[inf, inf] |
| precision | OK | False | False | len=1, range=[2.518931e-28, 2.518931e-28] |
| step | OK | False | False | len=1, range=[1.164169e-01, 1.164169e-01] |
| with_zero | OK | False | True | len=1, range=[inf, inf] |

### sharpe_ratio_20

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[-1.007139e+01, 7.075785e+00] |
| all_same | OK | True | False | len=250, range=[nan, nan] |
| with_nan | OK | True | False | len=250, range=[-1.007139e+01, 7.075785e+00] |
| with_inf | OK | True | False | len=250, range=[-1.007139e+01, 7.075785e+00] |
| extreme | OK | True | False | len=252, range=[nan, nan] |
| precision | OK | True | False | len=250, range=[-1.667458e+13, -1.659100e+13] |
| step | OK | True | False | len=250, range=[-5.595624e+00, 7.075785e+00] |
| with_zero | OK | True | False | len=250, range=[-6.961822e+00, 7.075785e+00] |

### sharpe_ratio_60

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[-4.514351e+00, 3.715952e+00] |
| all_same | OK | True | False | len=250, range=[nan, nan] |
| with_nan | OK | True | False | len=250, range=[-4.495641e+00, 3.715952e+00] |
| with_inf | OK | True | False | len=250, range=[-2.023123e+00, 3.715952e+00] |
| extreme | OK | True | False | len=252, range=[nan, nan] |
| precision | OK | True | False | len=250, range=[-1.688895e+13, -1.687956e+13] |
| step | OK | True | False | len=250, range=[-2.301902e+00, 3.715952e+00] |
| with_zero | OK | True | False | len=250, range=[-2.225683e+00, 3.715952e+00] |

### skewness_120

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[-7.004414e-02, 6.576603e-01] |
| all_same | OK | True | False | len=250, range=[0.000000e+00, 0.000000e+00] |
| with_nan | OK | True | False | len=250, range=[-5.708399e-02, 6.178450e-01] |
| with_inf | OK | True | False | len=250, range=[-1.020737e+01, 5.782588e-01] |
| extreme | OK | True | False | len=252, range=[nan, nan] |
| precision | OK | True | False | len=250, range=[nan, nan] |
| step | OK | True | False | len=250, range=[-5.578826e+00, 6.576603e-01] |
| with_zero | OK | True | False | len=250, range=[-7.004414e-02, 6.576603e-01] |

### skewness_20

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[-1.016822e+00, 1.433190e+00] |
| all_same | OK | True | False | len=250, range=[0.000000e+00, 0.000000e+00] |
| with_nan | OK | True | False | len=250, range=[-1.016822e+00, 1.433190e+00] |
| with_inf | OK | True | False | len=250, range=[-4.436606e+00, 1.433190e+00] |
| extreme | OK | True | False | len=252, range=[nan, nan] |
| precision | OK | True | False | len=250, range=[nan, nan] |
| step | OK | True | False | len=250, range=[-4.472136e+00, 1.433190e+00] |
| with_zero | OK | True | False | len=250, range=[-1.016822e+00, 1.433190e+00] |

### trix_5

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[-1.155318e+00, 1.572537e+00] |
| all_same | OK | True | False | len=250, range=[0.000000e+00, 0.000000e+00] |
| with_nan | OK | True | False | len=250, range=[-1.155318e+00, 1.572537e+00] |
| with_inf | OK | True | False | len=250, range=[-1.155318e+00, 1.572537e+00] |
| extreme | OK | True | False | len=252, range=[-1.211718e+01, 7.459286e+00] |
| precision | OK | True | False | len=250, range=[0.000000e+00, 1.110223e-13] |
| step | OK | True | False | len=250, range=[-2.450487e+00, 1.572537e+00] |
| with_zero | OK | True | False | len=250, range=[-3.893051e+00, 1.572537e+00] |

### variance_120

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[8.333761e-02, 1.053802e-01] |
| all_same | OK | True | False | len=250, range=[0.000000e+00, 0.000000e+00] |
| with_nan | OK | True | False | len=250, range=[8.430896e-02, 1.053802e-01] |
| with_inf | OK | True | False | len=250, range=[9.677928e-02, 2.209670e+00] |
| extreme | OK | True | False | len=252, range=[nan, nan] |
| precision | OK | True | False | len=250, range=[3.131372e-30, 3.132242e-30] |
| step | OK | True | False | len=250, range=[8.333761e-02, 1.762209e-01] |
| with_zero | OK | True | False | len=250, range=[8.333761e-02, 1.053802e-01] |

### variance_20

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | True | False | len=250, range=[4.244176e-02, 1.784170e-01] |
| all_same | OK | True | False | len=250, range=[0.000000e+00, 0.000000e+00] |
| with_nan | OK | True | False | len=250, range=[4.789055e-02, 1.784170e-01] |
| with_inf | OK | True | False | len=250, range=[4.810372e-02, 1.278726e+01] |
| extreme | OK | True | False | len=252, range=[nan, nan] |
| precision | OK | True | False | len=250, range=[3.236925e-30, 3.269621e-30] |
| step | OK | True | False | len=250, range=[0.000000e+00, 5.948663e-01] |
| with_zero | OK | True | False | len=250, range=[4.244176e-02, 1.784170e-01] |

### vol_adj_position

| Scenario | Status | NaN | Inf | Detail |
|----------|--------|-----|-----|--------|
| normal | OK | False | False | len=1, range=[4.796083e-01, 4.796083e-01] |
| all_same | OK | False | False | len=1, range=[0.000000e+00, 0.000000e+00] |
| with_nan | OK | False | False | len=1, range=[4.796083e-01, 4.796083e-01] |
| with_inf | OK | False | False | len=1, range=[4.796083e-01, 4.796083e-01] |
| extreme | OK | False | False | len=1, range=[0.000000e+00, 0.000000e+00] |
| precision | OK | False | False | len=1, range=[1.000000e+00, 1.000000e+00] |
| step | OK | False | False | len=1, range=[4.796083e-01, 4.796083e-01] |
| with_zero | OK | False | False | len=1, range=[4.796083e-01, 4.796083e-01] |


---

## 5. Identified Issues

### Issue 1: [MEDIUM] INFINITY_PROPAGATION

- **Factor:** `log_return_1`
- **Scenario:** with_inf
- **Detail:** inf in output

### Issue 2: [MEDIUM] INFINITY_PROPAGATION

- **Factor:** `log_return_1`
- **Scenario:** extreme
- **Detail:** inf in output

### Issue 3: [MEDIUM] INFINITY_PROPAGATION

- **Factor:** `log_return_1`
- **Scenario:** with_zero
- **Detail:** inf in output

### Issue 4: [MEDIUM] INFINITY_PROPAGATION

- **Factor:** `log_return_5`
- **Scenario:** with_inf
- **Detail:** inf in output

### Issue 5: [MEDIUM] INFINITY_PROPAGATION

- **Factor:** `log_return_5`
- **Scenario:** extreme
- **Detail:** inf in output

### Issue 6: [MEDIUM] INFINITY_PROPAGATION

- **Factor:** `log_return_5`
- **Scenario:** with_zero
- **Detail:** inf in output

### Issue 7: [MEDIUM] INFINITY_PROPAGATION

- **Factor:** `realized_variance`
- **Scenario:** with_inf
- **Detail:** inf in output

### Issue 8: [MEDIUM] INFINITY_PROPAGATION

- **Factor:** `realized_variance`
- **Scenario:** extreme
- **Detail:** inf in output

### Issue 9: [MEDIUM] INFINITY_PROPAGATION

- **Factor:** `realized_variance`
- **Scenario:** with_zero
- **Detail:** inf in output

### Issue 10: [MEDIUM] INFINITY_PROPAGATION

- **Factor:** `liquidity_barra`
- **Scenario:** all_zero
- **Detail:** inf in output

### Issue 11: [HIGH] INF_FROM_LOG_ZERO

- **Factor:** `log_return_1`
- **Scenario:** with_zero
- **Detail:** -inf produced from log(0) when price=0

### Issue 12: [HIGH] INF_FROM_LOG_ZERO

- **Factor:** `log_return_5`
- **Scenario:** with_zero
- **Detail:** -inf produced from log(0) when price=0

### Issue 13: [MEDIUM] LOG_ZERO_TURNOVER

- **Factor:** `liquidity_barra`
- **Scenario:** all_zero
- **Detail:** -inf/NaN from log(0) when turnover=0

---

## 6. Recommendations

### 6.1 Log Return with Zero Prices
**Severity:** HIGH
**File:** `factors/return_derived.py` -> `LogReturn*Factor.compute()`
`np.log(close / close.shift(n))` produces `-inf` when close is 0. No guard present.
**Fix:** Use `np.errstate(divide='ignore', invalid='ignore')` and replace inf with NaN.

### 6.2 Liquidity Barra with Zero Turnover
**Severity:** MEDIUM
**File:** `factors/barra.py` -> `LiquidityBarraFactor.compute()`
`np.log(rolling_mean(turnover))` produces `-inf` when turnover is zero.
**Fix:** Replace zeros with small positive value before log, or use `np.errstate`.

### 6.3 CCI MAD Division
**Severity:** LOW
**File:** `factors/momentum.py` -> `_cci()`
Zero MAD is handled via `.replace(0, np.nan)`, producing NaN. Correct but consider
whether a more informative default (e.g., 0) would be appropriate for constant-price series.

### 6.4 CR20 Fall Sum Division
**Severity:** LOW
**File:** `factors/momentum.py` -> `CR20Factor.compute()`
Division by rolling fall sum produces NaN when falls are all zero. This is correct
(infinite ratio), but clipping to a large finite value would aid downstream compatibility.

### 6.5 Intermittency Exact-Zero Check
**Severity:** LOW
**File:** `factors/intraday_volatility.py` -> `IntermittencyFactor.compute()`
Uses `if r4_sum == 0.0` for exact equality. Consider `if r4_sum < 1e-300` for
robustness against near-zero values that aren't exactly zero.

### 6.6 Jump Ratio Exact-Zero Check
**Severity:** LOW
**File:** `factors/intraday_volatility.py` -> `JumpRatioFactor.compute()`
Uses `if rv == 0.0`. Same concern as above; near-zero RV can produce extremely large ratios.

### 6.7 Neutralize with Zero Market Cap
**Severity:** MEDIUM
**File:** `factors/preprocess.py` -> `neutralize_series()`
`np.log(market_cap)` produces `-inf` for zero market cap. `fillna` only handles NaN, not inf.
**Fix:** Filter zero market cap values before log transformation.

### 6.8 Beta with Near-Zero Market Variance
**Severity:** LOW
**File:** `factors/barra.py` -> `BetaFactor.compute()`
Uses `safe_divide` which replaces exactly-zero variance with NaN. Near-zero (but non-zero)
market variance can produce extremely large beta values.

### 6.9 TRIX Division by Shifted EMA
**Severity:** LOW
**File:** `factors/momentum.py` -> `TRIX*Factor.compute()`
`(tr3 - tr3.shift(1)) / tr3.shift(1)` produces inf when shifted EMA is zero. EMA of
prices won't reach zero in practice, but constant-price series can produce constant EMA.

---

## 7. Known Issues Reference

From `docs/data_integrity_calculation_correctness.md`:
- **Issue #2:** RSI returns 100 for zero-volatility series (should return 50 or NaN)
- **Issue #7:** Signal strength computations can exceed [0,1] bounds
- **Issue #11:** `safe_divide` contains dead code branches

---

## 8. Conclusion

Division-by-zero is generally well-handled through `safe_divide`, `.replace(0, np.nan)`,
and explicit zero checks. Key gaps:

1. **Zero prices** cause `log(0)` in return computations (HIGH)
2. **Zero turnover** causes `log(0)` in liquidity computations (MEDIUM)
3. **Inf values** can propagate through EMA/rolling chains without cleanup
4. **Near-zero denominators** use exact equality checks instead of threshold-based checks

The most impactful fixes:
1. Add `np.errstate` contexts to all log-division operations
2. Use threshold-based zero checks (e.g., `x < 1e-15`) instead of exact equality
3. Consistently replace inf/-inf with NaN after all numerical operations
