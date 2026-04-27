# Numerical Stability Audit Report

**Date:** 2026-04-26 11:11
**Branch:** numerical-audit-2026-04-26

---

## Executive Summary

- **Factors/Indicators Audited:** 20
- **Factors with Issues:** 19
- **Total Issues Found:** 74

---

## Issue Summary by Severity

| Severity | Count | Description |
|----------|-------|-------------|
| 严重 (Critical) | 0 | Unhandled exceptions or fatal errors |
| 警告 (Warning) | 74 | Numerical anomalies or unexpected behavior |
| 通过 (Pass) | 12 | No issues detected |

---

## Detailed Results by Factor

### rsi
**Module:** `indicators.indicators`
**Description:** RSI (Relative Strength Index)
**Issues Found:** 0/7

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_close (result) | PASS | normal | Values range: [14.530208, 100.000000] |
| constant_close (result) | PASS | normal | Values range: [100.000000, 100.000000] |
| precision_close (result) | PASS | normal | Values range: [0.000000, 100.000000] |
| nan_in_close (result) | PASS | normal | Values range: [15.959123, 100.000000] |
| inf_in_close (result) | PASS | normal | Values range: [15.254427, 100.000000] |
| extreme_large (result) | PASS | normal | Values range: [100.000000, 100.000000] |
| extreme_small (result) | PASS | normal | Values range: [100.000000, 100.000000] |

### kdj
**Module:** `indicators.indicators`
**Description:** KDJ (Stochastic Oscillator)
**Issues Found:** 12/12

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_ohlcv (result[0]) | WARNING | issue | NaN count: 8/100 |
| normal_ohlcv (result[1]) | WARNING | issue | NaN count: 8/100 |
| normal_ohlcv (result[2]) | WARNING | issue | NaN count: 8/100 |
| constant_prices (result[0]) | WARNING | issue | NaN count: 100/100 |
| constant_prices (result[1]) | WARNING | issue | NaN count: 100/100 |
| constant_prices (result[2]) | WARNING | issue | NaN count: 100/100 |
| zero_prices (result[0]) | WARNING | issue | NaN count: 100/100 |
| zero_prices (result[1]) | WARNING | issue | NaN count: 100/100 |
| zero_prices (result[2]) | WARNING | issue | NaN count: 100/100 |
| nan_in_prices (result[0]) | WARNING | issue | NaN count: 9/100 |
| nan_in_prices (result[1]) | WARNING | issue | NaN count: 9/100 |
| nan_in_prices (result[2]) | WARNING | issue | NaN count: 9/100 |

### wr
**Module:** `indicators.indicators`
**Description:** Williams %R
**Issues Found:** 3/3

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_ohlcv (result) | WARNING | issue | NaN count: 13/100 |
| constant_prices (result) | WARNING | issue | NaN count: 100/100 |
| zero_prices (result) | WARNING | issue | NaN count: 100/100 |

### cci
**Module:** `indicators.indicators`
**Description:** Commodity Channel Index
**Issues Found:** 3/3

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_ohlcv (result) | WARNING | issue | NaN count: 13/100 |
| constant_prices (result) | WARNING | issue | NaN count: 100/100 |
| zero_prices (result) | WARNING | issue | NaN count: 100/100 |

### mfi
**Module:** `indicators.indicators`
**Description:** Money Flow Index
**Issues Found:** 3/3

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_ohlcv (result) | WARNING | issue | NaN count: 13/100 |
| constant_prices (result) | WARNING | issue | NaN count: 100/100 |
| zero_volume (result) | WARNING | issue | NaN count: 100/100 |

### atr
**Module:** `indicators.indicators`
**Description:** Average True Range
**Issues Found:** 2/2

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_ohlcv (result) | WARNING | issue | NaN count: 13/100 |
| constant_prices (result) | WARNING | issue | NaN count: 13/100 |

### vwma
**Module:** `indicators.indicators`
**Description:** Volume Weighted Moving Average
**Issues Found:** 2/2

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal (result) | WARNING | issue | NaN count: 19/100 |
| zero_volume (result) | WARNING | issue | NaN count: 100/100 |

### bias
**Module:** `indicators.indicators`
**Description:** 乖离率 (Bias Ratio)
**Issues Found:** 3/3

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_close (result) | WARNING | issue | NaN count: 19/100 |
| constant_close (result) | WARNING | issue | NaN count: 19/100 |
| zero_price (result) | WARNING | issue | NaN count: 100/100 |

### roc
**Module:** `indicators.indicators`
**Description:** Rate of Change (ROC)
**Issues Found:** 3/3

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_close (result) | WARNING | issue | NaN count: 12/100 |
| zero_price (result) | WARNING | issue | NaN count: 100/100 |
| constant_close (result) | WARNING | issue | NaN count: 12/100 |

### adx
**Module:** `indicators.indicators`
**Description:** Average Directional Index
**Issues Found:** 7/9

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_ohlcv (result[0]) | WARNING | issue | NaN count: 14/100 |
| normal_ohlcv (result[1]) | PASS | normal | Values range: [0.000000, 23.480097] |
| normal_ohlcv (result[2]) | PASS | normal | Values range: [0.000000, 26.919863] |
| constant_prices (result[0]) | WARNING | issue | NaN count: 100/100 |
| constant_prices (result[1]) | WARNING | issue | NaN count: 100/100 |
| constant_prices (result[2]) | WARNING | issue | NaN count: 100/100 |
| zero_prices (result[0]) | WARNING | issue | NaN count: 100/100 |
| zero_prices (result[1]) | WARNING | issue | NaN count: 100/100 |
| zero_prices (result[2]) | WARNING | issue | NaN count: 100/100 |

### parkinson_vol_20
**Module:** `factors.volatility_extended`
**Description:** Parkinson Volatility (log of high/low ratio)
**Issues Found:** 3/3

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_ohlcv (result) | WARNING | issue | NaN count: 19/100 |
| high_equals_low (result) | WARNING | issue | NaN count: 19/100 |
| zero_low (result) | WARNING | issue | NaN count: 100/100 |

### garman_klass_vol_20
**Module:** `factors.volatility_extended`
**Description:** Garman-Klass Volatility (log of OHLC)
**Issues Found:** 3/3

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_ohlcv (result) | WARNING | issue | NaN count: 19/100 |
| zero_open (result) | WARNING | issue | NaN count: 100/100 |
| close_equals_open (result) | WARNING | issue | NaN count: 19/100 |

### downside_risk
**Module:** `factors.volatility_extended`
**Description:** Downside Risk (std of negative returns only)
**Issues Found:** 3/3

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_close (result) | WARNING | issue | NaN count: 20/100 |
| always_up (result) | WARNING | issue | NaN count: 100/100 |
| constant_price (result) | WARNING | issue | NaN count: 100/100 |

### percentile_20
**Module:** `factors.price_position`
**Description:** Price Percentile in rolling window
**Issues Found:** 4/4

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_close (result) | WARNING | issue | NaN count: 19/100 |
| constant_close (result) | WARNING | issue | NaN count: 19/100 |
| precision_close (result) | WARNING | issue | NaN count: 19/100 |
| nan_in_close (result) | WARNING | issue | NaN count: 80/100 |

### max_drawdown_20
**Module:** `factors.price_position`
**Description:** Maximum Drawdown over rolling window
**Issues Found:** 3/3

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_close (result) | WARNING | issue | NaN count: 19/100 |
| zero_price (result) | WARNING | issue | NaN count: 100/100 |
| constant_close (result) | WARNING | issue | NaN count: 19/100 |

### efficiency_ratio_20
**Module:** `factors.trend_efficiency`
**Description:** Efficiency Ratio (Kaufman's ER)
**Issues Found:** 3/3

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_close (result) | WARNING | issue | NaN count: 20/100 |
| constant_close (result) | WARNING | issue | NaN count: 20/100 |
| precision_close (result) | WARNING | issue | NaN count: 20/100 |

### safe_divide
**Module:** `core.utils`
**Description:** Safe division utility function
**Issues Found:** 4/5

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_division (result) | PASS | normal | Values range: [1.000000, 1.000000] |
| div_by_zero (result) | WARNING | issue | NaN count: 3/5; Unexpectedly large max: 1.00e+308 |
| div_by_near_zero (result) | WARNING | issue | NaN count: 1/5; Unexpectedly large max: 1.00e+308 |
| inf_numerator (result) | WARNING | issue | NaN count: 3/3 |
| nan_inputs (result) | WARNING | issue | NaN count: 3/3 |

### obv
**Module:** `indicators.indicators`
**Description:** On-Balance Volume
**Issues Found:** 1/3

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal (result) | PASS | normal | Values range: [-2362023.542121, 2971832.431117] |
| constant_close (result) | PASS | normal | Values range: [384540.118847, 384540.118847] |
| nan_close (result) | WARNING | issue | NaN count: 7/100 |

### volatility_20
**Module:** `indicators.indicators`
**Description:** Standard Volatility (annualized)
**Issues Found:** 3/3

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_close (result) | WARNING | issue | NaN count: 20/100 |
| constant_close (result) | WARNING | issue | NaN count: 20/100 |
| zero_price (result) | WARNING | issue | NaN count: 100/100 |

### boll
**Module:** `indicators.indicators`
**Description:** Bollinger Bands
**Issues Found:** 9/9

| Test Case | Status | Output Type | Details |
|-----------|--------|-------------|---------|
| normal_close (result[0]) | WARNING | issue | NaN count: 19/100 |
| normal_close (result[1]) | WARNING | issue | NaN count: 19/100 |
| normal_close (result[2]) | WARNING | issue | NaN count: 19/100 |
| constant_close (result[0]) | WARNING | issue | NaN count: 19/100 |
| constant_close (result[1]) | WARNING | issue | NaN count: 19/100 |
| constant_close (result[2]) | WARNING | issue | NaN count: 19/100 |
| zero_price (result[0]) | WARNING | issue | NaN count: 19/100 |
| zero_price (result[1]) | WARNING | issue | NaN count: 19/100 |
| zero_price (result[2]) | WARNING | issue | NaN count: 19/100 |

---

## Issues and Recommendations

### Issue 1: kdj

**Module:** `indicators.indicators`
**Description:** KDJ (Stochastic Oscillator)

- **normal_ohlcv (result[0])** (WARNING): NaN count: 8/100
- **normal_ohlcv (result[1])** (WARNING): NaN count: 8/100
- **normal_ohlcv (result[2])** (WARNING): NaN count: 8/100
- **constant_prices (result[0])** (WARNING): NaN count: 100/100
- **constant_prices (result[1])** (WARNING): NaN count: 100/100
- **constant_prices (result[2])** (WARNING): NaN count: 100/100
- **zero_prices (result[0])** (WARNING): NaN count: 100/100
- **zero_prices (result[1])** (WARNING): NaN count: 100/100
- **zero_prices (result[2])** (WARNING): NaN count: 100/100
- **nan_in_prices (result[0])** (WARNING): NaN count: 9/100
- **nan_in_prices (result[1])** (WARNING): NaN count: 9/100
- **nan_in_prices (result[2])** (WARNING): NaN count: 9/100

### Issue 2: wr

**Module:** `indicators.indicators`
**Description:** Williams %R

- **normal_ohlcv (result)** (WARNING): NaN count: 13/100
- **constant_prices (result)** (WARNING): NaN count: 100/100
- **zero_prices (result)** (WARNING): NaN count: 100/100

### Issue 3: cci

**Module:** `indicators.indicators`
**Description:** Commodity Channel Index

- **normal_ohlcv (result)** (WARNING): NaN count: 13/100
- **constant_prices (result)** (WARNING): NaN count: 100/100
- **zero_prices (result)** (WARNING): NaN count: 100/100

### Issue 4: mfi

**Module:** `indicators.indicators`
**Description:** Money Flow Index

- **normal_ohlcv (result)** (WARNING): NaN count: 13/100
- **constant_prices (result)** (WARNING): NaN count: 100/100
- **zero_volume (result)** (WARNING): NaN count: 100/100

### Issue 5: atr

**Module:** `indicators.indicators`
**Description:** Average True Range

- **normal_ohlcv (result)** (WARNING): NaN count: 13/100
- **constant_prices (result)** (WARNING): NaN count: 13/100

### Issue 6: vwma

**Module:** `indicators.indicators`
**Description:** Volume Weighted Moving Average

- **normal (result)** (WARNING): NaN count: 19/100
- **zero_volume (result)** (WARNING): NaN count: 100/100

### Issue 7: bias

**Module:** `indicators.indicators`
**Description:** 乖离率 (Bias Ratio)

- **normal_close (result)** (WARNING): NaN count: 19/100
- **constant_close (result)** (WARNING): NaN count: 19/100
- **zero_price (result)** (WARNING): NaN count: 100/100

### Issue 8: roc

**Module:** `indicators.indicators`
**Description:** Rate of Change (ROC)

- **normal_close (result)** (WARNING): NaN count: 12/100
- **zero_price (result)** (WARNING): NaN count: 100/100
- **constant_close (result)** (WARNING): NaN count: 12/100

### Issue 9: adx

**Module:** `indicators.indicators`
**Description:** Average Directional Index

- **normal_ohlcv (result[0])** (WARNING): NaN count: 14/100
- **constant_prices (result[0])** (WARNING): NaN count: 100/100
- **constant_prices (result[1])** (WARNING): NaN count: 100/100
- **constant_prices (result[2])** (WARNING): NaN count: 100/100
- **zero_prices (result[0])** (WARNING): NaN count: 100/100
- **zero_prices (result[1])** (WARNING): NaN count: 100/100
- **zero_prices (result[2])** (WARNING): NaN count: 100/100

### Issue 10: parkinson_vol_20

**Module:** `factors.volatility_extended`
**Description:** Parkinson Volatility (log of high/low ratio)

- **normal_ohlcv (result)** (WARNING): NaN count: 19/100
- **high_equals_low (result)** (WARNING): NaN count: 19/100
- **zero_low (result)** (WARNING): NaN count: 100/100

### Issue 11: garman_klass_vol_20

**Module:** `factors.volatility_extended`
**Description:** Garman-Klass Volatility (log of OHLC)

- **normal_ohlcv (result)** (WARNING): NaN count: 19/100
- **zero_open (result)** (WARNING): NaN count: 100/100
- **close_equals_open (result)** (WARNING): NaN count: 19/100

### Issue 12: downside_risk

**Module:** `factors.volatility_extended`
**Description:** Downside Risk (std of negative returns only)

- **normal_close (result)** (WARNING): NaN count: 20/100
- **always_up (result)** (WARNING): NaN count: 100/100
- **constant_price (result)** (WARNING): NaN count: 100/100

### Issue 13: percentile_20

**Module:** `factors.price_position`
**Description:** Price Percentile in rolling window

- **normal_close (result)** (WARNING): NaN count: 19/100
- **constant_close (result)** (WARNING): NaN count: 19/100
- **precision_close (result)** (WARNING): NaN count: 19/100
- **nan_in_close (result)** (WARNING): NaN count: 80/100

### Issue 14: max_drawdown_20

**Module:** `factors.price_position`
**Description:** Maximum Drawdown over rolling window

- **normal_close (result)** (WARNING): NaN count: 19/100
- **zero_price (result)** (WARNING): NaN count: 100/100
- **constant_close (result)** (WARNING): NaN count: 19/100

### Issue 15: efficiency_ratio_20

**Module:** `factors.trend_efficiency`
**Description:** Efficiency Ratio (Kaufman's ER)

- **normal_close (result)** (WARNING): NaN count: 20/100
- **constant_close (result)** (WARNING): NaN count: 20/100
- **precision_close (result)** (WARNING): NaN count: 20/100

### Issue 16: safe_divide

**Module:** `core.utils`
**Description:** Safe division utility function

- **div_by_zero (result)** (WARNING): NaN count: 3/5; Unexpectedly large max: 1.00e+308
- **div_by_near_zero (result)** (WARNING): NaN count: 1/5; Unexpectedly large max: 1.00e+308
- **inf_numerator (result)** (WARNING): NaN count: 3/3
- **nan_inputs (result)** (WARNING): NaN count: 3/3

### Issue 17: obv

**Module:** `indicators.indicators`
**Description:** On-Balance Volume

- **nan_close (result)** (WARNING): NaN count: 7/100

### Issue 18: volatility_20

**Module:** `indicators.indicators`
**Description:** Standard Volatility (annualized)

- **normal_close (result)** (WARNING): NaN count: 20/100
- **constant_close (result)** (WARNING): NaN count: 20/100
- **zero_price (result)** (WARNING): NaN count: 100/100

### Issue 19: boll

**Module:** `indicators.indicators`
**Description:** Bollinger Bands

- **normal_close (result[0])** (WARNING): NaN count: 19/100
- **normal_close (result[1])** (WARNING): NaN count: 19/100
- **normal_close (result[2])** (WARNING): NaN count: 19/100
- **constant_close (result[0])** (WARNING): NaN count: 19/100
- **constant_close (result[1])** (WARNING): NaN count: 19/100
- **constant_close (result[2])** (WARNING): NaN count: 19/100
- **zero_price (result[0])** (WARNING): NaN count: 19/100
- **zero_price (result[1])** (WARNING): NaN count: 19/100
- **zero_price (result[2])** (WARNING): NaN count: 19/100

---

## Per-Factor Recommendations

### 1. RSI — Zero Volularity Returns 100 (KNOWN ISSUE)

**Problem:** When a stock has zero volatility over the RSI window, `loss = 0` and `gain = 0`, producing `rs = 0/0 = NaN`. The code fills NaN with `100` via `fillna(100)`, which incorrectly maps zero-volatility to extreme overbought.

**Impact:** 停牌股、新股上市初期、交易量极低的股票会产生错误 RSI 值 (RSI=100). 下游因子和信号会错误地将这些股票排除或发出虚假卖出信号.

**Fix:** Return 50 (neutral) when both gain and loss are zero.

```python
with np.errstate(divide='ignore', invalid='ignore'):
    rs = gain / loss
    rs = rs.fillna(1.0)  # When both gain and loss are 0, RS=1 -> RSI=50
    rsi_value = 100 - (100 / (1 + rs))
    rsi_value = rsi_value.clip(0, 100)
```

### 2. KDJ — Division by Zero When High = Low

**Problem:** When `high_n == low_n` (e.g., constant prices,停牌), the denominator `(high_n - low_n)` is 0, producing `inf` or `NaN` in RSV calculation. This propagates through K, D, J values.

**Fix:** Add denominator protection.

```python
range_hl = (high_n - low_n).replace(0, np.nan)
rsv = (close - low_n) / range_hl * 100
```

### 3. WR — Same issue as KDJ (high - low = 0)

**Problem:** Division by `(high_n - low_n)` when all prices in window are equal.

**Fix:** Same as KDJ — add denominator protection.

### 4. CCI — Division by Zero Mean Deviation

**Problem:** When all typical prices in window are equal, `md = 0`, causing division by zero. Produces `inf` values.

**Fix:** Protect against zero mean deviation:

```python
md = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
md = md.replace(0, np.nan)
cci_value = (tp - ma_tp) / (0.015 * md)
```

### 5. MFI — Zero Negative Money Flow

**Problem:** When all typical prices are increasing (or constant), `negative_mf = 0`, causing `positive_mf / negative_mf = inf`. This produces MFI = 100 for all subsequent positions. Additionally, when `volume = 0`, the entire money flow is zero, leading to `0/0 = NaN`.

**Fix:** Add epsilon or handle edge cases:

```python
negative_mf_safe = negative_mf.replace(0, np.nan)
mfi_value = 100 - (100 / (1 + positive_mf / negative_mf_safe))
```

### 6. VWMA — Zero Volume Rolling Sum

**Problem:** When all volume in the rolling window is zero, the denominator is 0, producing NaN. This is not explicitly handled.

**Fix:** Add denominator protection:

```python
vol_sum = volume.rolling(window=window).sum()
vol_sum = vol_sum.replace(0, np.nan)
result = pv.rolling(window=window).sum() / vol_sum
```

### 7. BIAS — Division by Zero MA

**Problem:** When all prices are zero, `ma_window = 0`, causing `(close - ma_window) / ma_window` to produce `0/0 = NaN`. This is actually handled by pandas naturally (NaN propagation) but should be explicitly documented.

**Status:** Acceptable — NaN propagation is reasonable behavior.

### 8. ROC — Division by Zero Shifted Price

**Problem:** When `close.shift(window) = 0`, produces `inf`. No protection.

**Fix:**

```python
prev_close = close.shift(window).replace(0, np.nan)
result = (close - prev_close) / prev_close * 100
```

### 9. ADX — Multiple Division Points

**Problem:** ADX has multiple division points: `smoothed_plus_dm / smoothed_tr`, `smoothed_minus_dm / smoothed_tr`, and `abs(plus_di - minus_di) / (plus_di + minus_di)`. When all prices are constant or zero, `smoothed_tr = 0`, producing inf values.

**Fix:** Protect each division point or use `safe_divide`.

### 10. Parkinson Volatility — Adequately Handled

**Status:** The code handles `low = 0` with `hl_ratio.replace(0, np.nan)`. When `high = low`, `log(1) = 0` producing zero volatility, which is technically correct.

### 11. Garman-Klass Volatility — Adequately Handled

**Status:** The code handles `open = 0` with `co_ratio.replace(0, np.nan)`. However, `clip(lower=0)` before `sqrt` may mask negative GK values indicating data quality issues.

### 12. Downside Risk — Acceptable NaN Behavior

**Status:** When fewer than 2 negative returns exist in the window, NaN is returned. This is correct behavior.

### 13. Max Drawdown — Division by Zero Price

**Problem:** When price = 0, `cummax = 0`, and `(x - cummax) / cummax` produces `0/0 = NaN`. For constant prices, all values are 0.0 (no drawdown).

**Fix:** Protect against zero cummax:

```python
def _max_dd(x):
    cummax = np.maximum.accumulate(x)
    cummax_safe = np.where(cummax == 0, np.nan, cummax)
    dd = (x - cummax) / cummax_safe
    return dd.min()
```

### 14. Efficiency Ratio — Epsilon Dependency

**Problem:** Uses `1e-12` hardcoded epsilon. Acceptable but not ideal for all price scales.

**Status:** Acceptable. Consider using a relative epsilon.

### 15. safe_divide — Dead Code Branch

**Problem:** The third branch `isinstance(a, pd.Series) or isinstance(b, np.ndarray)` is dead code (second branch already captures ndarray cases). Also, when `b` is near-zero (1e-15, 1e-300), the division produces extremely large values (1e15, 1e300) that are technically finite but may cause downstream numerical issues.

**Fix:** Remove dead branch. Consider adding a minimum threshold for the denominator.

### 16. OBV — Hardcoded Initial Direction

**Problem:** `direction.iloc[0] = 1` hardcodes the first day direction as "up", biasing OBV by `volume[0]` for short analysis windows.

**Fix:** Set `direction.iloc[0] = 0` instead.

---

## Testing Methodology

Each factor/indicator was tested against the following scenarios:

1. **Normal data:** Realistic price/volume series with moderate fluctuations (seeded random walk)
2. **Constant values:** All input values identical (zero volatility/spread)
3. **Zero prices/volume:** All input values set to 0
4. **Extreme values:** Inputs set to 1e308 or 1e-308
5. **Precision edge:** Values differing by 1e-15 to test floating-point sensitivity
6. **NaN injection:** NaN values at multiple positions (0, 25, 50, 75) in input
7. **Inf injection:** +/- inf values in input
8. **Domain-specific edges:** Always-up prices for downside risk, zero volume for VWMA

Verification criteria:

- No unhandled exceptions
- NaN propagation is explicit and reasonable
- No unexpected inf/-inf values
- Precision loss within acceptable bounds (relative error < 1e-10)
- No silent data corruption