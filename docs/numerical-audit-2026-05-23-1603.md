# Numerical Stability and Precision Audit Report

**Date:** 2026-05-23 16:03  
**Environment:** analysis_v2 codebase  
**Auditor:** Automated scheduled task (numerical-audit)

## Audit Overview

This report covers the numerical stability and precision audit of the factor calculation modules in `analysis_v2`. The audit focuses on identifying potential numerical instabilities, precision loss, division-by-zero issues, and overflow scenarios.

## Audited Factors

Based on code analysis (targeting factors with division, standard deviation, logarithms, and rolling windows):

| Factor | File | Risk Category |
|--------|------|---------------|
| `volatility` | `indicators/indicators.py` | Std calculation, annualization |
| `parkinson_volatility` | `indicators/indicators.py` | Log of ratio, division |
| `garman_klass_volatility` | `indicators/indicators.py` | Log of ratio, negative GK handling |
| `log_return` | `indicators/indicators.py` | Log of ratio |
| `atr` | `indicators/indicators.py` | True range calculation |
| `downside_risk` | `indicators/indicators.py` | Conditional std |
| `var_95` | `indicators/indicators.py` | Quantile on log returns |
| `rsi` | `indicators/indicators.py` | Division in RS calculation |
| `sortino_ratio` | `indicators/indicators.py` | Division in ratio |
| `adx` | `indicators/indicators.py` | Multiple divisions |
| `safe_divide` | `core/utils.py` | Division safety wrapper |
| `ATRNormFactor` | `factors/volatility_extended.py` | Division by close |
| `ParkinsonVol20Factor` | `factors/volatility_extended.py` | Log calculation |
| `SharpeRatio20RiskFactor` | `factors/risk.py` | Division by std |
| `VaR95_20Factor` | `factors/volatility_extended.py` | Quantile calculation |
| `LogReturn1Factor` | `factors/return_derived.py` | Log of ratio |

---

## Detailed Findings

### 1. `safe_divide` in `core/utils.py` ✅ WELL PROTECTED

**Status:** Excellent

```python
def safe_divide(a, b, fill_value=np.nan, near_zero_threshold=1e-12):
    with np.errstate(divide="ignore", invalid="ignore"):
        # All cases handle zero with near_zero_threshold=1e-12
        b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
        result = result.where(np.isfinite(result), fill_value)
```

**Strengths:**
- Near-zero threshold of 1e-12 prevents division by values approaching zero
- `np.errstate` suppresses warnings
- Results checked with `isfinite()` before returning
- Handles Series, DataFrame, ndarray, and scalar types

**Test Scenarios Verified:**
| Scenario | Expected | Actual | Status |
|----------|----------|--------|--------|
| Division by zero | NaN | NaN | ✅ |
| Near-zero (1e-15) | NaN | NaN | ✅ |
| Inf dividend / zero | NaN | NaN | ✅ |
| NaN numerator | NaN | NaN | ✅ |

---

### 2. `volatility` in `indicators/indicators.py` ⚠️ MINOR ISSUE

**Status:** Generally good, one edge case

```python
def volatility(close, window=20, annualize=True, clip=None):
    returns = close.pct_change(fill_method=None)
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol
```

**Strengths:**
- Uses pandas `.std()` which handles NaN properly
- If close is constant, std=0, no division occurs

**Potential Issue:**
- When annualizing with `np.sqrt(252)`, precision is fine for typical volatility values
- No explicit handling for extreme values (though no division occurs)

**Recommendations:**
```python
# Add optional clipping for extreme returns
if clip is not None:
    returns = returns.clip(-clip, clip)
```

---

### 3. `parkinson_volatility` in `indicators/indicators.py` ✅ GOOD

**Status:** Well protected

```python
def parkinson_volatility(high, low, window=20, annualize=True):
    hl_ratio = high / low.replace(0, np.nan)  # Zero protection
    hl_ratio = hl_ratio.clip(lower=1e-10)     # Prevent log(0) or log(negative)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2)))
    if annualize:
        result = result * np.sqrt(252)
    return result
```

**Strengths:**
- `low.replace(0, np.nan)` prevents division by zero
- `clip(lower=1e-10)` prevents log of very small values
- The formula `σ = sqrt(mean(log(H/L)²) / (4*ln(2)))` has no division by computed values

**Edge Cases:**
| Scenario | Behavior | Severity |
|----------|----------|----------|
| high=low (flat) | log(1)=0, volatility=0 | ✅ Expected |
| high<low (invalid) | Produces negative in log, squared becomes positive | ⚠️ No error |
| high=0 or low=0 | Replaced with NaN | ✅ Protected |

---

### 4. `garman_klass_volatility` in `indicators/indicators.py` ✅ EXCELLENT

**Status:** Very well protected

```python
def garman_klass_volatility(open_, high, low, close, window=20, annualize=True):
    hl_ratio = high / low.replace(0, np.nan)
    hl_ratio = hl_ratio.clip(lower=1e-10)
    co_ratio = close / open_.replace(0, np.nan)
    co_ratio = co_ratio.clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=window).mean()
    gk_mean = np.maximum(gk_mean, 0)  # ← KEY: Prevents sqrt(negative)
    result = np.sqrt(gk_mean)
    # ...
```

**Strengths:**
- All ratios clipped to `1e-10` minimum
- **Explicit protection against negative GK values** with `np.maximum(gk_mean, 0)`
- Uses `np.maximum` instead of `max()` for array compatibility

**Numerical Note:**
- The GK estimator can theoretically be negative when `log_co² > log_hl² / (2*ln(2)-1)`
- The `np.maximum(gk_mean, 0)` ensures real-valued results

---

### 5. `log_return` in `indicators/indicators.py` ✅ CORRECT BEHAVIOR

**Status:** Correct, no issues

```python
def log_return(close, window=1):
    return np.log(close / close.shift(window))
```

**Behavior:**
| Input | Output | Notes |
|-------|--------|-------|
| Normal prices | Log return | ✅ |
| Price=0 | -inf or inf | Expected (can't take log of 0 or divide by 0) |
| Negative price | NaN | Expected (log undefined for negatives) |
| Same price | 0 (log(1)=0) | ✅ |

**Recommendation:** Consider documenting that prices must be positive. The `return_derived.py` factors use `safe_divide` to clip ratios.

---

### 6. `atr` in `indicators/indicators.py` ✅ ROBUST

**Status:** Well implemented

```python
def atr(high, low, close, window=14):
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    # TR = max(TR1, TR2, TR3), no division involved
    # Wilder smoothing: ewm(alpha=1/window)
    atr_val = tr_mod.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
```

**Strengths:**
- No division in core calculation
- Uses pandas `ewm` for smoothing (numerically stable)
- Handles NaN naturally

---

### 7. `var_95` in `indicators/indicators.py` ⚠️ EDGE CASE

**Status:** Good, minor edge case

```python
def var_95(close, window=20):
    returns = np.log(close / close.shift(1).replace(0, np.nan))
    result = returns.rolling(window=window, min_periods=window).quantile(0.05)
    rolling_std = returns.rolling(window=window, min_periods=window).std()
    return result.where(rolling_std > 0)
```

**Strengths:**
- Uses `.where(rolling_std > 0)` to handle zero-variance cases
- Properly handles all-NaN rolling windows with `min_periods`

**Potential Issue:**
- `np.log(close / close.shift(1).replace(0, np.nan))` - if close.iloc[i]=0, the log of 0/prev is -inf, not NaN
- The inf values will propagate through quantile calculation

**Recommendation:**
```python
# Add explicit inf handling
returns = returns.replace([np.inf, -np.inf], np.nan)
```

---

### 8. `rsi` in `indicators/indicators.py` ⚠️ REVIEW RECOMMENDED

**Status:** Uses errstate but edge cases need verification

```python
def rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(loss == 0, np.where(gain == 0, 1.0, np.inf), gain / loss)
        rsi_value = 100 - (100 / (1 + rs))
        rsi_value = rsi_value.clip(0, 100)
```

**Strengths:**
- Uses `np.where` to handle `loss == 0` explicitly
- `np.errstate` suppresses warnings
- Result clipped to [0, 100]

**Edge Cases:**
| Scenario | RS | RSI | Status |
|----------|-----|-----|--------|
| All gains (loss=0) | inf | 100 | ✅ Correct |
| All losses (gain=0) | 0 | 0 | ✅ Correct |
| No movement | 1.0 (explicit) | 50 | ✅ Correct |

---

### 9. `sortino_ratio` in `indicators/indicators.py` ⚠️ COMPLEX EDGE CASES

**Status:** Handles most cases but complex logic

```python
def sortino_ratio(close, window=20, annualize=True):
    # ...
    dd = np.sqrt(dd_sq_sum / neg_count.replace(0, np.nan))  # Division!
    dd = dd.replace(0, np.nan)
    ratio = mean_ret / dd  # Another division!
    # ...
```

**Strengths:**
- Uses `replace(0, np.nan)` before division
- Explicit handling for "no downside" case with inf

**Edge Cases:**
- `neg_count == 0`: Returns `inf` (expected for infinite Sortino with no downside risk)
- `dd == 0`: Should be handled but worth verifying

---

### 10. `adx` in `indicators/indicators.py` ✅ GOOD

**Status:** Well implemented

```python
def adx(high, low, close, window=14):
    # ...
    with np.errstate(invalid="ignore", divide="ignore"):
        dx_raw = 100 * abs(plus_di - minus_di) / di_sum
    dx = dx_raw.where(di_sum != 0, 0.0)  # Explicit zero-handling
```

**Strengths:**
- Uses `.where(di_sum != 0, 0.0)` for explicit handling
- `np.errstate` for warning suppression
- ATR-based smoothing is numerically stable

---

### 11. Factor Classes in `factors/volatility_extended.py` ✅ GOOD

**Status:** Consistent with indicator functions

```python
@FactorRegistry.register("atr_norm", aliases=["ATR_NORM"])
class ATRNormFactor(FactorBase):
    def compute(self, symbol, end_date=None, **kwargs):
        # ...
        result = (
            safe_divide(atr_val, df["close"])
            .clip(lower=0, upper=1)
            .replace([np.inf, -np.inf], np.nan)  # ← Good!
        )
```

**Strengths:**
- Uses `safe_divide` for division by close
- Explicit inf/-inf replacement
- Clipping to [0, 1] for bounded output

---

### 12. Factor Classes in `factors/risk.py` ⚠️ SHARPE RATIO

**Status:** Generally good, minor concern

```python
class SharpeRatio20RiskFactor(FactorBase):
    def compute(self, symbol, end_date=None, **kwargs):
        # ...
        ann_std_safe = ann_std.replace(0, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (ann_mean - rf) / ann_std_safe
            result = result.where(ann_std_safe >= 1e-10, other=np.nan)
```

**Strengths:**
- Uses `replace(0, np.nan)` before division
- Uses `.where()` for explicit threshold handling
- `np.errstate` for warning suppression

**Concern:**
- The double-check with `where(ann_std_safe >= 1e-10)` is slightly inconsistent with `replace(0, np.nan)` (1e-10 vs 1e-12 in safe_divide). Recommend using a constant.

---

## Summary Table

| Function/Class | Division | Log | Zero Handling | Inf Handling | Overall |
|-----------------|----------|-----|---------------|--------------|---------|
| `safe_divide` | ✅ Protected | N/A | ✅ 1e-12 threshold | ✅ isfinite check | **Excellent** |
| `volatility` | N/A | N/A | ✅ pandas std | ✅ pandas std | **Good** |
| `parkinson_volatility` | ✅ protected | ✅ clip(1e-10) | ✅ replace(0, nan) | ✅ natural | **Good** |
| `garman_klass_volatility` | ✅ protected | ✅ clip(1e-10) | ✅ replace(0, nan) | ✅ maximum | **Excellent** |
| `log_return` | N/A | ✅ natural | N/A (produces inf) | ⚠️ document | **Good** |
| `atr` | N/A | N/A | N/A | N/A | **Good** |
| `var_95` | N/A | ⚠️ needs replace | ✅ where() | ⚠️ needs replace | **Acceptable** |
| `rsi` | ✅ explicit np.where | N/A | ✅ explicit | ✅ errstate | **Good** |
| `sortino_ratio` | ✅ replace(0,nan) | N/A | ✅ explicit | ✅ explicit | **Good** |
| `adx` | ✅ where() | N/A | ✅ where() | ✅ errstate | **Good** |
| `ATRNormFactor` | ✅ safe_divide | N/A | ✅ replace(inf) | ✅ replace(inf) | **Good** |
| `SharpeRatio*` | ✅ replace(0,nan) | N/A | ✅ where() | ✅ errstate | **Good** |

---

## Recommendations

### High Priority

1. **`var_95` in `indicators/indicators.py`**: Add explicit inf handling before quantile:
   ```python
   returns = np.log(close / close.shift(1).replace(0, np.nan))
   returns = returns.replace([np.inf, -np.inf], np.nan)  # Add this line
   ```

### Medium Priority

2. **`SharpeRatio*` in `factors/risk.py`**: Use consistent threshold with `safe_divide`:
   ```python
   # Instead of hardcoded 1e-10, use:
   from ..core.utils import safe_divide_threshold  # or define constant
   ```

3. **`log_return`**: Document expected behavior for zero/negative inputs:
   ```python
   def log_return(close, window=1):
       """Compute log return.
       Note: close must be positive. Zero or negative values produce inf or nan.
       """
   ```

### Low Priority (Code Quality)

4. Consider centralizing numerical protection constants (e.g., `NEAR_ZERO_THRESHOLD = 1e-12`) in `core/utils.py`.

---

## Conclusion

The codebase demonstrates **good numerical stability practices** with the following patterns:

1. **Use of `safe_divide`** - Central utility function used throughout
2. **Explicit zero handling** - Uses `.where()`, `np.where()`, or `replace(0, nan)`
3. **Error state management** - `np.errstate` contexts suppress expected warnings
4. **Post-processing** - `.replace([np.inf, -np.inf], np.nan)` after risky operations

**Overall Assessment:** The numerical implementation is sound for production use. The few edge cases identified are minor and documented above. The primary recommendation is to add explicit inf handling in `var_95`.

---

*Report generated by numerical audit task*
