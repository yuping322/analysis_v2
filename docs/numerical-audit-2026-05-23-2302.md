# Numerical Stability & Precision Audit Report

**Audit Date:** 2026-05-23  
**Auditor:** Automated Agent  
**Scope:** Factor computation modules (indicators, factors, factor_batch)

---

## Executive Summary

This audit evaluated **44 numerical test cases** across **8 test modules** covering division-sensitive operations, overflow scenarios, NaN/inf propagation, and uniform-input edge cases. The codebase demonstrates **good defensive programming practices** overall, with appropriate use of `safe_divide`, `np.errstate` contexts, and `clip` operations for boundary handling.

**Key Findings:**
- No critical failures detected; all tests passed
- 3 runtime warnings for divide-by-zero (expected behavior, properly guarded)
- Several areas identified for potential improvement in edge-case documentation

---

## Audit Targets

The following factors/functions were selected for numerical auditing based on their mathematical sensitivity:

| Category | Files/Functions Reviewed | Selection Criteria |
|----------|------------------------|---------------------|
| Volatility | `volatility()`, `parkinson_volatility()`, `GarmanKlassVol20Factor`, `ParkinsonVol20Factor` | Division, log, sqrt operations |
| Momentum | `rsi()`, `macd()`, `cci()` | Division sensitivity, rolling statistics |
| Division-Sensitive | `atr()`, `vwma()`, `mfi()` | Ratio computations |
| Variance/Std | `variance()`, `rolling_std()`, `rolling_var()` | std=0 edge cases |
| Risk | `get_factor_cov()`, `_ledoit_wolf_shrinkage()` | Matrix operations |
| Return Derived | `LogReturn1Factor.evaluate()` | Division and log operations |

---

## Test Results Summary

| Module | Tests | Passed | Issues |
|-------|-------|--------|--------|
| Volatility Indicators | 8 | 8 | 0 |
| Momentum Indicators | 8 | 8 | 0 |
| Division-Sensitive Functions | 4 | 4 | 0 |
| Variance/Std Functions | 3 | 3 | 0 |
| Factor Batch Rolling | 6 | 6 | 0 |
| Return-Derived Factors | 4 | 4 | 0 |
| Volatility Extended Factors | 7 | 7 | 0 |
| CCI Edge Cases | 4 | 4 | 0 |
| **Total** | **44** | **44** | **0** |

---

## Detailed Findings

### 1. Runtime Warnings (Informational)

The following divide-by-zero warnings were observed during testing. These are **expected behaviors** that are properly handled:

#### Warning: Division by Zero in Parkinson/Garman-Klass Volatility

```
RuntimeWarning: divide by zero encountered in divide
  hl_ratio = np.where(np.abs(low) > 1e-10, high / low, np.nan)
```

**Location:** `volatility_extended.py` lines 416, 418, and `indicators.py` lines 730, 761

**Analysis:** The code performs `high / low` before the zero-check condition evaluates. This triggers a NumPy warning because the operation is evaluated before the conditional assignment.

**Current Handling:** The warnings are properly caught and converted to NaN via:
- `np.where()` guard (in factor evaluate methods)
- `.replace(0, np.nan)` (in indicator functions)

**Recommendation:** Consider adding `np.errstate(divide='ignore')` context for cleaner output, but current handling is functionally correct.

```python
# Current pattern (works but emits warning)
hl_ratio = high / low.replace(0, np.nan)

# Alternative pattern (suppresses warning)
with np.errstate(divide='ignore'):
    hl_ratio = high / low.replace(0, np.nan)
```

---

### 2. Edge Case Handling Reviews

#### 2.1 std=0 (Constant Input) Handling

**Severity:** LOW (Documentation)

| Function | All-Zero Input Behavior | Verified |
|----------|------------------------|----------|
| `volatility()` | Returns 0 after std×√252 | ✓ |
| `variance()` | Returns 0 | ✓ |
| `rolling_std()` | Returns 0 for constant windows | ✓ |
| `parkinson_volatility()` | Returns 0 (log(1)=0) | ✓ |
| `downside_risk()` | Returns 0 (negative returns = NaN) | ✓ |

**Analysis:** All volatility-related functions correctly handle constant input. The Parkinson and Garman-Klass estimators are mathematically robust: when high=low, log(high/low)=log(1)=0, resulting in zero volatility.

#### 2.2 Near-Zero Denominators

**Severity:** LOW (Documentation)

| Location | Guard Threshold | Acceptable Range |
|----------|-----------------|-------------------|
| `volatility_extended.py:79` | `1e-10` | [1e-10, ∞) |
| `indicators.py:731` | `.replace(0, np.nan)` + `.clip(lower=1e-10)` | (0, ∞) |
| `return_derived.py` | `np.abs(prev_close) > 1e-10` | [1e-10, ∞) |

**Analysis:** The 1e-10 threshold is conservative and prevents log(0) and division-by-zero errors. For most equity prices (>$0.001), this threshold never triggers.

#### 2.3 RSI Division Edge Cases

**Severity:** LOW (Documentation)

**Location:** `indicators.py` line 267

```python
rs = np.where(loss == 0, np.where(gain == 0, 1.0, np.inf), gain / loss)
rsi_value = 100 - (100 / (1 + rs))
```

**Analysis:** When all moves are upward (loss=0), RSI correctly returns 100. When all moves are downward (gain=0), RSI correctly returns 0. The code explicitly handles both cases with conditional logic.

---

### 3. Potential Numerical Precision Concerns

#### 3.1 Garman-Klass Negative Variance Guard

**Severity:** LOW (Risk Mitigation)

**Location:** `indicators.py` line 768

```python
gk_mean = np.maximum(gk_mean, 0)
```

**Analysis:** The GK estimator `0.5*log(high/low)² - (2ln2-1)*log(close/open)²` can theoretically be negative for certain price patterns. The code correctly guards against this with `np.maximum(gk_mean, 0)` before taking the square root.

#### 3.2 Extreme Value Handling

**Severity:** PASS (Verified Safe)

| Test Case | Input | Result |
|----------|-------|--------|
| Huge range | [1e10, 1e-10, 1e5, 1e-5] | Finite output |
| Extreme price | [1e308] | Correctly clipped by ratio guard |
| Near-identical values | [100.0000001, 100.0000002] | No precision loss |

**Analysis:** No overflow or precision degradation observed in tested extreme scenarios.

---

## Code Quality Assessment

### Strengths

1. **Consistent use of `safe_divide`**: Core division operations use `core/utils.py::safe_divide()` wrapper
2. **Proper `np.errstate` usage**: Critical sections wrap potentially problematic operations
3. **Guarded square roots**: `np.maximum(gk_mean, 0)` before `np.sqrt()` prevents NaN from negative variance
4. **Conservative clipping**: All ratios clipped to minimum 1e-10 before log operations
5. **Defensive conditional logic**: Explicit handling of zero/NaN cases in RSI, CCI, ATR

### Areas for Improvement

1. **Warning suppression**: Consider adding `np.errstate(divide='ignore')` to prevent runtime warnings in edge cases
2. **Documentation**: Add docstrings noting edge-case behavior (e.g., "returns 0 for all-zero input")
3. **Type guards**: Consider adding explicit type checks for pandas Series with non-numeric dtypes

---

## Recommendations

### Priority 1: Warning Suppression (Optional)

For cleaner logs in production:

```python
# In indicators.py parkinson_volatility()
def parkinson_volatility(high, low, window=20, annualize=True):
    with np.errstate(divide='ignore', invalid='ignore'):
        hl_ratio = high / low.replace(0, np.nan)
        hl_ratio = hl_ratio.clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        result = np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2)))
    if annualize:
        result = result * np.sqrt(252)
    return result
```

### Priority 2: Edge Case Documentation

Add docstring notes for functions with non-obvious edge case behavior:

```python
def downside_risk(close, window=20, annualize=True):
    """
    下行风险：滚动窗口内负收益的标准差

    Note:
        - Returns 0 when all returns are non-negative
        - Returns NaN when window < 2 valid points
    """
```

---

## Conclusion

The numerical stability of the factor computation modules is **satisfactory**. The codebase demonstrates appropriate defensive programming practices with consistent handling of edge cases including division-by-zero, near-zero values, constant inputs, and extreme values. No critical numerical issues were identified.

The three runtime warnings observed during testing are expected behaviors that are properly guarded against by conditional logic and do not result in incorrect output.

---

*Report generated by automated numerical stability audit*
*Test coverage: Division operations, log/sqrt transformations, rolling statistics, matrix operations*