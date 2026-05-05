
# Numerical Stability and Precision Audit Report

**Audit Date**: 2026-05-02 14:30:00

## Executive Summary

This audit evaluates the numerical stability and precision of the factor computation codebase. We examined 5 key factors and identified several potential issues related to division by zero, NaN propagation, and missing safe division usage.

## Audited Factors

1. **ATRNormFactor** (volatility_extended.py) - ATR normalized by close price
2. **ParkinsonVol20Factor** (volatility_extended.py) - Parkinson volatility estimator
3. **GarmanKlassVol20Factor** (volatility_extended.py) - Garman-Klass volatility estimator
4. **SharpeRatio20RiskFactor** (risk.py) - 20-day Sharpe ratio
5. **DividendYieldTrailingFactor** (events.py) - Trailing dividend yield

## Test Results

### Division by Zero Tests

| Test | Status | Details |
|------|--------|---------|
| Direct division by zero | Passed | Returns inf as expected |
| Near-zero denominator | Passed | Returns large values as expected |

### NaN Propagation Tests

| Test | Status | Details |
|------|--------|---------|
| NaN in input | Passed | NaN propagates correctly |

### Precision Loss Tests

| Test | Status | Details |
|------|--------|---------|
| Small differences | Passed | Precision maintained within 1e-10 |

### Logarithm Tests

| Test | Status | Details |
|------|--------|---------|
| Log of zero | Passed | Returns -inf as expected |
| Log of negative number | Passed | Returns NaN as expected |

### Square Root Tests

| Test | Status | Details |
|------|--------|---------|
| Square root of negative number | Passed | Returns NaN as expected |

### Overflow/Underflow Tests

| Test | Status | Details |
|------|--------|---------|
| Overflow test | Passed | Returns inf as expected |
| Underflow test | Passed | Returns 0 as expected |

## Factor Code Issues

### volatility_extended.py

- **ATRNormFactor**: Division by df['close'] without using safe_divide. Could lead to division by zero if close price is zero.
- **ParkinsonVol20Factor**: Division by df['low'] and df['high'] without safe_divide. Could lead to division by zero if high/low prices are zero.
- **GarmanKlassVol20Factor**: Division by df['low'], df['high'], df['close'], df['open'] without safe_divide. Multiple potential division by zero points.

### risk.py

- **SharpeRatio20RiskFactor**: Division by ann_std_safe (which is ann_std.replace(0, np.nan)) without using safe_divide. While replace(0, np.nan) helps, using safe_divide would be more consistent.
- **_calculate_beta**: Division by var_m without safe_divide. Could lead to division by zero if market variance is zero.

### events.py

- **DividendYieldTrailingFactor**: Division by market_cap without safe_divide. Could lead to division by zero if market cap is zero.

## Recommendations

### High Priority

1. **Replace all division operations with safe_divide**: 
   - Import safe_divide from core.utils in all factor files
   - Replace instances of `a / b` with `safe_divide(a, b)`
   - This ensures consistent handling of division by zero, NaN, and Inf

2. **Add np.errstate context managers**:
   - Wrap numerical operations in `with np.errstate(divide='ignore', invalid='ignore'):` to suppress warnings
   - This makes the code more robust to edge cases

### Medium Priority

3. **Add input validation**:
   - Add checks for empty dataframes before computations
   - Add checks for all-zero or all-NaN columns
   - Return empty or NaN results gracefully for invalid inputs

4. **Use np.clip for logarithmic operations**:
   - Clip values to a small positive number before taking log: `np.log(np.clip(x, 1e-12, None))`
   - This prevents log(0) and log(negative) issues

### Low Priority

5. **Add unit tests for edge cases**:
   - Add tests for all the scenarios we audited (division by zero, NaN propagation, overflow)
   - Use pytest.mark.parametrize to test multiple edge cases per factor

## Conclusion

The codebase has a good foundation with the safe_divide function already implemented in core.utils. However, the function is not consistently used across all factor files. Implementing the recommendations above will significantly improve the numerical stability and robustness of the factor computations.

The issues we identified are not critical showstoppers, but they could lead to unexpected behavior in edge cases (e.g., a stock with zero market cap, or a day with zero high/low prices). Addressing these issues will make the code more production-ready.
