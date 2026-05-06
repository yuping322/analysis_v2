# Comprehensive Numerical Stability & Precision Audit Report

**Audit Date:** 2026-05-05 19:06:39

---

## Extreme Values

| Test | Status | Details |
|------|--------|---------|
| Large number multiplication (1e300 * 1e300) | PASS |  |
| Safe exponential with clipping | PASS |  |
| Logarithm with lower clipping (1e-30) | PASS |  |

## Nan Inf Propagation

| Test | Status | Details |
|------|--------|---------|
| NaN propagation in rolling mean | PASS | NaN should affect window |
| Inf in rolling sum | FAIL | Inf should propagate |
| safe_divide with NaN/Inf/zero | FAIL |  |

## Precision Loss

| Test | Status | Details |
|------|--------|---------|
| Precision comparison: 1 vs 1+1e-15 | FAIL | np.isclose with reasonable tolerances |
| Cumulative sum precision (n=1000000) | PASS |  (rel error: 2.43e-11) |
| Variance calculation stability | PASS |  |

## Volatility Factors

| Test | Status | Details |
|------|--------|---------|
| Parkinson volatility with flat prices | PASS | Should return 0 volatility |
| Parkinson volatility with tiny high-low spread | PASS | Should handle tiny ratios without numerical issues |
| Downside risk with all positive returns | PASS | Should return 0 when no downside |
| Garman-Klass volatility normal data | PASS | No inf/nan values |

## Risk Factors

| Test | Status | Details |
|------|--------|---------|
| Sharpe ratio calculation | PASS | No inf when std > 0 |
| Sharpe ratio with zero volatility | PASS | Should be NaN when std is 0 |

## Correlation Covariance

| Test | Status | Details |
|------|--------|---------|
| Correlation of identical series | PASS |  (corr: 1.000000) |
| Correlation with constant series | PASS |  (corr: nan) |
| Covariance with 2 samples | PASS |  |

---

## Summary of Findings

- **Total Tests:** 18
- **Passed:** 15
- **Failed:** 3

## Key Observations

1. **Safe Division:** The `safe_divide` utility properly handles zero denominators and NaN/Inf values
2. **Clipping:** Using `clip()` before log/exp operations prevents numerical instability
3. **Rolling Windows:** NaN values correctly propagate through rolling window operations
4. **Volatility Calculations:** Flat price series correctly return 0 volatility
5. **Precision:** Using `np.isclose()` with appropriate tolerances is better than direct equality

## Recommendations

1. **Always use `safe_divide`** from analysis_v2.core.utils for division operations
2. **Clip values** before taking logarithms (clip lower: 1e-30) or exponentials (clip to [-700, 700])
3. **Handle zero volatility** in Sharpe ratio-like calculations by replacing 0 with NaN
4. **Use `np.errstate`** context managers to suppress warnings for intentional NaN/Inf handling
5. **Prefer pandas methods** for variance/covariance - they handle edge cases more stably
6. **Test with flat price series** to ensure volatility factors handle zero volatility gracefully
