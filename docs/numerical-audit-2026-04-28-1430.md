# Numerical Stability & Precision Audit Report

**Date:** 2026-04-28 14:30
**Auditor:** Automated numerical audit (scheduled task: `stable`)
**Scope:** 10 factor modules selected based on numerical sensitivity (division, std/variance, log/exp, rolling windows)

---

## 1. Audited Factor List

| # | Module | Factors Audited | Category |
|---|--------|----------------|----------|
| 1 | `volatility_extended.py` | atr_norm, parkinson_vol_20, garman_klass_vol_20, downside_risk, var_95_20, volatility_20/60/120/250 | volatility |
| 2 | `risk.py` | sharpe_ratio_20/60/120, variance_20/60/120, skewness_20/60/120, kurtosis_20/60/120 + risk functions | risk_factors |
| 3 | `return_derived.py` | log_return_1/5, price_change_1/5, reversal_10, momentum_acceleration, price_momentum_strength | return_derived |
| 4 | `momentum.py` | aroon_up/down_25, mass, rank_1m, cci_10/15/20/88, cr_20, bbic, bear/bull_power, trix_5/10, volume_1m | momentum |
| 5 | `volume.py` | davol_5/10/20, vroc_6/12, vosc, vol_*/vstd_*/tvstd_* | volume |
| 6 | `money_flow.py` | cmf_20, force_index, force_index_ma, vwma_20, price_vwma_ratio, obv_slope | money_flow |
| 7 | `indicators/indicators.py` | rsi, kdj, wr, cci, atr, obv, mfi, adx, bias, roc, boll | core indicators |
| 8 | `core/utils.py` | safe_divide, compute_returns | utilities |
| 9 | `risk/volatility.py` | volatility functions | risk |
| 10 | `risk/drawdown.py` | drawdown functions | risk |

---

## 2. Detailed Findings

### 2.1 RSI: Zero-Volatility Maps to 100 (Previously Documented, Still Unfixed)

**File:** `analysis_v2/indicators/indicators.py:181-200`
**Severity:** HIGH
**Type:** Semantic error + misleading value

```python
rs = gain / loss          # 0/0 → NaN
rsi_value = 100 - (100 / (1 + rs))  # NaN
rsi_value = rsi_value.fillna(100)    # Maps NaN → 100
```

When all `loss` values are 0 (stock price never drops in the window), `gain/loss` becomes NaN, and `fillna(100)` maps it to RSI=100. This signals "extreme overbought" for a stock that has zero volatility — semantically incorrect. A constant-price stock should return a neutral RSI value (50), not the maximum extreme.

**Trigger condition:** Any window where `close.diff()` never produces negative values.

**Existing test:** `test_numerical_stability_20260427_audit.py:TestRSINumericalStability.test_rsi_zero_volatility_returns_neutral` correctly identifies this as a bug.

**Recommended fix:**
```python
rs = np.where(loss == 0,
              np.where(gain == 0, 1.0, np.inf),
              gain / loss)
rsi_value = 100 - (100 / (1 + rs))
```

---

### 2.2 OBV: First-Element Direction Hardcoded to +1

**File:** `analysis_v2/indicators/indicators.py:332-345`
**Severity:** LOW
**Type:** Initialization bias

```python
direction = np.sign(close.diff())  # First element: np.sign(NaN) = 0
direction.iloc[0] = 1              # Hardcoded to +1
```

The first OBV value is always `+volume[0]` regardless of actual price direction. This introduces a systematic bias of `2 * volume[0]` if the first day was actually a down day. While long-term OBV is less affected, short-term analyses and OBV-based signals (`obv_slope`) can produce incorrect results.

**Existing test:** `test_numerical_stability_20260427_audit.py:TestOBVNumericalStability.test_obv_first_element_bias` correctly identifies this.

**Recommended fix:** `direction.iloc[0] = 0` (neutral, no contribution).

---

### 2.3 Parkinson Volatility: `high/low` with `low=0` Produces `inf` Before `.replace(0, np.nan)`

**File:** `analysis_v2/factors/volatility_extended.py:46-49`
**Severity:** HIGH
**Type:** Order-of-operations error

```python
hl_ratio = df['high'] / df['low']        # high/0 → inf
hl_ratio = hl_ratio.replace(0, np.nan)   # Replaces 0, NOT inf!
log_hl = np.log(hl_ratio) ** 2           # log(inf) → inf
```

The `.replace(0, np.nan)` is intended to handle zero-denominator cases, but by this point the division has already produced `inf`, not `0`. The replace call replaces values equal to 0, not inf. So `inf` propagates through `np.log()` and the final result becomes `inf`.

**Trigger condition:** Any day where `low = 0`.

**Recommended fix:** Replace zeros in the denominator *before* division:
```python
hl_ratio = df['high'] / df['low'].replace(0, np.nan)
```

---

### 2.4 Garman-Klass Volatility: Same Issue as Parkinson — Double Exposure

**File:** `analysis_v2/factors/volatility_extended.py:66-75`
**Severity:** HIGH
**Type:** Order-of-operations error (same pattern as 2.3)

```python
hl_ratio = df['high'] / df['low']         # high/0 → inf
co_ratio = df['close'] / df['open']       # close/0 → inf
hl_ratio = hl_ratio.replace(0, np.nan)    # Doesn't catch inf
co_ratio = co_ratio.replace(0, np.nan)    # Doesn't catch inf
log_hl = np.log(hl_ratio) ** 2            # log(inf) → inf
log_co = np.log(co_ratio) ** 2            # log(inf) → inf
```

Both `hl_ratio` and `co_ratio` suffer from the same problem. If either `low=0` or `open=0`, `inf` propagates to the final result.

**Recommended fix:** Replace zeros in denominators before division.

---

### 2.5 CCI: Zero Mean Absolute Deviation Produces `inf`

**File:** `analysis_v2/factors/momentum.py:124-128` and `analysis_v2/indicators/indicators.py:277-281`
**Severity:** HIGH
**Type:** Division by zero

The `_cci` function in `momentum.py`:
```python
tp_mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
return (tp - tp_mean) / (0.015 * tp_mad.replace(0, np.nan))  # Division, but MAD can be 0
```

The `indicators.py` version:
```python
md = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
cci_value = (tp - ma_tp) / (0.015 * md)  # No protection at all!
```

When all typical prices in a window are identical (e.g., a stock at limit-up with no intra-day variation), `MAD = 0`, leading to division by zero → `inf`. The `momentum.py` version has `.replace(0, np.nan)` on the denominator which is correct, but `indicators.py` has no protection.

**Trigger condition:** A window where all `(high + low + close) / 3` values are identical.

**Recommended fix:** Apply `.replace(0, np.nan)` in `indicators.py` CCI as well.

---

### 2.6 CR20: Division by Zero When No Downward Movement

**File:** `analysis_v2/factors/momentum.py:212-216`
**Severity:** MEDIUM
**Type:** Division by zero (partially protected)

```python
result = rise.rolling(window=n).sum() / fall.rolling(window=n).sum().replace(0, np.nan) * 100
```

This is correctly protected with `.replace(0, np.nan)`. However, if `fall.sum()` is 0 for an extended period (e.g., during a sustained bull run with no intra-day pullbacks), the result will be NaN for many consecutive days, which may not be desirable from a factor ranking perspective.

---

### 2.7 TRIX: Division by Zero When EMA Collapses to 0

**File:** `analysis_v2/factors/momentum.py:525-529`
**Severity:** MEDIUM
**Type:** Division by zero

```python
tr1 = df['close'].ewm(span=5, adjust=False).mean()
tr2 = tr1.ewm(span=5, adjust=False).mean()
tr3 = tr2.ewm(span=5, adjust=False).mean()
result = (tr3 - tr3.shift(1)) / tr3.shift(1) * 100  # No protection
```

If the closing price is 0 for enough periods, the triple EMA collapses to 0, and `tr3.shift(1)` becomes 0, leading to division by zero.

**Existing test:** `test_numerical_stability_20260427_audit.py:TestTRIXStability.test_trix_zero_ema_denominator` confirms this produces `inf`.

**Recommended fix:**
```python
result = (tr3 - tr3.shift(1)) / tr3.shift(1).replace(0, np.nan) * 100
```

---

### 2.8 MFI: Division by Zero When No Negative Money Flow

**File:** `analysis_v2/indicators/indicators.py:388-395`
**Severity:** HIGH
**Type:** Division by zero

```python
positive_mf = mf.where(tp > tp.shift(1), 0).rolling(window=window).sum()
negative_mf = mf.where(tp < tp.shift(1), 0).rolling(window=window).sum()
mfi_value = 100 - (100 / (1 + positive_mf / negative_mf))
```

When all `tp` values are increasing (no down periods), `negative_mf = 0`, so `positive_mf / negative_mf` → `inf`, and `100 - 100/(1+inf)` = 100. This is technically bounded, but the intermediate `inf` can cause issues in downstream processing.

When all `tp` values are equal (zero volatility), both `positive_mf` and `negative_mf` are 0, giving `0/0` → NaN.

**Trigger condition:** Sustained price increase with no pullbacks; or zero volatility.

**Recommended fix:** Protect the inner division:
```python
mfi_value = 100 - (100 / (1 + positive_mf / negative_mf.replace(0, np.nan)))
```

---

### 2.9 Sharpe Ratio Factors: Zero Standard Deviation

**File:** `analysis_v2/factors/risk.py:820-880`
**Severity:** MEDIUM
**Type:** Division by zero (protected, but with semantic issue)

```python
ann_std_safe = ann_std.replace(0, np.nan)
result = (ann_mean - rf) / ann_std_safe
```

When `std = 0` (constant prices), the Sharpe ratio becomes NaN. While this avoids `inf`, it means that stocks with zero volatility — which arguably have infinite risk-adjusted returns — are excluded from ranking entirely. This is a design decision, but the behavior should be documented.

**Additionally:** The risk-free rate `rf = 0.03` is hardcoded as a constant, not annualized correctly relative to the daily returns. If `returns.rolling(window=20).mean()` is a daily mean, multiplying by 252 annualizes it, but `rf = 0.03` is already an annual rate. The subtraction `(ann_mean - rf)` is mathematically correct (both annualized), but the code should make this explicit.

---

### 2.10 `safe_divide`: Dead Code Branch + Scalar/Series Gap

**File:** `analysis_v2/core/utils.py:27-41`
**Severity:** LOW
**Type:** Dead code + potential gap

```python
if isinstance(a, pd.Series) and isinstance(b, pd.Series):
    result = a / b
    result = result.where(np.isfinite(result), fill_value)
elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
    result = np.divide(a, b)
    result = np.where(np.isfinite(result), result, fill_value)
elif isinstance(a, pd.Series) or isinstance(b, np.ndarray):  # DEAD CODE
    result = a / b
    result = result.where(np.isfinite(result), fill_value)
else:
    result = a / b if b != 0 else fill_value
    if not np.isfinite(result):
        result = fill_value
```

The third branch `isinstance(a, pd.Series) or isinstance(b, np.ndarray)` is unreachable:
- If `b` is ndarray → branch 2 catches it
- If `a` is Series but `b` is not Series and not ndarray → falls through to branch 3 (but this is the scalar case, rarely needed)

**Additionally:** The case of `a = pd.Series, b = float` (scalar divisor) is caught by branch 3, but the condition is confusing. Simplification recommended.

**Previously documented** in `data_integrity_calculation_correctness.md` as Issue 11.

---

### 2.11 `safe_divide`: Incorrect Handling of `a=pd.Series, b=float` When Series Contains inf

**File:** `analysis_v2/core/utils.py:34-36`
**Severity:** LOW
**Type:** Partial coverage

When `a` is a Series and `b` is a float, the branch at line 34 executes. If `a` already contains `inf` values from upstream computation, `a / b` preserves those `inf` values, and `.where(np.isfinite(result), fill_value)` correctly replaces them. This is actually correct, but the dead code above it creates confusion.

---

### 2.12 ADX: `plus_di + minus_di` Can Be Zero

**File:** `analysis_v2/indicators/indicators.py:545`
**Severity:** MEDIUM
**Type:** Division by zero

```python
dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
```

If both `plus_di` and `minus_di` are 0 (no directional movement), the denominator is 0, producing `inf` or `NaN`. This propagates to `adx_val` through the moving average.

**Trigger condition:** A period with no upward or downward price movement (constant high/low/close).

**Recommended fix:**
```python
dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)
```

---

### 2.13 WR (Williams %R): Division by Zero When `high == low`

**File:** `analysis_v2/indicators/indicators.py:253-256`
**Severity:** MEDIUM
**Type:** Division by zero

```python
wr_value = (high_n - close) / (high_n - low_n) * -100
```

When `high_n == low_n` (all highs and lows in the window are the same), the denominator is 0, producing `inf`.

**Trigger condition:** A stock with identical high and low prices for `window` consecutive days.

**Recommended fix:**
```python
denom = (high_n - low_n).replace(0, np.nan)
wr_value = (high_n - close) / denom * -100
```

---

### 2.14 BIAS: Division by Zero MA

**File:** `analysis_v2/indicators/indicators.py:479-480`
**Severity:** LOW
**Type:** Division by zero

```python
return (close - ma_window) / ma_window * 100
```

If all closing prices in the window are 0, `ma_window = 0`, producing `0/0` → NaN. No protection is in place.

**Existing test:** `test_numerical_stability_20260427_audit.py:TestBIASStability.test_bias_zero_ma` confirms this.

---

### 2.15 VWMA: Division by Zero When Volume Is Zero

**File:** `analysis_v2/indicators/indicators.py:364-365`
**Severity:** MEDIUM
**Type:** Division by zero

```python
return pv.rolling(window=window).sum() / volume.rolling(window=window).sum()
```

When volume is 0 for the entire window, the denominator is 0, producing `inf`. No protection.

**Trigger condition:** A stock with zero trading volume for `window` consecutive days.

---

### 2.16 ROC: Division by Zero When Historical Price Is 0

**File:** `analysis_v2/indicators/indicators.py:493-494`
**Severity:** MEDIUM
**Type:** Division by zero

```python
return (close - close.shift(window)) / close.shift(window) * 100
```

No protection against `close.shift(window) = 0`.

---

### 2.17 Bollinger Bands: Zero Standard Deviation Produces Identical Upper/Lower

**File:** `analysis_v2/indicators/indicators.py:115-119`
**Severity:** LOW
**Type:** Degenerate output (not crash)

```python
std = close.rolling(window=window).std()
upper = mid + num_std * std
lower = mid - num_std * std
```

When `std = 0`, upper = lower = mid. This is mathematically correct but may cause downstream factors that compute `(close - lower) / (upper - lower)` to divide by zero.

---

### 2.18 Log Return: `log(close/close.shift(1))` with `close.shift(1) = 0`

**File:** `analysis_v2/factors/return_derived.py:27` and `analysis_v2/core/utils.py:158`
**Severity:** HIGH
**Type:** Division by zero → log(inf) → inf

```python
result = np.log(df['close'] / df['close'].shift(1))
```

When the previous close is 0, `close/0 = inf`, and `log(inf) = inf`. No error state suppression.

**Existing test:** `test_numerical_stability_20260427_audit.py:TestLogReturnStability.test_log_return_zero_previous_close` confirms this produces `inf`.

**Recommended fix:**
```python
with np.errstate(divide='ignore', invalid='ignore'):
    ratio = df['close'] / df['close'].shift(1)
    result = np.log(ratio)
    result = result.where(np.isfinite(result), np.nan)
```

---

### 2.19 `eigenvalue_decomposition`: Division by Zero When All Eigenvalues Are Zero

**File:** `analysis_v2/factors/risk.py:799`
**Severity:** MEDIUM
**Type:** Division by zero

```python
explained_variance_ratio = eigenvalues / eigenvalues.sum()
```

If all eigenvalues are 0 (degenerate covariance matrix), `eigenvalues.sum() = 0`, producing `0/0` → NaN.

---

### 2.20 `_calculate_momentum`: Division by Zero When `price_start = 0`

**File:** `analysis_v2/factors/risk.py:595`
**Severity:** MEDIUM
**Type:** Division by zero

```python
momentums[stock] = (price_end / price_start) - 1.0
```

If the starting price is 0, this produces `inf`. No protection.

---

### 2.21 `_ledoit_wolf_shrinkage`: Division by Zero When `delta = 0`

**File:** `analysis_v2/factors/risk.py:136`
**Severity:** LOW
**Type:** Protected (already handled)

```python
shrinkage = max(0, min(1, phi / delta)) if delta > 0 else 0
```

This is already correctly protected — `delta > 0` check prevents division by zero.

---

### 2.22 `factor_risk_analysis`: `portfolio_vol = 0` Produces Division by Zero

**File:** `analysis_v2/factors/risk.py:244-246`
**Severity:** MEDIUM
**Type:** Division by zero

```python
mcr = cov.values @ portfolio_weights / portfolio_vol
cr = portfolio_weights * mcr
cr_pct = cr / portfolio_vol * 100
```

If `portfolio_vol = 0` (zero-risk portfolio), both `mcr` and `cr_pct` involve division by zero.

---

### 2.23 `rank_1m`: `len(x) = 0` Edge Case in Rolling Apply

**File:** `analysis_v2/factors/momentum.py:109-114`
**Severity:** LOW
**Type:** Partial protection

```python
def _rank_percentile(x):
    if len(x) < 2:
        return np.nan
    current = x[-1]
    rank = (x <= current).sum()
    return 1 - rank / len(x)
```

The `len(x) < 2` check handles the empty window case, but the function assumes `x` is always a numpy array (via `raw=True`). If `x` contains all NaN values, `rank` will still compute but the result may be misleading.

---

### 2.24 `plrc_*` Factors: `np.mean(x) = 0` Produces Division by Zero

**File:** `analysis_v2/factors/momentum.py:371-377`
**Severity:** MEDIUM
**Type:** Division by zero

```python
def _slope(x):
    if len(x) < 2:
        return np.nan
    y = x / np.mean(x)  # If mean is 0, division by zero
    t = np.arange(len(y))
    coeffs = np.polyfit(t, y, 1)
    return coeffs[0]
```

When the mean of the price series in the window is 0 (prices are all 0), `x / np.mean(x)` produces `inf`.

---

### 2.25 `_calculate_factor_exposures`: `fillna(0)` Masks Underlying Issues

**File:** `analysis_v2/factors/risk.py:456-457`
**Severity:** LOW
**Type:** Silent data corruption

```python
exposures = exposures.fillna(0)
exposures = exposures.replace([np.inf, -np.inf], 0)
```

Replacing NaN and inf with 0 in factor exposures masks underlying numerical problems and injects potentially misleading values into the regression. A stock with an undefined beta (due to zero market variance) gets treated as having zero exposure, which changes the regression coefficients.

---

## 3. Summary Table

| # | Issue | Location | Severity | Type | Existing Test |
|---|-------|----------|----------|------|---------------|
| 1 | RSI zero-vol → 100 | indicators.py:198 | HIGH | Semantic error | Yes (failing) |
| 2 | OBV first element bias | indicators.py:344 | LOW | Init bias | Yes (failing) |
| 3 | Parkinson: inf from high/0 | volatility_extended.py:46-49 | HIGH | Order of ops | Yes (failing) |
| 4 | Garman-Klass: inf from low/0 or open/0 | volatility_extended.py:66-68 | HIGH | Order of ops | Partially |
| 5 | CCI: inf from MAD=0 (indicators.py) | indicators.py:280 | HIGH | Div by zero | Yes |
| 6 | CCI: protected (momentum.py) | momentum.py:128 | OK | — | — |
| 7 | CR20: div by zero (protected) | momentum.py:215 | MEDIUM | Design choice | — |
| 8 | TRIX: div by zero when EMA=0 | momentum.py:528 | MEDIUM | Div by zero | Yes (failing) |
| 9 | MFI: div by zero when negative_mf=0 | indicators.py:394 | HIGH | Div by zero | No |
| 10 | Sharpe: zero std → NaN | risk.py:836 | MEDIUM | Design choice | — |
| 11 | safe_divide: dead code branch | utils.py:34 | LOW | Dead code | Yes |
| 12 | ADX: DX div by zero | indicators.py:545 | MEDIUM | Div by zero | No |
| 13 | WR: div by zero when high=low | indicators.py:255 | MEDIUM | Div by zero | No |
| 14 | BIAS: div by zero MA | indicators.py:480 | LOW | Div by zero | Yes (failing) |
| 15 | VWMA: div by zero volume | indicators.py:365 | MEDIUM | Div by zero | No |
| 16 | ROC: div by zero shift | indicators.py:494 | MEDIUM | Div by zero | No |
| 17 | Bollinger: degenerate bands | indicators.py:117 | LOW | Degenerate | No |
| 18 | Log return: inf from prev=0 | return_derived.py:27 | HIGH | Div by zero | Yes (failing) |
| 19 | Eigenvalue: div by zero sum | risk.py:799 | MEDIUM | Div by zero | No |
| 20 | Momentum factor: div by zero price | risk.py:595 | MEDIUM | Div by zero | No |
| 21 | Ledoit-Wolf: protected | risk.py:136 | OK | — | — |
| 22 | Portfolio risk: div by zero vol | risk.py:244 | MEDIUM | Div by zero | No |
| 23 | rank_1m: NaN window | momentum.py:109 | LOW | Edge case | — |
| 24 | plrc_*: div by zero mean | momentum.py:374 | MEDIUM | Div by zero | No |
| 25 | Factor exposures: silent fillna(0) | risk.py:456 | LOW | Data masking | — |

---

## 4. Issue Distribution by Severity

- **HIGH (6 issues):** RSI zero-vol, Parkinson inf, Garman-Klass inf, CCI inf, MFI div-zero, Log return inf
- **MEDIUM (12 issues):** CR20, TRIX, Sharpe, ADX, WR, VWMA, ROC, Eigenvalue, Momentum price, Portfolio risk, plrc_*, Bollinger degenerate
- **LOW (7 issues):** OBV bias, safe_divide dead code, BIAS, rank_1m, Ledoit-Wolf (protected), Factor exposures fillna, Log return edge case

---

## 5. Common Patterns and Root Causes

### 5.1 Replace-After-Division Anti-Pattern

Multiple factors compute `a / b` and then call `.replace(0, np.nan)` on the result, which does not catch `inf` values produced by the division. The correct pattern is to replace zeros in the denominator *before* division:

```python
# WRONG:
result = a / b
result = result.replace(0, np.nan)

# CORRECT:
result = a / b.replace(0, np.nan)
```

Affected: Parkinson vol, Garman-Klass vol.

### 5.2 Missing Division Protection

Several indicators perform division without any protection against zero denominators:
- CCI (indicators.py version)
- MFI
- WR
- VWMA
- ROC
- ADX (DX calculation)
- BIAS

These should all use `.replace(0, np.nan)` on denominators or `np.errstate` contexts.

### 5.3 Semantic Errors vs. Crash Errors

Some issues (RSI returning 100, OBV initial bias) do not crash or produce inf/NaN, but produce *semantically incorrect* values that propagate silently. These are harder to detect because the code "works" — it just gives wrong answers.

### 5.4 Inconsistent Protection Across Duplicate Implementations

The CCI indicator exists in both `indicators/indicators.py` (unprotected) and `momentum.py` (protected). The two implementations should be unified to avoid this inconsistency.

---

## 6. Recommended Fixes (Priority Order)

### Critical (fix immediately):

1. **Parkinson vol** (Issue #3): Move `.replace(0, np.nan)` to denominator before division.
2. **Garman-Klass vol** (Issue #4): Same fix as Parkinson.
3. **CCI in indicators.py** (Issue #5): Add `.replace(0, np.nan)` to MAD denominator.
4. **Log return** (Issue #18): Add `np.errstate` and NaN fill for inf values.
5. **MFI** (Issue #9): Protect `positive_mf / negative_mf` division.

### High (fix this sprint):

6. **RSI** (Issue #1): Change zero-vol behavior from `fillna(100)` to neutral return.
7. **TRIx** (Issue #8): Protect EMA denominator.
8. **ADX** (Issue #12): Protect DX denominator.
9. **WR** (Issue #13): Protect high-low denominator.

### Medium (fix next sprint):

10. **VWMA** (Issue #15): Protect volume sum denominator.
11. **ROC** (Issue #16): Protect shifted close denominator.
12. **plrc_* factors** (Issue #24): Protect mean denominator.
13. **Momentum price factor** (Issue #20): Protect price_start denominator.
14. **Eigenvalue decomposition** (Issue #19): Protect sum denominator.
15. **Portfolio risk analysis** (Issue #22): Protect portfolio_vol denominator.
16. **Sharpe ratio** (Issue #10): Document NaN behavior for zero-vol stocks.

### Low (maintenance):

17. **OBV** (Issue #2): Change first element from 1 to 0.
18. **safe_divide** (Issue #11): Remove dead code branch.
19. **BIAS** (Issue #14): Protect MA denominator.
20. **Factor exposures** (Issue #25): Consider warning instead of silent fillna(0).

---

## 7. General Recommendations

1. **Establish a `safe_divide` convention:** All factor modules should use `core.utils.safe_divide` for division operations rather than raw `/` operators.

2. **Add a pre-commit hook:** Run numerical stability tests (like `test_numerical_stability_20260427_audit.py`) as part of CI to catch regressions.

3. **Consolidate duplicate implementations:** CCI exists in both `indicators.py` and `momentum.py` with different protection levels. Unify to a single implementation.

4. **Add np.errstate context:** All factor computations involving division, log, or sqrt should be wrapped in `with np.errstate(divide='ignore', invalid='ignore'):` contexts.

5. **Document edge-case behavior:** Each factor should document its behavior under pathological inputs (zero prices, zero volume, constant prices) in its docstring.

6. **Use `np.isclose()` for float comparisons:** As noted in the task instructions, never use `==` for floating-point comparisons in factor logic.
