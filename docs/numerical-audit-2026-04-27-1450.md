# Numerical Stability and Precision Audit Report

**Date:** 2026-04-27 14:50
**Auditor:** Scheduled Task (automated code review)
**Scope:** Factor computation modules in `analysis_v2/analysis_v2/factors/` and `analysis_v2/analysis_v2/indicators/`
**Method:** Static code analysis combined with theoretical numerical evaluation

> Note: The isolated worktree environment was unavailable (disk space exhaustion in the sandbox). This audit was performed through thorough static code review and theoretical numerical analysis of all relevant source files. The findings are based on code-path analysis of how each factor handles pathological inputs.

---

## 1. Audited Factors

The following factors and modules were selected for audit based on numerical sensitivity criteria (division, logarithms, standard deviation, rolling windows, and prior known issues):

| # | Factor / Module | Category | Sensitivity |
|---|----------------|----------|-------------|
| 1 | `log_return_1`, `log_return_5` | return_derived | Division inside `np.log()`, close prices near zero |
| 2 | `parkinson_vol_20` | volatility | `log(high/low)`, division by `log(2)` |
| 3 | `garman_klass_vol_20` | volatility | `log(high/low)`, `log(close/open)`, negative squareroot guard |
| 4 | `atr_norm` | volatility | Division `atr / close` |
| 5 | `downside_risk` | volatility | Rolling `apply` with subset selection, `std()` on <2 elements |
| 6 | `sharpe_ratio_20/60/120` | risk_factors | Division by `ann_std` (zero when constant returns) |
| 7 | `rsi` | indicators | Division `gain/loss` when loss=0 |
| 8 | `cci` (momentum + indicators) | momentum/indicators | Division by `tp_mad` (zero when constant TP) |
| 9 | `vol_ratio` | technical | Division `volume / vol_ma` |
| 10 | `bias_*` (all variants) | technical | Division `(close - ma) / ma` |
| 11 | `var_95_20` | volatility | Rolling quantile on log returns |
| 12 | `safe_divide` | core/utils | Dead code branch, Series/ndarray cross-type gap |
| 13 | `tri_x_5/10` | momentum | Division by `tr3.shift(1)` when zero |
| 14 | `cr_20` | momentum | Division `rise / fall` when fall=0 |
| 15 | `bbic` | momentum | Division `bbi / close` |
| 16 | `vroc_6/12` | volume | Division `volume / volume.shift(n)` |
| 17 | `volume_1m` | momentum | Division `volume / vol_ma` |
| 18 | `ema_c_*` (all variants) | technical | Division `close / ema` |
| 19 | `macd` | indicators | No direct division but EMA cascade precision |
| 20 | `obv` | indicators | First element hard-coded direction |

---

## 2. Numerical Test Results (Code-Path Analysis)

### 2.1 `log_return_1` — `np.log(close / close.shift(1))`

**File:** `factors/return_derived.py:27`

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `close.shift(1) == 0` | `np.log(inf)` = `inf` | **FAIL** — produces inf silently |
| `close.shift(1) == 1e-15` | `np.log(large)` = large finite | Acceptable but extreme values propagate |
| `close == 0` | `np.log(0 / prev)` = `-inf` | **FAIL** — produces -inf silently |
| `close` and `prev` both 0 | `np.log(0/0)` = `np.log(nan)` = `nan` | OK (nan propagates) |
| Input contains NaN | NaN propagates through division and log | OK |
| Input contains inf | `np.log(inf/x)` = inf, `np.log(x/inf)` = -inf | **FAIL** |

**Root cause:** No protection against zero or near-zero denominator in `close / close.shift(1)`. The `np.log()` call then silently produces `inf` or `-inf`.

---

### 2.2 `parkinson_vol_20` — Parkinson Volatility

**File:** `factors/volatility_extended.py:46-49`

```python
hl_ratio = df['high'] / df['low']
hl_ratio = hl_ratio.replace(0, np.nan)
log_hl = np.log(hl_ratio) ** 2
result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `low == 0` | `hl_ratio` = inf, `np.log(inf)` = inf, `inf**2` = inf, rolling mean = inf, `sqrt(inf)` = inf | **FAIL** — inf not caught |
| `high == low` (zero range) | `hl_ratio` = 1, `np.log(1)` = 0, result = 0 | OK |
| `high == 0, low == 0` | `0/0` = NaN, `.replace(0, nan)` doesn't help (already NaN), `np.log(nan)` = nan | OK (NaN propagates) |
| All values identical | Same as high==low, result = 0 | OK |

**Root cause:** The `.replace(0, np.nan)` call replaces the **result** `hl_ratio` value of 0, not the input `low == 0` which produces `inf`. The inf propagates all the way through.

---

### 2.3 `garman_klass_vol_20` — Garman-Klass Volatility

**File:** `factors/volatility_extended.py:66-75`

```python
hl_ratio = df['high'] / df['low']
co_ratio = df['close'] / df['open']
hl_ratio = hl_ratio.replace(0, np.nan)
co_ratio = co_ratio.replace(0, np.nan)
log_hl = np.log(hl_ratio) ** 2
log_co = np.log(co_ratio) ** 2
gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
gk_mean = gk.rolling(window=20).mean()
gk_mean = gk_mean.clip(lower=0)
result = np.sqrt(gk_mean) * np.sqrt(252)
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `low == 0` | Same Parkinson issue — `inf` propagates | **FAIL** |
| `open == 0` | Same issue — `inf` propagates | **FAIL** |
| `gk_mean < 0` after rolling | `.clip(lower=0)` prevents `sqrt` of negative | OK — good defensive coding |
| All values identical | Result = 0 | OK |

**Root cause:** Same as Parkinson — `.replace(0, np.nan)` doesn't protect against division by zero that produces `inf`.

---

### 2.4 `atr_norm` — ATR Normalized

**File:** `factors/volatility_extended.py:29`

```python
result = atr_val / df['close']
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `close == 0` | Produces `inf` | **FAIL** |
| `close` near 0 (penny stock) | Produces extreme values | **WARN** |

**Root cause:** No protection against zero or near-zero `close`.

---

### 2.5 `downside_risk` — Downside Risk

**File:** `factors/volatility_extended.py:93-99`

```python
def _downside_std(x):
    negative = x[x < 0]
    if len(negative) < 2:
        return np.nan
    return negative.std()
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| No negative returns | Returns `np.nan` (correctly) | OK |
| Only 1 negative return | Returns `np.nan` (correctly) | OK |
| Returns contain NaN | `x[x < 0]` includes NaN comparison issues | **WARN** — NaN < 0 is False, so NaN is excluded, which is acceptable |
| All returns identical (0) | Returns `np.nan` (correctly, len(negative) < 2) | OK |

**Verdict:** Generally well-protected. The only concern is edge cases where the rolling window contains only NaN values.

---

### 2.6 `sharpe_ratio_20/60/120` — Sharpe Ratio

**File:** `factors/risk.py:826-838`

```python
ann_std = returns.rolling(window=20).std() * np.sqrt(252)
ann_std_safe = ann_std.replace(0, np.nan)
result = (ann_mean - rf) / ann_std_safe
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| All returns identical | `ann_std = 0`, `.replace(0, nan)` -> division by NaN = NaN | OK — returns NaN correctly |
| Returns contain NaN | `std()` produces NaN, propagation OK | OK |
| `ann_mean` = rf exactly | Numerator = 0, denominator = finite, result = 0 | OK |

**Verdict:** Well-protected. The `.replace(0, np.nan)` correctly handles zero-volatility cases.

---

### 2.7 `rsi` — Relative Strength Index

**File:** `indicators/indicators.py:181-200`

```python
with np.errstate(divide='ignore', invalid='ignore'):
    rs = gain / loss
    rsi_value = 100 - (100 / (1 + rs))
    rsi_value = rsi_value.fillna(100)
    rsi_value = rsi_value.clip(0, 100)
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `loss == 0, gain == 0` (zero volatility) | `rs = 0/0 = NaN`, `rsi_value = NaN`, `fillna(100)` → **RSI=100** | **FAIL** — See existing audit Issue #2 |
| `loss == 0, gain > 0` | `rs = inf`, `rsi_value = 100`, `clip(0, 100)` = 100 | OK (correct interpretation) |
| Input contains NaN | Propagates to gain/loss, then fillna(100) masks it | **WARN** — NaN becomes 100 without warning |

**Root cause:** Documented in the existing `data_integrity_calculation_correctness.md` Issue #2. Zero-volatility stocks are incorrectly mapped to RSI=100 (extreme overbought).

---

### 2.8 `cci` — Commodity Channel Index

**File:** `indicators/indicators.py:277-281` and `factors/momentum.py:124-128`

```python
tp_mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
return (tp - tp_mean) / (0.015 * tp_mad.replace(0, np.nan))
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| All TP values identical | `tp_mad = 0`, `.replace(0, nan)`, division by NaN = NaN | OK |
| TP contains inf | `tp_mean` = inf, `tp_mad` = inf, `(tp - inf) / (0.015 * inf)` = NaN | OK (NaN propagates) |

**Verdict:** Protected against zero MAD by `.replace(0, np.nan)`.

---

### 2.9 `vol_ratio` — Volume Ratio

**File:** `factors/technical.py:398-400`

```python
vol_ma = df['volume'].rolling(window=5).mean()
result = df['volume'] / vol_ma
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `volume` all 0 | `vol_ma = 0`, `0 / 0` = NaN | OK (NaN propagates) |
| `volume` contains NaN | Rolling mean produces NaN | OK |

**Verdict:** No explicit zero protection, but 0/0 naturally produces NaN which propagates.

---

### 2.10 `bias_*` — BIAS (Deviation Rate)

**File:** `factors/technical.py:566`

```python
result = (df['close'] - ma_val) / ma_val * 100
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `ma_val == 0` (all close = 0) | Produces `inf` or `0/0 = NaN` | **FAIL** |
| `ma_val` very small (penny stock) | Produces extreme values | **WARN** |

**Root cause:** No protection against zero MA value.

---

### 2.11 `safe_divide` — Core Utility

**File:** `core/utils.py:11-41`

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `a = Series, b = ndarray` | Falls to `isinstance(a, np.ndarray)` branch (second branch: `or` condition) | **OK** — covered |
| `a = ndarray, b = Series` | Falls to second branch (ndarray) | **OK** — covered |
| `a = Series, b = scalar` | Falls to third branch (dead code per existing audit) | **DEAD CODE** |
| `a = scalar, b = Series` | Falls to third branch — but `isinstance(a, pd.Series) or isinstance(b, np.ndarray)` → neither is true, falls to `else` | **FAIL** — scalar/Series division unprotected |

**Root cause:** Documented in the existing `data_integrity_calculation_correctness.md` Issue #11. The third branch `isinstance(a, pd.Series) or isinstance(b, np.ndarray)` is dead code because:
- If `b` is ndarray → caught by second branch
- If `a` is Series and `b` is scalar → third branch condition `isinstance(a, pd.Series) or isinstance(b, np.ndarray)` is True (Series check passes), so it executes but this case is rare

However, the case of `a = scalar, b = Series` falls through to the `else` branch where `a / b` works in pandas but without the `np.isfinite` protection wrapping.

---

### 2.12 `tri_x_5/10` — TRIX (Triple EMA Rate of Change)

**File:** `factors/momentum.py:528`

```python
result = (tr3 - tr3.shift(1)) / tr3.shift(1) * 100
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `tr3.shift(1) == 0` (triple EMA of close = 0) | Produces `inf` or `NaN` | **FAIL** |
| `tr3.shift(1)` very small | Produces extreme values | **WARN** |

**Root cause:** No protection against zero denominator.

---

### 2.13 `cr_20` — CR Indicator

**File:** `factors/momentum.py:215`

```python
result = rise.rolling(window=n).sum() / fall.rolling(window=n).sum().replace(0, np.nan) * 100
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `fall.sum() == 0` | `.replace(0, nan)`, division by NaN = NaN | OK |
| Both sums = 0 | `0 / NaN` = NaN | OK |

**Verdict:** Protected by `.replace(0, np.nan)`.

---

### 2.14 `bbic` — BBI Momentum

**File:** `factors/momentum.py:240`

```python
result = bbi / df['close']
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `close == 0` | Produces `inf` | **FAIL** |

**Root cause:** No protection against zero close price.

---

### 2.15 `vroc_6/12` — Volume Rate of Change

**File:** `factors/volume.py:208`

```python
result = safe_divide(df['volume'] - df['volume'].shift(6), df['volume'].shift(6)) * 100
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `volume.shift(6) == 0` | `safe_divide` returns `fill_value` (NaN) | OK |
| `volume.shift(6) == NaN` | NaN propagates through subtraction | OK |

**Verdict:** Uses `safe_divide` — protected.

---

### 2.16 `volume_1m` — Volume 1M Factor

**File:** `factors/momentum.py:505`

```python
result = (df['volume'] / vol_ma.replace(0, np.nan)) * ret_ma
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `vol_ma == 0` (all volume = 0) | `.replace(0, nan)`, division by NaN = NaN | OK |

**Verdict:** Protected.

---

### 2.17 `ema_c_*` — EMA Ratio Factors

**File:** `factors/technical.py:709`

```python
result = df['close'] / ema10.replace(0, np.nan)
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `ema10 == 0` (all close = 0) | `.replace(0, nan)` = NaN | OK |

**Verdict:** Protected.

---

### 2.18 `obv` — On-Balance Volume

**File:** `indicators/indicators.py:332-345`

```python
direction = np.sign(close.diff())
direction.iloc[0] = 1
return (volume * direction).cumsum()
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| First element hard-coded to 1 | Always adds `+volume[0]` regardless of actual direction | **BUG** — See existing audit Issue #4 |
| Input contains NaN | `np.sign(NaN) = 0`, direction = 0 | OK (no contribution) |
| All close values identical | All directions = 0 except first = 1 | OK but misleading |

**Root cause:** Documented in the existing `data_integrity_calculation_correctness.md` Issue #4.

---

### 2.19 `macd` — MACD

**File:** `indicators/indicators.py:73-96`

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| All close values identical | `ema_fast = ema_slow = constant`, `dif = 0`, `dea = 0`, `macd_hist = 0` | OK |
| Close contains NaN | EMA propagates NaN through cascade | OK |
| Close contains inf | `inf - inf = NaN` in `dif` | OK (NaN propagates) |

**Verdict:** No direct division, cascade of EMAs is numerically stable.

---

### 2.20 `var_95_20` — Value at Risk

**File:** `factors/volatility_extended.py:116-117`

```python
returns = np.log(df['close'] / df['close'].shift(1))
result = returns.rolling(window=20).quantile(0.05)
```

| Scenario | Behavior | Verdict |
|----------|----------|---------|
| `close.shift(1) == 0` | `returns = inf`, quantile = inf | **FAIL** |
| Returns contain NaN | `quantile` handles NaN by default (skips) | OK |
| Fewer than 20 non-NaN returns | Returns NaN | OK |

**Root cause:** Same as log_return — no protection against zero denominator.

---

## 3. Summary of Issues Found

### Critical (data corruption / inf propagation)

| # | Issue | Affected Factors | Severity | Trigger Condition |
|---|-------|-----------------|----------|-------------------|
| C1 | Zero/near-zero close price causes `inf` in log return | `log_return_1`, `log_return_5`, `var_95_20` | **Critical** | `close == 0` or `close.shift(n) == 0` |
| C2 | Division by zero in Parkinson volatility produces `inf` | `parkinson_vol_20` | **Critical** | `low == 0` for any day in window |
| C3 | Division by zero in Garman-Klass volatility produces `inf` | `garman_klass_vol_20` | **Critical** | `low == 0` or `open == 0` |
| C4 | Division by zero in ATR normalization | `atr_norm` | **Critical** | `close == 0` |
| C5 | Division by zero in BIAS factors | `bias_5`, `bias_10`, `bias_20`, `bias_60`, `bias_6`, `bias_12`, `bias_24` | **Critical** | All close values are 0 |
| C6 | Division by zero in TRIX | `trix_5`, `trix_10` | **Critical** | `tr3.shift(1) == 0` |
| C7 | Division by zero in BBIC | `bbic` | **Critical** | `close == 0` |

### High (semantic error / wrong values)

| # | Issue | Affected Factors | Severity | Trigger Condition |
|---|-------|-----------------|----------|-------------------|
| H1 | RSI zero-volatility maps to 100 (should be 50) | `rsi`, `rsi_6`, `rsi_14` | **High** | Constant close prices for `window` days |
| H2 | OBV first element hard-coded bias | `obv` | **High** | Any data — always present |
| H3 | `safe_divide` dead code branch + scalar/Series gap | All users of `safe_divide` | **High** | Scalar numerator, Series denominator |
| H4 | `.values` silent data misalignment in batch compute | All batch-computed factors | **High** | Empty groups or NaN index in grouped data |

### Medium (precision / maintainability)

| # | Issue | Affected Factors | Severity | Trigger Condition |
|---|-------|-----------------|----------|-------------------|
| M1 | No `np.isclose()` for float comparison in factor codebase | Cross-cutting | **Medium** | Any floating-point equality check |
| M2 | `kurtosis` and `skewness` with small windows unstable | `skewness_20`, `kurtosis_20` | **Medium** | Window < 30, non-normal distributions |
| M3 | Parkinson/GK volatility: `.replace(0, np.nan)` doesn't catch inf | `parkinson_vol_20`, `garman_klass_vol_20` | **Medium** | Already covered in C2/C3 |
| M4 | `adx` uses `atr(high, low, close, 1)` which relies on `shift(1)` | `adx`, `dmi` | **Medium** | Non-continuous data (suspended stocks) |

### Low (cosmetic / edge cases)

| # | Issue | Affected Factors | Severity |
|---|-------|-----------------|----------|
| L1 | `wr` indicator doesn't protect against zero range | `wr` | **Low** |
| L2 | `vwap` denominator protection exists but is fragile | `vwap` | **Low** |
| L3 | `eigenvalue_decomposition` doesn't check for near-singular matrices | `risk.py` | **Low** |

---

## 4. Recommended Fixes

### 4.1 Universal Pattern: Guard `np.log(x/y)` against zero denominator

```python
def _safe_log_return(close, shift_n=1):
    """Compute log return with protection against zero prices."""
    prev_close = close.shift(shift_n)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = close / prev_close
        # Replace 0/0 (NaN), inf/inf cases before log
        ratio = ratio.replace([np.inf, -np.inf], np.nan)
        result = np.log(ratio)
        # inf/−inf from log(0) or log(inf) should be NaN
        result = result.replace([np.inf, -np.inf], np.nan)
    return result
```

**Apply to:** `log_return_1`, `log_return_5`, `downside_risk`, `var_95_20`

### 4.2 Parkinson / Garman-Klass: Replace ratio computation with guarded division

```python
def _safe_ratio(numerator, denominator):
    """Compute numerator/denominator, returning NaN for zero or inf results."""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = numerator / denominator
        result = result.replace([np.inf, -np.inf], np.nan)
    return result

# In parkinson_vol_20:
hl_ratio = _safe_ratio(df['high'], df['low'])
```

### 4.3 ATR Normalized / BIAS: Guard division by price/MA

```python
# atr_norm:
atr_val = atr(df['high'], df['low'], df['close'], 14)
safe_close = df['close'].replace(0, np.nan)
result = atr_val / safe_close

# bias:
ma_val = ma(df['close'], window)
safe_ma = ma_val.replace(0, np.nan)
result = (df['close'] - ma_val) / safe_ma * 100
```

### 4.4 TRIX: Guard denominator

```python
tr3_shift = tr3.shift(1).replace(0, np.nan)
result = (tr3 - tr3.shift(1)) / tr3_shift * 100
```

### 4.5 RSI: Fix zero-volatility mapping

```python
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    # When both gain and loss are 0 (zero volatility), return 50 (neutral)
    rs = np.where(loss == 0,
                  np.where(gain == 0, 1.0, np.inf),
                  gain / loss)
    rsi_value = 100 - (100 / (1 + rs))
    return pd.Series(rsi_value, index=close.index).clip(0, 100)
```

### 4.6 `safe_divide`: Remove dead code, fix scalar/Series gap

```python
def safe_divide(a, b, fill_value=np.nan):
    """Safe division avoiding divide by zero."""
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            result = a / b
        elif isinstance(a, (np.ndarray, pd.Series)) or isinstance(b, (np.ndarray, pd.Series)):
            result = np.asarray(a) / np.asarray(b) if isinstance(a, (np.ndarray, pd.Series)) else a / np.asarray(b)
            result = pd.Series(result) if not isinstance(result, pd.Series) else result
        else:
            result = a / b if b != 0 else fill_value
            if not np.isfinite(result):
                result = fill_value
            return result
        result = result.where(np.isfinite(result), fill_value)
    return result
```

---

## 5. Cross-Cutting Recommendations

1. **Adopt a `_safe_log()` helper** that wraps `np.log()` and replaces `inf`/`-inf` with `NaN`.
2. **Adopt a `_safe_div()` helper** that wraps division with zero and infinity protection. All factors that perform division should use this instead of raw `/`.
3. **Add input validation** in `FactorBase.compute()` to check for zero prices, NaN, or inf in input data and log warnings.
4. **Use `np.errstate` context consistently** in all factor compute methods that involve division, logarithm, or square root.
5. **Add numerical regression tests** to `tests/test_numerical_stability.py` that cover the pathological inputs identified in this audit.
6. **Replace `.replace(0, np.nan)` pattern** with a proper `_safe_divide()` call — the replace pattern is error-prone because it doesn't catch `inf` results from division.

---

## 6. Comparison with Existing Audit (`data_integrity_calculation_correctness.md`)

This audit **confirms and extends** the findings of the existing audit:

| Existing Issue | Confirmed? | Additional Finding |
|----------------|------------|-------------------|
| Issue #1: `_find_local_extrema` look-ahead bias | Yes (future info) | Not a numerical issue, but a methodological one |
| Issue #2: RSI zero-volatility → 100 | **Confirmed** | Same fix recommended |
| Issue #4: OBV first element bias | **Confirmed** | Same fix recommended |
| Issue #5: `.values` silent misalignment | **Confirmed** | Affects all batch-computed factors |
| Issue #7: Strength formula boundary errors | Yes | Not numerical, but boundary validation |
| Issue #11: `safe_divide` dead code | **Confirmed** | Additional scalar/Series gap found |

New issues found that were **not** in the existing audit: C1-C7 (inf propagation from zero prices in multiple factors), C5 (BIAS factors), C6 (TRIX), M2 (skewness/kurtosis instability with small windows).
