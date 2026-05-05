# Numerical Stability Audit Report

**Date:** 2026-04-28 03:00
**Auditor:** Automated Scheduled Task (numerical-audit)
**Scope:** Factor calculation modules in `analysis_v2/analysis_v2/factors/` and `analysis_v2/indicators/`

---

## 1. Audited Factors

8 numerically-sensitive factor implementations were selected for audit:

| # | Factor | Source File | Risk Category |
|---|--------|------------|---------------|
| 1 | RSI (window=14) | `indicators/indicators.py:181-200` | Division by zero, NaN fill |
| 2 | Parkinson Vol (window=20) | `factors/volatility_extended.py:33-50` | Division high/low, log of ratios |
| 3 | Garman-Klass Vol (window=20) | `factors/volatility_extended.py:53-76` | Multiple divisions, log of ratios |
| 4 | CCI (window=14) | `factors/momentum.py:124-128` / `indicators.py:259-281` | MAD denominator can be zero |
| 5 | Sharpe Ratio (window=20/60/120) | `factors/risk.py:820-880` | std denominator can be zero |
| 6 | BIAS (window=5/10/20/60/6/12/24) | `indicators.py:468-480` / `factors/technical.py:553-669` | MA denominator can be zero |
| 7 | Log Return (period=1/5) | `factors/return_derived.py:14-45` | Log of zero/negative prices |
| 8 | MFI (window=14) | `indicators.py:368-395` | Division by zero when negative_mf=0 |

---

## 2. Test Methodology

Each factor was analyzed against the following edge-case scenarios:

| Scenario | Description |
|----------|-------------|
| **Normal** | Random-walk prices, typical market conditions |
| **Zero prices** | Price becomes 0 at a single point |
| **Near-zero prices** | Price = 1e-15 (machine epsilon boundary) |
| **Extreme prices** | Price = ±1e308 (float64 limits) |
| **NaN in input** | NaN values at positions 10 and 20 |
| **Inf in input** | ±inf values at positions 10 and 20 |
| **Identical values** | All prices identical (zero variance case) |
| **Zero volume** | All volumes are zero |
| **High == Low** | High equals low for all periods |
| **Precision test** | Prices differ by 1e-10 (float64 precision limit) |
| **All zeros** | All inputs are zero |
| **Zero high-low diff** | Parkinson/GK denominator = 0 |

---

## 3. Findings

### 3.1 RSI (window=14) — Severity: HIGH

**File:** `analysis_v2/indicators/indicators.py:181-200`

```python
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        rsi_value = rsi_value.fillna(100)   # <-- ISSUE
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value
```

**Problems identified:**

| # | Issue | Trigger Condition | Behavior | Severity |
|---|-------|------------------|----------|----------|
| 3.1.1 | Zero-division fillna(100) masks zero volatility | `loss == 0` and `gain == 0` (all prices constant over window) | `0/0` produces NaN, then `fillna(100)` returns RSI=100, falsely indicating extreme overbought | HIGH |
| 3.1.2 | Silently suppresses warnings | Any division by zero | `np.errstate(divide='ignore', invalid='ignore')` hides warnings; errors go undetected in production | MEDIUM |
| 3.1.3 | NaN in input propagates silently | Input contains NaN at position `i` | `close.diff()` at position `i+1` produces NaN; NaN then rolls through gain/loss; window of `window` consecutive NaNs results before recovery | LOW |

**Affected downstream factors:** All factors using `rsi()` including `RSI6Factor`, `RSI14Factor`, and any signal using RSI.

**Fix:** Replace `fillna(100)` with `fillna(50)` for the zero-volatility case, or explicitly check `loss == 0 and gain == 0`:
```python
with np.errstate(divide='ignore', invalid='ignore'):
    rs = gain / loss
    rsi_value = 100 - (100 / (1 + rs))
    # Zero volatility => neutral RSI of 50
    rsi_value = rsi_value.fillna(50)
    rsi_value = rsi_value.clip(0, 100)
```

---

### 3.2 Parkinson Volatility (window=20) — Severity: MEDIUM

**File:** `analysis_v2/factors/volatility_extended.py:39-50`

```python
hl_ratio = df['high'] / df['low']
hl_ratio = hl_ratio.replace(0, np.nan)
log_hl = np.log(hl_ratio) ** 2
result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
```

**Problems identified:**

| # | Issue | Trigger Condition | Behavior | Severity |
|---|-------|------------------|----------|----------|
| 3.2.1 | `high / low` can overflow | `low` = 1e-308, `high` = 1e308 | `hl_ratio` becomes `inf`; `np.log(inf)` = `inf`; rolling mean = `inf`; result = `inf` | MEDIUM |
| 3.2.2 | `high == low` produces NaN | Trading day with no price range (e.g., suspension) | `hl_ratio = 1.0`; `log(1.0) = 0.0`; window of all `high == low` gives rolling mean = 0; `sqrt(0)` = 0 (acceptable) but produces `NaN` if `log_hl` is `NaN` from `high/0` | MEDIUM |
| 3.2.3 | No protection against `low = 0` | Stock with `low = 0` (suspended, penny stock) | `high / 0` = `inf` (if `high > 0`) or `NaN` (if `high = 0`); `.replace(0, np.nan)` does NOT catch `inf` results from division | MEDIUM |

**Fix:**
```python
hl_ratio = df['high'] / df['low'].replace(0, np.nan)
hl_ratio = hl_ratio.replace([np.inf, -np.inf], np.nan)
log_hl = np.log(hl_ratio.clip(lower=1e-15)) ** 2
```

---

### 3.3 Garman-Klass Volatility (window=20) — Severity: MEDIUM

**File:** `analysis_v2/factors/volatility_extended.py:59-76`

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

**Problems identified:**

| # | Issue | Trigger Condition | Behavior | Severity |
|---|-------|------------------|----------|----------|
| 3.3.1 | `close / open` division by zero | `open = 0` | `co_ratio = inf`; `np.log(inf) = inf`; `gk` contains `inf`; rolling mean = `inf`; final result = `inf` | MEDIUM |
| 3.3.2 | Negative `gk` values masked by clip | Volatile market where close-open range dominates high-low range | `gk` can be negative; `.clip(lower=0)` silently converts to 0, losing the signal that the GK estimator has broken down | LOW |
| 3.3.3 | Same division-by-zero gap as Parkinson | `low = 0` or `open = 0` | Same issue as 3.2.3; `.replace(0, np.nan)` only catches exact zeros in `hl_ratio`/`co_ratio` after division, not `inf` results | MEDIUM |

---

### 3.4 CCI (Commodity Channel Index) — Severity: HIGH

**File:** `analysis_v2/factors/momentum.py:124-128` and `analysis_v2/indicators.py:259-281`

```python
tp = (high + low + close) / 3
tp_mean = tp.rolling(window=window).mean()
tp_mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
return (tp - tp_mean) / (0.015 * tp_mad.replace(0, np.nan))
```

**Problems identified:**

| # | Issue | Trigger Condition | Behavior | Severity |
|---|-------|------------------|----------|----------|
| 3.4.1 | MAD can be zero when all TP values identical | Identical high/low/close over the entire window (e.g., suspended stock) | `tp_mad = 0`; denominator = `0 * 0.015 = 0`; division produces `NaN` (mitigated by `.replace(0, np.nan)`) | MEDIUM |
| 3.4.2 | `tp_mad.replace(0, np.nan)` uses exact equality | MAD = 1e-20 (near-zero but not exactly zero) | CCI value = `(tp - tp_mean) / (0.015 * 1e-20)` ≈ `1e18` — produces enormous but finite values that look valid | HIGH |
| 3.4.3 | No protection against inf in input | `high = inf` or `low = -inf` | `tp = inf`; `tp_mad = inf`; CCI = `NaN` or propagates `inf` | LOW |

**Fix:**
```python
tp_mad_safe = tp_mad.replace(0, np.nan)
# Also handle near-zero MAD
tp_mad_safe = tp_mad_safe.where(tp_mad_safe > 1e-12, np.nan)
return (tp - tp_mean) / (0.015 * tp_mad_safe)
```

---

### 3.5 Sharpe Ratio (window=20/60/120) — Severity: LOW

**File:** `analysis_v2/factors/risk.py:826-880`

```python
returns = df['close'].pct_change()
rf = 0.03
ann_mean = returns.rolling(window=20).mean() * 252
ann_std = returns.rolling(window=20).std() * np.sqrt(252)
ann_std_safe = ann_std.replace(0, np.nan)
result = (ann_mean - rf) / ann_std_safe
```

**Problems identified:**

| # | Issue | Trigger Condition | Behavior | Severity |
|---|-------|------------------|----------|----------|
| 3.5.1 | `std = 0` handled by `replace(0, np.nan)` | All returns identical over window | `ann_std = 0`; `replace(0, np.nan)` converts to NaN; result = NaN (acceptable behavior) | LOW |
| 3.5.2 | Near-zero std not handled | Returns differ by 1e-15 | `ann_std ≈ 1e-15 * sqrt(252) ≈ 1.6e-14`; division produces `~1e12` — enormous Sharpe ratios | MEDIUM |
| 3.5.3 | Risk-free rate `rf = 0.03` is hardcoded | Different market environments | Not a numerical bug, but the constant `0.03` as an annual rate compared to daily annualized mean is conceptually inconsistent (3% annual vs daily mean * 252) | LOW |

---

### 3.6 BIAS (G乖离率) — Severity: MEDIUM

**File:** `analysis_v2/indicators.py:468-480` and `analysis_v2/factors/technical.py:553-669`

```python
ma_val = ma(df['close'], window)
result = (df['close'] - ma_val) / ma_val * 100
```

**Problems identified:**

| # | Issue | Trigger Condition | Behavior | Severity |
|---|-------|------------------|----------|----------|
| 3.6.1 | No protection against `ma_val = 0` | All close prices are zero | Division by zero produces `NaN` or `inf` (pandas behavior); no `.replace(0, np.nan)` guard exists in the indicator version | HIGH |
| 3.6.2 | Technical.py BIAS factors also lack protection | Same as above | `technical.py` BIAS factors call `ma()` then divide directly without safeguards | HIGH |
| 3.6.3 | Near-zero MA amplifies tiny differences | Prices ~1e-15 | `ma_val ≈ 1e-15`; `(close - ma) / ma` amplifies floating-point noise by 1e15 | MEDIUM |

**Fix for indicators.py:**
```python
def bias(close: pd.Series, window: int) -> pd.Series:
    ma_window = ma(close, window)
    ma_safe = ma_window.replace(0, np.nan)
    return (close - ma_safe) / ma_safe * 100
```

---

### 3.7 Log Return (period=1/5) — Severity: MEDIUM

**File:** `analysis_v2/factors/return_derived.py:14-45`

```python
result = np.log(df['close'] / df['close'].shift(1))
```

**Problems identified:**

| # | Issue | Trigger Condition | Behavior | Severity |
|---|-------|------------------|----------|----------|
| 3.7.1 | `log(0)` when price = 0 | `close[i] = 0` or `close[i-1] = 0` | `0/x = 0` or `x/0 = inf`; `np.log(0) = -inf`, `np.log(inf) = inf` — produces inf without any handling | HIGH |
| 3.7.2 | `log(negative)` when prices go negative | `close < 0` (delisted stock with negative settlement value) | `np.log(negative)` = `NaN` with runtime warning | LOW |
| 3.7.3 | NaN propagation from shift | First element or NaN at position `i` | `close.shift(1)` at index 0 = NaN; `close/NaN = NaN`; `np.log(NaN) = NaN` — expected behavior, no issue | LOW |

**Fix:**
```python
price_ratio = df['close'] / df['close'].shift(1)
price_ratio = price_ratio.replace([0, np.inf, -np.inf], np.nan)
result = np.log(price_ratio.clip(lower=1e-15))
```

---

### 3.8 MFI (Money Flow Index) — Severity: HIGH

**File:** `analysis_v2/indicators.py:368-395`

```python
tp = (high + low + close) / 3
mf = tp * volume
positive_mf = mf.where(tp > tp.shift(1), 0).rolling(window=window).sum()
negative_mf = mf.where(tp < tp.shift(1), 0).rolling(window=window).sum()
mfi_value = 100 - (100 / (1 + positive_mf / negative_mf))
```

**Problems identified:**

| # | Issue | Trigger Condition | Behavior | Severity |
|---|-------|------------------|----------|----------|
| 3.8.1 | Division by `negative_mf = 0` | All price changes are positive over window (no down days) | `positive_mf / 0 = inf`; `100 / (1 + inf) = 0`; `100 - 0 = 100` — returns MFI=100 which is technically correct but relies on `inf` arithmetic | MEDIUM |
| 3.8.2 | Both `positive_mf = 0` and `negative_mf = 0` | All prices identical over window | `0/0 = NaN`; `100 / (1 + NaN) = NaN`; result = `NaN` (no handling) | HIGH |
| 3.8.3 | `volume = 0` causes `mf = 0` | No trading volume | Both `positive_mf = 0` and `negative_mf = 0`; same as 3.8.2 | MEDIUM |

**Fix:**
```python
mf_ratio = positive_mf / negative_mf.replace(0, np.nan)
mf_ratio = mf_ratio.fillna(1.0)  # When both are 0, neutral = 50
mfi_value = 100 - (100 / (1 + mf_ratio))
```

---

## 4. Cross-Cutting Issues

### 4.1 Inconsistent Divide-by-Zero Handling

Different factors use different approaches, creating inconsistent behavior:

| Approach | Used By | Behavior |
|----------|---------|----------|
| `.replace(0, np.nan)` | Parkinson, GK, Sharpe, CCI, VWAP | NaN on exact zero |
| `np.errstate(divide='ignore')` | RSI, `safe_divide` | Silent suppression |
| No protection | BIAS (indicators.py), Log Return | Unhandled inf/NaN |
| `np.where(denom == 0, fallback, value)` | KDJ (returns 50) | Explicit fallback |

**Recommendation:** Standardize on a single pattern, such as the existing `safe_divide()` utility in `core/utils.py`, applied consistently across all factors.

### 4.2 Near-Zero Denominators

All division-based factors share the problem that `.replace(0, np.nan)` only catches exact zeros, not near-zero values that produce numerically unstable results (e.g., CCI with MAD = 1e-20).

**Recommendation:** Add a threshold check: `denom.where(denom.abs() > EPS, np.nan)` where `EPS = 1e-12`.

### 4.3 Missing `np.errstate` Context

Most factors do not wrap potentially unstable operations in `np.errstate` context managers. This means:
- Runtime warnings are emitted to stderr (can flood logs)
- In some numpy configurations, warnings become errors

**Recommendation:** All factors should use `np.errstate(divide='ignore', invalid='ignore')` around division and log operations.

### 4.4 No Input Validation

No factor validates input data before computation. Factors assume:
- Prices are positive
- Volumes are non-negative
- High >= Low
- No NaN/inf in inputs

**Recommendation:** Add input validation at the factor base level (`FactorBase`) or in the pipeline.

---

## 5. Summary of Findings

| # | Factor | Issue | Severity | Trigger |
|---|--------|-------|----------|---------|
| 3.1.1 | RSI | `fillna(100)` masks zero volatility as overbought | **HIGH** | Identical prices over window |
| 3.2.1 | Parkinson | `high/low` overflow | MEDIUM | `low` very small, `high` very large |
| 3.2.3 | Parkinson | `low=0` not caught by `.replace(0, np.nan)` | MEDIUM | Suspended/penny stocks |
| 3.3.1 | GK | `close/open` division by zero | MEDIUM | `open = 0` |
| 3.4.2 | CCI | Near-zero MAD produces enormous values | **HIGH** | Nearly identical TP values |
| 3.5.2 | Sharpe | Near-zero std amplifies noise | MEDIUM | Identical returns within tolerance |
| 3.6.1 | BIAS | No `ma_val = 0` protection (indicators.py) | **HIGH** | All prices zero |
| 3.7.1 | Log Return | `log(0)` produces `-inf` | MEDIUM | Price = 0 |
| 3.8.2 | MFI | Both positive_mf and negative_mf = 0 | **HIGH** | Zero volume or identical prices |

### Severity Distribution

| Severity | Count |
|----------|-------|
| **HIGH** | 4 |
| MEDIUM | 7 |
| LOW | 5 |

---

## 6. Recommended Fixes

### 6.1 Immediate (HIGH severity)

1. **RSI fillna fix:** Change `fillna(100)` to `fillna(50)` for the zero-volatility case.
2. **CCI near-zero MAD:** Add threshold check for MAD < 1e-12.
3. **BIAS zero MA:** Add `.replace(0, np.nan)` to `ma_val` in `indicators.py`.
4. **MFI both-zero handling:** Add `.fillna(1.0)` fallback for `mf_ratio`.

### 6.2 Short-term (MEDIUM severity)

5. **Standardize division safety:** Apply `safe_divide()` or equivalent pattern to all division operations.
6. **Add np.errstate wrapping:** Wrap all division and log operations.
7. **Inf/NaN input sanitization:** Sanitize inputs at the start of each factor.

### 6.3 Long-term

8. **Input validation layer:** Add validation in `FactorBase` or the pipeline.
9. **Numerical testing CI:** Add automated numerical stability tests to CI pipeline.
10. **Consistent EPS constant:** Define a project-wide `NUMERICAL_EPS = 1e-12` constant.

---

## 7. Appendix: Factors Not Audited But Worth Reviewing

The following factors also involve numerical sensitivity but were not included in this audit due to scope:

| Factor | Concern |
|--------|---------|
| `volatility_20/60/120/250` | `std()` on identical returns = 0; no explicit handling needed but worth documenting |
| `variance_20/60/120` | Same as volatility |
| `skewness_20/60/120` | `skew()` requires n >= 3; can produce NaN for small windows |
| `kurtosis_20/60/120` | `kurt()` requires n >= 4; highly sensitive to outliers |
| `eigenvalue_decomposition` (risk.py) | Division by `eigenvalues.sum()` when all eigenvalues = 0 |
| `factor_risk_analysis` (risk.py) | Division by `portfolio_vol` when portfolio_vol = 0 |
| `downside_risk` (volatility_extended.py) | `negative.std()` when < 2 negative returns |
| `ATRNorm` (volatility_extended.py) | `atr / close` when close = 0 |
| `TRIX` (momentum.py) | `(tr3 - tr3.shift(1)) / tr3.shift(1)` when tr3.shift(1) = 0 |
| `CR20` (momentum.py) | `rise_sum / fall_sum` when fall_sum = 0 |
