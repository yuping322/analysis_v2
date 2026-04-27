# Numerical Stability & Precision Audit Report — Round 2

**Date:** 2026-04-28 16:00
**Task:** Scheduled numerical stability audit (stable) — second round
**Scope:** Static code analysis of factor calculation modules not covered in prior audits
**Prior Audit:** See `numerical-audit-2026-04-28-1500.md` and `numerical-audit-2026-04-28-1530.md`

---

## Executive Summary

This second round of auditing examined 10 factor/indicator modules in the `analysis_v2` codebase, focusing on files not thoroughly reviewed in prior rounds. The audit identified 4 HIGH severity issues, 3 MEDIUM severity issues, 3 LOW severity issues, and 2 informational findings.

**Key Findings by Severity:**

| Severity | Count | Description |
|----------|-------|-------------|
| HIGH | 4 | Division by zero producing inf without protection; `inf` propagation through log operations |
| MEDIUM | 3 | RuntimeWarnings from unguarded operations; near-zero denominator amplification |
| LOW | 3 | Extreme but finite results; hard-coded parameters |
| INFO | 2 | Design observations, not numerical bugs |

**Critical Pattern Discovered:** The pattern `a / b` followed by `.replace(0, np.nan)` does NOT catch division-by-zero `inf` results — the `replace` targets values that ARE 0, not values produced BY dividing by 0.

---

## Audited Factors

| # | Factor | File | Category | Risk Operations |
|---|--------|------|----------|-----------------|
| 1 | `parkinson_vol_20` | `volatility_extended.py:33` | volatility | Division, `log`, `sqrt` |
| 2 | `garman_klass_vol_20` | `volatility_extended.py:53` | volatility | Division, `log`, `sqrt`, `clip` |
| 3 | `downside_risk` | `volatility_extended.py:79` | volatility | `log`, rolling `.apply()` |
| 4 | `atr_norm` | `volatility_extended.py:14` | volatility | Division |
| 5 | `sharpe_ratio_20` | `risk.py:820` | risk_factors | Division, `replace(0, NaN)` |
| 6 | `log_return_1` | `return_derived.py:14` | return_derived | `log`, division |
| 7 | `degm` | `style_quality.py:127` | quality | Chain of `safe_divide` calls |
| 8 | `trix_5` | `momentum.py:513` | momentum | Triple EMA, division |
| 9 | `cr_20` | `momentum.py:199` | momentum | Rolling sum, division |
| 10 | `body_ratio` | `candlestick.py:14` | candlestick | Division, `.where()` |

---

## Detailed Findings

### Issue 1: ParkinsonVol20 — `inf` from `low = 0` not caught [Severity: HIGH]

**File:** `analysis_v2/factors/volatility_extended.py:46-49`

```python
hl_ratio = df['high'] / df['low']
hl_ratio = hl_ratio.replace(0, np.nan)  # ← Only replaces 0, not inf
log_hl = np.log(hl_ratio) ** 2
result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
```

**Problem:** When `low = 0`, `high / low` produces `inf`. The `.replace(0, np.nan)` does NOT catch this because the value is `inf`, not `0`. The `inf` flows through `log(inf) = inf`, `inf**2 = inf`, `sqrt(inf) = inf`, producing `inf` in the final output.

**Trigger conditions:**
- Stock with `low = 0` in raw data (suspended, delisted, or data error)
- Extreme forward-adjustment driving low to 0

**Impact:** `inf` values in volatility calculations corrupt rolling windows, cross-sectional rankings, and downstream factor neutralization.

**Recommended fix:**
```python
hl_ratio = df['high'] / df['low'].replace(0, np.nan)
hl_ratio = hl_ratio.replace([np.inf, -np.inf], np.nan)
```

---

### Issue 2: GarmanKlassVol20 — `inf` from `low = 0` or `open = 0` [Severity: HIGH]

**File:** `analysis_v2/factors/volatility_extended.py:66-75`

```python
hl_ratio = df['high'] / df['low']
co_ratio = df['close'] / df['open']
hl_ratio = hl_ratio.replace(0, np.nan)  # ← Same bug as Parkinson
co_ratio = co_ratio.replace(0, np.nan)
```

**Problem:** Same as Issue 1, affecting both `high/low` and `close/open` ratios. The `clip(lower=0)` on line 74 protects against negative values before `sqrt` but does NOT eliminate `inf`.

**Recommended fix:**
```python
hl_ratio = df['high'] / df['low'].replace(0, np.nan)
co_ratio = df['close'] / df['open'].replace(0, np.nan)
hl_ratio = hl_ratio.replace([np.inf, -np.inf], np.nan)
co_ratio = co_ratio.replace([np.inf, -np.inf], np.nan)
```

---

### Issue 3: ATRNorm — Bare division by close price [Severity: HIGH]

**File:** `analysis_v2/factors/volatility_extended.py:29`

```python
result = atr_val / df['close']  # ← No protection
```

**Problem:** When `close = 0`, bare division produces `inf`. No `.replace()`, no `safe_divide()`, no `np.errstate` context.

**Recommended fix:**
```python
result = safe_divide(atr_val, df['close'])
```

---

### Issue 4: LogReturn1 — `inf` from extreme or zero price ratios [Severity: HIGH]

**File:** `analysis_v2/factors/return_derived.py:27`

```python
result = np.log(df['close'] / df['close'].shift(1))  # ← No protection
```

**Problem:**
- `prev_close = 0` → `close / 0 = inf` → `log(inf) = inf`
- `close = 1e308`, `prev_close = 1e-308` → ratio overflows to `inf` → `log(inf) = inf`
- No `np.errstate` context to suppress warnings

**Recommended fix:**
```python
with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
    ratio = df['close'] / df['close'].shift(1)
    result = np.log(ratio)
    result = result.where(np.isfinite(result), np.nan)
```

---

### Issue 5: DownsideRisk — `inf` in log returns affects rolling computation [Severity: MEDIUM]

**File:** `analysis_v2/factors/volatility_extended.py:92`

```python
returns = np.log(df['close'] / df['close'].shift(1))
```

**Problem:** The `inf` values from `log(inf)` are not `< 0`, so they are excluded from the downside calculation. However, `inf` values in the rolling window can cause `.std()` to return NaN unpredictably. The underlying `_downside_std` function doesn't explicitly filter `inf` values.

**Recommended fix:** Add explicit inf filtering:
```python
returns = np.log(df['close'] / df['close'].shift(1))
returns = returns.replace([np.inf, -np.inf], np.nan)
```

---

### Issue 6: TRIX5 — RuntimeWarning from zero shifted EMA [Severity: MEDIUM]

**File:** `analysis_v2/factors/momentum.py:528`

```python
result = (tr3 - tr3.shift(1)) / tr3.shift(1) * 100  # ← No protection
```

**Problem:** When all prices are zero, `tr3 = 0`, and `0 / 0` produces `NaN` with a `RuntimeWarning`. For near-zero prices, division amplifies floating-point noise.

**Recommended fix:**
```python
prev_tr3 = tr3.shift(1).replace(0, np.nan)
result = (tr3 - prev_tr3) / prev_tr3 * 100
```

---

### Issue 7: ParkinsonVol20 — Near-zero `low` amplification [Severity: MEDIUM]

**File:** `analysis_v2/factors/volatility_extended.py:46`

**Problem:** When `low = 1e-15` and `high = 100`, `hl_ratio = 1e17`, `log(1e17) ≈ 39`. This is technically valid but can produce volatility estimates orders of magnitude larger than normal. For penny stocks with `low ≈ 1e-10`, the amplification is severe.

**Recommended fix:** Add a minimum threshold check or use `safe_divide` with a near-zero cutoff.

---

### Issue 8: LogReturn1 — Extreme but finite results [Severity: LOW]

**Problem:** `close = 1e-308`, `prev_close = 1e308` → ratio ≈ `1e-616` → `log(ratio) ≈ -1417`. Valid but extreme. May cause issues in downstream statistical operations.

**Recommended fix:** Consider clipping log returns to a reasonable range (e.g., ±10) after computation.

---

### Issue 9: DEGM — Large values when margin ≈ 0 [Severity: LOW]

**File:** `analysis_v2/factors/style_quality.py:156`

```python
result = safe_divide(gross_margin, gross_margin_last_year) - 1
```

**Problem:** When `gross_margin ≈ 0` and `gross_margin_last_year` is small but non-zero, the ratio can be extremely large. `safe_divide` handles exact zeros correctly but not near-zeros.

---

### Issue 10: BodyRatio — Near-zero amplitude amplification [Severity: LOW]

**File:** `analysis_v2/factors/candlestick.py:29`

```python
amplitude = amplitude.where(amplitude > 0, np.nan)
result = body / amplitude
```

**Problem:** When `high ≈ low` but not exactly equal, amplitude is very small and the ratio becomes very large. The `.where()` only protects against exactly zero.

---

### Informational: SharpeRatio20 — Hardcoded risk-free rate [Severity: INFO]

**File:** `analysis_v2/factors/risk.py:833`

```python
rf = 0.03  # Hardcoded 3%
```

**Observation:** The risk-free rate is hardcoded. This is a design concern, not a numerical bug.

---

### Informational: CR20 — Well-protected [Severity: INFO]

**File:** `analysis_v2/factors/momentum.py:215`

```python
result = rise.rolling(window=n).sum() / fall.rolling(window=n).sum().replace(0, np.nan) * 100
```

**Observation:** This factor correctly handles zero denominator. No action needed.

---

## Systemic Patterns

### Pattern 1: `.replace(0, np.nan)` does NOT catch division-by-zero `inf`

**Affected:** `parkinson_vol_20`, `garman_klass_vol_20`

```python
# BROKEN: replace(0, np.nan) catches 0, not inf from division by 0
hl_ratio = df['high'] / df['low']
hl_ratio = hl_ratio.replace(0, np.nan)

# CORRECT: Replace zero BEFORE division
hl_ratio = df['high'] / df['low'].replace(0, np.nan)

# OR: Replace inf AFTER division
hl_ratio = hl_ratio.replace([np.inf, -np.inf], np.nan)
```

### Pattern 2: Bare division without protection

**Affected:** `atr_norm`, `log_return_1`, `trix_5`

Several factors use the `/` operator directly without `safe_divide()`, `.replace()`, or `np.errstate`.

### Pattern 3: No `np.errstate` contexts anywhere

No factor wraps numerical operations in `np.errstate` contexts. RuntimeWarnings for divide-by-zero and overflow are emitted to logs silently.

---

## Recommended Fixes by Priority

### P0 — Immediate Fix

1. **ParkinsonVol20:** Replace zero before division + post-filter inf
2. **GarmanKlassVol20:** Same fix, applied to both ratios
3. **ATRNorm:** Use `safe_divide()`
4. **LogReturn1:** Wrap in `np.errstate` + post-filter

### P1 — Next Sprint

5. **DownsideRisk:** Add inf filtering after log computation
6. **TRIX5:** Use `.replace(0, np.nan)` or `safe_divide()`

### P2 — Schedule for Review

7. **safe_divide:** Add near-zero denominator threshold
8. **DEGM:** Add magnitude warning for extreme ratio results
9. **BodyRatio:** Consider epsilon floor for amplitude

---

## Files Reviewed

| File | Lines | Key Operations |
|------|-------|----------------|
| `analysis_v2/factors/volatility_extended.py` | 199 | Division, log, sqrt, rolling |
| `analysis_v2/factors/risk.py` | 1064 | Division, rolling stats, regression |
| `analysis_v2/factors/return_derived.py` | 135 | Log, division |
| `analysis_v2/factors/style_quality.py` | 2532 | safe_divide chains, TTM calculations |
| `analysis_v2/factors/momentum.py` | 561 | EMA, rolling, division |
| `analysis_v2/factors/candlestick.py` | 125 | Division, .where() |
| `analysis_v2/factors/price_position.py` | 138 | Division, rolling apply |
| `analysis_v2/factors/volume.py` | 404 | Rolling stats, division |
| `analysis_v2/factors/northbound.py` | 135 | Diff, pct_change |
| `analysis_v2/factors/style_value.py` | 483 | safe_divide, log |
| `analysis_v2/core/utils.py` | 276 | safe_divide implementation |
| `tests/test_numerical_stability_20260427_audit.py` | 495 | Existing test coverage |
