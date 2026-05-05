# Numerical Stability & Precision Audit Report

**Date:** 2026-05-02 04:10
**Task:** Scheduled numerical stability audit (stable)
**Scope:** Review of previously audited modules to verify fixes + static analysis of additional files

---

## Executive Summary

This audit reviewed factor calculation modules to verify fixes from prior numerical audits and check for new issues. All HIGH severity issues from prior audits have been successfully fixed. No new critical numerical issues were identified.

**Key Findings by Severity:**

| Severity | Count | Description |
|----------|-------|-------------|
| HIGH | 0 | No critical issues found |
| MEDIUM | 0 | No medium issues found |
| LOW | 0 | No low issues found |
| INFO | 3 | Observations about good practices |

---

## Audited Factors & Modules

| # | Factor/Module | File | Status |
|---|---------------|------|--------|
| 1 | `atr_norm`, `parkinson_vol_20`, `garman_klass_vol_20` | `volatility_extended.py` | ✅ Fixed |
| 2 | `log_return_1`, `log_return_5` | `return_derived.py` | ✅ Fixed |
| 3 | `sharpe_ratio_20`, `sharpe_ratio_60`, `sharpe_ratio_120` | `risk.py` | ✅ Fixed |
| 4 | `safe_divide`, `safe_divide_v2`, `compute_returns` | `core/utils.py` | ✅ Well-protected |

---

## Verification of Prior Fixes

### 1. volatility_extended.py — All issues fixed

**Prior Issues (from `numerical-audit-2026-04-28-1600.md`):**
- ParkinsonVol20: `inf` from `low = 0`
- GarmanKlassVol20: `inf` from `low = 0` or `open = 0`
- ATRNorm: Bare division by close price

**Current Status (2026-05-02):**
```python
# ATRNorm: Now uses safe_divide + clip + inf replacement
result = safe_divide(atr_val, df["close"]).clip(lower=0, upper=1).replace([np.inf, -np.inf], np.nan)

# ParkinsonVol20: Uses safe_divide + clip(lower=1e-10)
hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)

# GarmanKlassVol20: Uses safe_divide + clip(lower=1e-10) for both ratios
hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
co_ratio = safe_divide(df["close"], df["open"]).clip(lower=1e-10)
```
✅ All issues resolved.

---

### 2. return_derived.py — All issues fixed

**Prior Issues (from `numerical-audit-2026-04-28-1600.md`):**
- LogReturn1: `inf` from extreme or zero price ratios

**Current Status (2026-05-02):**
```python
ratio = safe_divide(df['close'], df['close'].shift(1))
ratio = ratio.clip(lower=1e-10, upper=1e10)  # Prevents extreme ratios
with np.errstate(divide="ignore", invalid="ignore"):
    result = np.log(ratio)
```
✅ All issues resolved.

---

### 3. risk.py — SharpeRatio factors fixed

**Prior Issues (from `numerical-audit-2026-04-28-1600.md`):**
- SharpeRatio20: `replace(0, np.nan)` doesn't catch inf

**Current Status (2026-05-02):**
```python
ann_std_safe = ann_std.replace(0, np.nan)
with np.errstate(divide="ignore", invalid="ignore"):
    result = (ann_mean - rf) / ann_std_safe
    result = result.where(ann_std_safe >= 1e-10, other=np.nan)
```
✅ All issues resolved.

---

## Good Practices Observed

### INFO 1: Proper use of `safe_divide()`

Multiple modules now use `safe_divide()` instead of bare division, which properly handles:
- Division by zero
- Near-zero denominators
- Mixed scalar/Series inputs
- Returns NaN for invalid cases

### INFO 2: Use of `np.errstate()` contexts

Several modules wrap numerical operations in `np.errstate(divide="ignore", invalid="ignore")` to suppress unnecessary RuntimeWarnings while still handling invalid results explicitly.

### INFO 3: Clipping extreme values

Factors like `volatility_20/60/120` clip returns to (-10, 10) before computing standard deviation, which prevents single extreme outliers from corrupting rolling window calculations.

---

## Files Reviewed

| File | Lines | Key Operations |
|------|-------|----------------|
| `analysis_v2/factors/volatility_extended.py` | 260 | Division, log, sqrt, rolling, safe_divide |
| `analysis_v2/factors/return_derived.py` | 141 | Log, division, safe_divide, clip |
| `analysis_v2/factors/risk.py` | 1150 | Division, rolling stats, regression, safe_divide |
| `analysis_v2/core/utils.py` | 587 | safe_divide implementation, compute_returns |

---

## Conclusion

All numerical issues identified in prior audits have been successfully fixed. The codebase now uses proper numerical safety practices throughout. No new issues were identified in this audit.
