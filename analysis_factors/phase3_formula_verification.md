# Phase 3: Formula Verification for Directly-Mapped Factors

> Verification date: 2026-05-07
> Source files: `batch_compute.py`, `indicators.py`, `computer.py`

---

## Verification Table

| Factor | Our Formula | Window(s) | `min_periods` | Div/0 Handling | Code Location | Commercial Formula | Status |
|--------|-----------|-----------|---------------|----------------|--------------|-------------------|--------|
| **MA5~MA120** | `SMA(close, w)` = `close.rolling(w).mean()` | 5,10,20,60,120 | `None` (defaults to `w`) | N/A (SMA ≠ 0) | `batch_compute.py:104-105`, `indicators.py:28` | Same SMA(close,w) — but commercial has `MAC*` as SMA/close ratio, not raw SMA | ⚠️ Formula matches standard SMA; commercial uses ratio form |
| **EMA5~EMA26** | `EMA(close, w)` = `close.ewm(span=w, adjust=True).mean()` | 5,12,26 | N/A (EWM) | N/A | `indicators.py:42`, `batch_compute.py:116-118` | `EMA(close, w)` | ✅ Standard EMA, adjust=True |
| **EMAC5~EMAC120** | `EMA(close, w) / close` with `adjust=False` | 10,12,20,26,60,120 (`emac_5` not in batch loop) | N/A | Close=0 → NaN (implicit from division) | `computer.py:627-629` | `EMA(close, w) / close` (ratio form) | ✅ Formula matches; ⚠️ note `adjust=False` vs `ema()` function's `adjust=True`; ⚠️ `emac_5` not computed in batch loop |
| **BIAS5~BIAS60** | `(C - SMA(C,w)) / SMA(C,w) * 100` | 5,10,20,60 | `None` | `ma_window.replace(0, np.nan)` | `indicators.py:499-500`, `batch_compute.py:399-401` | Same formula | ✅ Standard BIAS; ~3-5% value diff from data source |
| **ROC6~ROC120** | `(C - C.shift(w)) / C.shift(w) * 100` | 6,12,20,60,120 | N/A | `close_shifted==0 → np.nan` | `indicators.py:514-516`, `batch_compute.py:220-222` | Same formula | ✅ Standard ROC |
| **CCI10~CCI88** | `(TP - SMA(TP,w)) / (0.015 × MAD(TP,w))`, TP=(H+L+C)/3 | 10,15,20,88 | `None` | `md.replace(0, np.nan)` | `indicators.py:292-299`, `batch_compute.py:309-312` | Same formula | ✅ Standard CCI; MAD = mean absolute deviation |
| **ATR6** | `SMA(TR, 6)` where TR=max(H-L, \|H-C₁\|, \|L-C₁\|) | 6 | `None` | None | `indicators.py:317-321`, `batch_compute.py:241-244` | `EMA(TR, 6)` | ❌ SMA vs EMA mismatch; doc also claims ours is normalized (code shows raw SMA(TR)) |
| **ATR14** | `SMA(TR, 14)` | 14 | `None` | None | Same as above | `EMA(TR, 14)` | ❌ Same SMA vs EMA mismatch |
| **VOL5~VOL240** | `SMA(volume, w)` — uses `turnover_rate` if available, else `volume` | 5,10,20,60,120,240 | **`min_periods=1`** | None | `computer.py:458-461` | `SMA(volume, w)` | ⚠️ `min_periods=1` differs from standard `min_periods=None` (=w); data source fallback |
| **VROC6/VROC12** | `(vol - vol.shift(w)) / vol.shift(w) * 100` | 6,12 | N/A | `shifted.replace(0, np.nan)` | `computer.py:479-482` | Same | ✅ |
| **VSTD10/VSTD20** | `std(volume, w)` with `min_periods=2` | 10,20 | **`min_periods=2`** | N/A | `computer.py:473-476` | `std(volume, w)` | ⚠️ pandas default `ddof=1` (sample std); commercial may use `ddof=0` |
| **DAVOL5/10/20** | `SMA(vol,w) / SMA(vol,120)`, both with `min_periods=1` | 5,10,20 | **`min_periods=1`** for both | `tr_ma_120.replace(0, np.nan)` | `computer.py:463-470` | `SMA(vol,w) / SMA(vol,120)` | ⚠️ `min_periods=1` on both numerator and denominator |
| **TVMA6/TVMA20** | `SMA(amount, w)` with `min_periods=1` | 6,20 | **`min_periods=1`** | None | `computer.py:499-501` | `SMA(amount, w)` | ⚠️ `min_periods=1` vs standard |
| **TVSTD6/TVSTD20** | `std(amount, w)` with `min_periods=2` | 6,20 | **`min_periods=2`** | N/A | `computer.py:502-504` | `std(amount, w)` | ⚠️ Same ddof concern as VSTD |
| **Aroon Up/Down 25** | `(25 - days_since_25d_high) / 25 * 100` (argmax/argmin on rolling) | 25 | N/A (rolling apply) | NaN if len < w | `pool.py:194-200` | Same formula | ✅ (noted `arron` vs `aroon` spelling diff in doc) |

---

## Detailed Notes

### 1. EMA `adjust` Flag

| Context | `adjust` |
|---------|---------|
| `indicators.py:42` — `ema()` function | `adjust=True` |
| `computer.py:628` — `emac_*` batch computation | `adjust=False` |

The standalone `ema()` function uses `adjust=True` (pandas default, adjusts weights for finite series length). The actual `emac_*` computation uses `adjust=False` (standard recursive formula `EMA = α×price + (1-α)×prev_EMA`). Most financial libraries (TA-Lib, etc.) use the recursive formula (`adjust=False`). The difference diminishes as series length grows.

**Impact**: The `emac_*` values match the commercial standard. The `ema_*` values (from `compute_ema` → `ema()`) may differ slightly in early periods.

### 2. `min_periods=1` Issue

Several volume factors use `min_periods=1`, causing them to produce values immediately (from day 1) rather than waiting for a full window. This affects:

| Factor | Our `min_periods` | Standard `min_periods` | Impact |
|--------|-------------------|----------------------|--------|
| `vol_5`~`vol_240` | 1 | `None` (=window) | Early values are short-window averages, diverging from standard |
| `davol_5/10/20` | 1 (both MA components) | `None` | Same issue |
| `tvma_6/20` | 1 | `None` | Same issue |

**Recommendation**: If commercial data uses standard SMA (full window), early-period values will differ. For production use with sufficient history (>240 bars), the impact is limited to the first few rows.

### 3. ATR: SMA vs EMA Mismatch

Our `atr()` function uses `ma(tr, window)` = `SMA(TR, w)`. The commercial definition uses `EMA(TR, w)`. These produce systematically different values:

- SMA(TR, 14): equal weight on all 14 TR values
- EMA(TR, 14): exponentially decaying weights, more responsive to recent TR

**Impact**: Values will differ. Need to add EMA-based ATR variant to match commercial.

### 4. VSTD/TVSTD: ddof Ambiguity

Both use `pandas rolling.std()` which defaults to `ddof=1` (sample standard deviation, divides by n-1). If the commercial source uses `ddof=0` (population std, divides by n), values will differ by a factor of √(n/(n-1)) ≈ 1.05x for n=20.

### 5. Potential Late-Binding Bug in `compute_ma`

In `batch_compute.py:103-106`:
```python
for w in windows:
    result[f"ma_{w}"] = df.groupby("symbol")[price_col].transform(
        lambda x: ma(x, w)    # w captured by closure
    )
```
`pandas.transform` evaluates eagerly, so this works correctly. The lambda captures the current `w` at execution time during each loop iteration.

### 6. `emac_5` Gap

The batch computation loop at `computer.py:627` covers `w in [10, 12, 20, 26, 60, 120]`. `emac_5` is listed in factor names but is NOT computed in this loop. It may need a separate computation or the loop should include `w=5`. The mapping doc lists `EMA5` → `emac_5` as aligned, suggesting commercial expects this factor.

---

## Summary

| Status | Count | Factors |
|--------|-------|---------|
| ✅ Matches commercial | 6 | BIAS, ROC, CCI, VROC, Aroon, EMAC (adjust=False) |
| ⚠️ Minor difference (min_periods/ddof) | 5 | VOL, VSTD, DAVOL, TVMA, TVSTD |
| ❌ Formula mismatch | 1 (2 variants) | ATR (SMA vs EMA) |
| ⚠️ Gap in computation | 1 | `emac_5` not in batch loop |
