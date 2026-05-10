# Edge Case Tests Report — 2026-05-10

## 1. Selected Test Angles and Rationale

Three angles were selected from the pool of unconventional inputs, chosen to complement existing test coverage (which already covers concurrency, API contracts, GS Quant factor edge cases, and basic indicator math):

| # | Angle | Rationale |
|---|-------|-----------|
| 1 | **All-NaN input** to every major indicator | Existing tests use realistic OHLCV data. No test verifies what happens when the input series is entirely NaN — a realistic scenario when upstream data fetching returns empty results. |
| 2 | **Volume ≡ 0** edge case (MFI, OBV, vol_ratio, VWMA) | Volume = 0 occurs near futures delivery, pre-auction bars, or illiquid stocks. Existing tests use non-zero volumes. This exercises the divide-by-zero pathways in MFI's typical money flow ratio, OBV's accumulation, and VWMA's weight-sum. |
| 3 | **VaR on constant / near-constant prices** | VaR uses a rolling quantile on log-returns. When all returns are identical (single unique value), `quantile(0.05)` is mathematically undefined. The implementation has a `_safe_quantile` guard, but callers may not handle the resulting NaN correctly. |

## 2. Test Cases Summary

### Test Class `TestIndicatorsWithAllNaNInput` (11 tests)

Covers: `ma`, `ema`, `rsi`, `macd`, `boll`, `atr`, `mfi`, `obv`, `var_95`, `volatility`, `adx`

Each indicator was fed a 50-element all-NaN series and checked for:
- No exception raised
- Output is entirely NaN

**Result**: 9 passed, **2 failed**.

- `test_mfi_all_nan` — **FAILED**: MFI returned `50.0` for bars 13–49 instead of NaN. This is a silent wrong-answer bug: when all four OHLCV inputs are NaN, the typical price computation produces NaN, but MFI somehow computes a valid 50.0 output. This could cause live systems to act on phantom signals from missing data.
- `test_obv_all_nan` — **FAILED**: OBV returned `0.0` at index 0 (should be NaN or 0?), then NaN for the rest. The first bar carries a non-NaN value of 0.0 even when close is NaN, which is a data-integrity issue — OBV cannot distinguish "no data" from "zero volume on first bar."

### Test Class `TestVolumeZeroEdgeCases` (4 tests)

Covers: `mfi` (all-zero volume), `obv` (zero volume), `vol_ratio` (mixed zero-volume bars), `vwma` (zero volume window)

**Result**: 4 passed, 0 failed. All zero-volume pathways handled gracefully — no inf values, results stay within [0, 100] bounds or return NaN as appropriate.

### Test Class `TestVaROnConstantPrices` (3 tests)

Covers: `var_95` on constant-price series, window larger than series, single-unique-value returns

**Result**: 3 passed, 0 failed. VaR correctly returns all-NaN in all three degenerate scenarios; no inf leakage.

## 3. Bugs Discovered

### Bug 1: MFI silently returns 50.0 on all-NaN input (HIGH severity)

**Location**: `analysis_v2/indicators/indicators.py` — `mfi` function

**Description**: When all four inputs (high, low, close, volume) are NaN, MFI produces the value `50.0` for every bar from index 13 onward. A value of 50.0 in MFI (range 0–100) represents neutral money flow — indistinguishable from real data. This means the indicator cannot signal "data missing" and will silently propagate misleading signals to downstream portfolio or risk systems.

**Root cause** (inferred): The internal computation of typical price `=(high+low+close)/3` propagates NaN, but somewhere in the windowed calculation the NaN is being bypassed, OR the raw money flow values are all NaN/0 which produces 50% in the MFI ratio formula `100 - (100 / (1 + positive MF / negative MF))`. When both positive and negative money flow are NaN or 0, the denominator becomes `1 + (0/0)` → with NaN-handling, this could resolve to 50.0.

**Expected behavior**: MFI should return NaN throughout when all inputs are NaN.

**Suggested fix**: Add a guard at the top of `mfi`: if the input series are all NaN or all zero, return a Series filled with NaN immediately, rather than allowing the rolling computation to produce 50.0.

### Bug 2: OBV returns non-NaN value 0.0 at first bar when close is NaN (MEDIUM severity)

**Location**: `analysis_v2/indicators/indicators.py` — `obv` function

**Description**: When `close` is all NaN (and volume is non-zero), OBV's first element is `0.0` instead of NaN. This breaks the invariant that all-NaN input → all-NaN output, and could be confused with a legitimate zero-volume OBV reading.

**Root cause** (inferred): OBV initializes with `obv = pd.Series([0], index=[close.index[0]])` explicitly, regardless of whether `close[0]` is NaN. This is intentional per the OBV formula definition (first bar's OBV = 0 by convention), but it means the function cannot distinguish "first bar has no data" from "first bar legitimately has zero cumulative volume."

**Expected behavior**: OBV on all-NaN closes should return all NaN, or at minimum the caller should know that 0.0 at index 0 is not a meaningful value when close is NaN.

**Suggested fix**: Before OBV accumulation, check if `close.iloc[0]` is NaN; if so, return all NaN (or prepend NaN and start accumulation from index 1).

## 4. Code Weakness Analysis

### Weakness 1: No consistent "all-NaN input → all-NaN output" contract

Most indicators accept NaN gracefully through pandas rolling/window operations. However, MFI and OBV deviate: MFI produces spurious 50.0, OBV produces a non-NaN first element. There is no centralized test or contract enforcing that all indicator functions propagate NaN cleanly when input is entirely NaN.

### Weakness 2: MFI internal division-by-zero pathway not explicitly guarded

MFI computes `positive_money_flow / negative_money_flow` inside the window. When both are zero or NaN (all flat bars or all-NaN input), this ratio is `0/0` → `nan`, which should propagate. However, the observed `50.0` output suggests an intermediate path that resolves this to `1.0`, yielding `100 - (100 / (1 + 1)) = 50`. The code lacks an explicit guard for the all-NaN case.

### Weakness 3: VaR's `_safe_quantile` is well-guarded but the guard is not tested end-to-end

The `_safe_quantile` function handles single-unique-value returns correctly, but the VaR test cases confirm this behavior only at the function level. Integration scenarios (e.g., calling VaR after a backend data outage that returns all-NaN) are not covered in existing tests.

## 5. Test Results Summary

| Test | Status | Notes |
|------|--------|-------|
| `test_ma_all_nan` | PASS | |
| `test_ema_all_nan` | PASS | |
| `test_rsi_all_nan` | PASS | |
| `test_macd_all_nan` | PASS | |
| `test_boll_all_nan` | PASS | |
| `test_atr_all_nan` | PASS | |
| `test_mfi_all_nan` | **FAIL** | MFI returns 50.0 on all-NaN input |
| `test_obv_all_nan` | **FAIL** | OBV returns 0.0 at first bar with NaN close |
| `test_var_95_all_nan` | PASS | |
| `test_volatility_all_nan` | PASS | |
| `test_adx_all_nan` | PASS | |
| `test_mfi_with_zero_volume_for_all_bars` | PASS | |
| `test_obv_with_zero_volume` | PASS | |
| `test_vol_ratio_with_zero_volume_bars` | PASS | |
| `test_vwma_with_zero_volume_in_window` | PASS | |
| `test_var_95_constant_prices_returns_nan` | PASS | |
| `test_var_95_returns_all_nan_when_window_too_large` | PASS | |
| `test_var_95_single_unique_value_returns_nan` | PASS | |

**Total: 18 tests | 16 passed, 2 failed**

## 6. Commands Used

```bash
# Test execution
cd /tmp/wt-edge-case-20260510-0008
python3 -m pytest tests/test_edge_case_20260510.py -v --override-ini="addopts="
```

## 7. Files Written

- `tests/test_edge_case_20260510.py` — 18 edge case tests (3 test classes)
- `docs/edge-case-tests-2026-05-10-0008.md` — this report
