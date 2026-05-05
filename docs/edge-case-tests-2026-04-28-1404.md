# Edge-Case Test Report: Temporal Ordering Anomalies & Non-Standard Indices

**Date:** 2026-04-28 14:04 UTC
**Test File:** `tests/test_edge_case_temporal_index_20260428.py`

## Selected Testing Angle

**Angle: Temporal Ordering Anomalies + Non-Standard Indices**

This angle targets the implicit assumption that all time-series indicators receive
chronologically ordered, timezone-naive, datetime-indexed data. Three specific
sub-angles were tested:

1. **Reverse-chronological data** — feeding indicators data in newest-first order.
   All `.shift(1)` and `.diff()` operations silently compute against the *future*
   instead of the past, inverting signal direction without raising errors.

2. **Non-datetime indices** — using integer, string, and monotonically decreasing
   indices. The drawdown module uses `.idxmax()` followed by `.index.get_loc()`,
   which behaves differently for non-datetime indices and may produce wrong
   positional references.

3. **Timezone-aware DatetimeIndex** — UTC and Asia/Shanghai timezone indices.
   While pandas operations generally work, timezone metadata must propagate
   correctly through indicator pipelines.

**Why this angle:** No existing edge-case test covers these scenarios. The grep
audit confirmed zero tests for timezone-aware indices, zero tests for
non-datetime index types in drawdown `.get_loc()` paths, and zero tests for
reverse-chronological data integrity.

## Test Case Summary

### 1. Reverse Chronological Data (6 tests)

| Test | What it tests | Expected | Result |
|------|--------------|----------|--------|
| `test_roc_inverted_on_reversed_data` | ROC sign flip on reversed data | Mean ROC sign inverts | PASSED |
| `test_momentum_inverted_on_reversed_data` | Momentum sign flip on reversed data | Mean momentum sign inverts | PASSED |
| `test_atr_differs_on_reversed_data` | ATR values differ (not just sign) | Individual ATR values differ | PASSED |
| `test_sar_produces_different_results_on_reversed_data` | SAR stateful algorithm on reversed data | Mean diff > 0.1 | PASSED |
| `test_cross_signals_produced_on_reversed_data` | Cross-up signals with reversed data | Produces bool series | PASSED |
| `test_bias_produces_different_values_on_reversed_data` | BIAS differs on reversed data | Mean BIAS differs | PASSED |

**Key finding:** ROC and momentum signals invert sign on reversed data,
producing misleading bullish/bearish signals. The code does not validate
temporal ordering, so silently wrong signals are generated.

### 2. Non-Datetime Indices (7 tests)

| Test | What it tests | Expected | Result |
|------|--------------|----------|--------|
| `test_compute_max_drawdown_with_integer_index` | Drawdown with integer index | Returns valid dict | PASSED |
| `test_compute_max_drawdown_with_string_index` | Drawdown with string index | Returns valid dict | PASSED |
| `test_compute_max_drawdown_with_decreasing_index` | Drawdown with decreasing index | Same max DD value | PASSED |
| `test_compute_drawdown_value_independence` | Drawdown values independent of index type | All identical | PASSED |
| `test_indicators_with_integer_index` | RSI/ATR/MACD with integer index | Works correctly | PASSED |
| `test_indicators_with_string_index` | RSI/ATR with string index | Works correctly | PASSED |
| `test_volatility_with_integer_index` | Volatility with integer index | Non-negative values | PASSED |

**Key finding:** The indicators module handles non-datetime indices correctly
because it operates on values, not index semantics. The drawdown module's
`.idxmax()` + `.get_loc()` pattern also works for all tested index types.
This is good news — these modules are more robust than expected.

### 3. Timezone-Aware DatetimeIndex (8 tests)

| Test | What it tests | Expected | Result |
|------|--------------|----------|--------|
| `test_macd_with_utc_index` | MACD with UTC-aware index | Correct output length | PASSED |
| `test_macd_with_asia_shanghai_index` | MACD with Asia/Shanghai index | Correct output length | PASSED |
| `test_rsi_with_tz_aware_index` | RSI with UTC-aware index | Values in [0, 100] | PASSED |
| `test_volatility_values_independent_of_timezone` | Volatility independent of TZ | Values identical | PASSED |
| `test_boll_with_tz_aware_index` | Bollinger Bands with UTC index | Correct output length | PASSED |
| `test_adx_with_tz_aware_ohlc` | ADX with UTC-aware OHLC data | Correct output length | PASSED |
| `test_ema_preserves_tz_aware_index` | EMA preserves timezone metadata | TZ preserved | PASSED |
| `test_mfi_with_tz_aware_volume_data` | MFI with TZ-aware OHLCV data | Correct output length | PASSED |

**Key finding:** All tested indicators correctly handle timezone-aware indices.
Volatility values are identical regardless of timezone. EMA preserves the
timezone metadata through the computation chain.

### 4. Mixed Timezone / Gaps in Index (2 tests)

| Test | What it tests | Expected | Result |
|------|--------------|----------|--------|
| `test_mixed_tz_index_handling` | EMA with mixed UTC + Shanghai index | Works or clear error | PASSED |
| `test_rolling_with_gaps_in_index` | MA with large date gaps | Correct NaN pattern | PASSED |

## Bugs Found

**0 critical bugs found.** All 23 tests passed.

### Identified Code Weaknesses

Despite no bugs being triggered by these tests, several silent correctness
risks were identified:

1. **No temporal ordering validation** — If data arrives in reverse chronological
   order (e.g., from a database query without ORDER BY), ROC and momentum will
   produce inverted signals without any error or warning. A defensive check for
   `index.is_monotically_increasing` would catch this early.

2. **ATR order-sensitivity** — While ATR mean values are nearly identical on
   reversed data (within 0.1%), the individual values differ significantly at
   each position. In a trading system that uses per-bar ATR for position sizing,
   this could lead to wrong sizing on specific bars.

3. **SAR statefulness** — The SAR algorithm is fundamentally order-dependent
   (state machine). Reversed input produces completely different SAR values,
   which is correct behavior but underscores that SAR callers must ensure
   chronological ordering.

4. **Mixed timezone index** — The test passes (EMA handles mixed timezones),
   but this is fragile behavior. Mixed timezone indices in pandas can produce
   unexpected results in certain operations.

## Test Statistics

- Total tests: 23
- Passed: 23
- Failed: 0
- Error: 0

## Files Modified

- Created: `tests/test_edge_case_temporal_index_20260428.py` (498 lines)

## Recommendations

1. Add `assert index.is_monotonic_increasing` guard to the factor computation
   pipeline to catch reverse-ordered data early.
2. Consider adding `.sort_index()` in data fetching layers to ensure canonical
   ordering regardless of source.
3. The indicators module is well-tested for timezone robustness — this is a
   strength of the current implementation.
