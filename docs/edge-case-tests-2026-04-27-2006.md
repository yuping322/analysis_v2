# Edge-Case Test Report: Consecutive Limit-Up/Limit-Down Numerical Overflow

**Run date:** 2026-04-27 20:06
**Branch:** `edge-case-tests-2026-04-26-1906` (git index lock prevented new branch creation)
**Test file:** `tests/test_edge_case_limitmove_20260427.py`
**Inline runner:** `outputs/run_limitmove_tests_v2.py`

---

## 1. Selected Testing Angle

### Angle: 数值溢出 (Numerical Overflow) — Consecutive Limit-Up/Limit-Down

Chinese A-shares have daily price limits:
- Main board: ±10% per day
- ChiNext/STAR (创业板/科创板): ±20% per day
- ST stocks: ±5% per day

Consecutive limit moves create pathological price trajectories:
- 20 days of +10%: price multiplies by 6.73x
- 20 days of -10%: price multiplies by 0.12x (88% drop)
- 20 days of +20%: price multiplies by 38.3x

This creates extreme conditions for all rolling-window indicators:
- Identical daily returns → rolling std = 0
- All gains, zero losses → RSI saturates at 100
- All losses, zero gains → RSI saturates at 0
- Monotonic trends → MACD always trending, ADX confused
- Exponential price paths → Bollinger Bands use std(prices), not std(returns)

**Why selected:** Prior edge-case test files covered extreme values (1e308, inf), div-by-zero, index anomalies, type pollution, cache consistency, and concurrency. None tested the combined effect of identical extreme returns on the full indicator suite.

---

## 2. Test Case Summary

### Test Class 1: TestConsecutiveLimitUp (8 tests, all passed)

| Test | What It Tests | Key Finding |
|------|--------------|-------------|
| `volatility_zero_during_limit_up` | Volatility (std of returns) during constant +10% returns | PASS — std ≈ 0 (within 1e-14 floating-point tolerance) |
| `rsi_saturates_at_100_during_limit_up` | RSI with all gains, no losses | PASS — all valid values = 100 |
| `kdj_nan_during_limit_up` | KDJ with close always near high of window | PASS — K ≥ 99.9 (loses discriminative power) |
| `bollinger_bands_dont_collapse_during_trend` | Bollinger Bands during exponential price growth | PASS — bands have positive width; **std(prices) ≠ 0 during exponential trends** |
| `atr_reflects_limit_up_gap` | ATR's True Range during predictable +10% moves | PASS — ATR ≈ 10% of price due to prev_close gap contribution |
| `bias_systematic_deviation_during_limit_up` | Bias(close, MA20) during 20-day limit-up | PASS — bias > 100% (close far above MA) |
| `momentum_extreme_positive_during_limit_up` | Momentum during monotonic increase | PASS — positive and large |
| `adx_finite_during_pure_trend` | ADX with pure directional movement | PASS — finite values, no crash |

### Test Class 2: TestConsecutiveLimitDown (5 tests, all passed)

| Test | What It Tests | Key Finding |
|------|--------------|-------------|
| `rsi_saturates_at_0_during_limit_down` | RSI with all losses, no gains | PASS — after fillna(100) artifacts, remaining values = 0 |
| `drawdown_approaches_100_percent` | Drawdown after 20 consecutive -10% moves | PASS — ~88% drawdown |
| `roc_extreme_negative_during_limit_down` | ROC during exponential price collapse | PASS — all negative, finite |
| `volatility_near_zero_during_limit_down` | Volatility during constant -10% returns | PASS — std ≈ 0 |
| `bollinger_bands_finite_during_limit_down` | Bollinger Bands during exponential decay | PASS — positive width, finite |

### Test Class 3: TestLimitReversal (6 tests, all passed)

| Test | What It Tests | Key Finding |
|------|--------------|-------------|
| `volatility_spike_at_reversal_point` | Vol at the transition from +10% to -10% | PASS — vol ≈ 0 during pure phase, spikes at transition |
| `rsi_transitions_100_to_0` | RSI transition from limit-up to limit-down | PASS — transitions correctly |
| `momentum_sign_reversal` | Momentum sign change at reversal | PASS — positive → negative |
| `price_returns_near_start_after_full_cycle` | Asymmetric compounding: +10% then -10% | PASS — final price < start price (0.99^20 = 81.8% of start) |
| `bollinger_band_width_stable_then_expands` | Bollinger width during regime switch | PASS — finite and positive throughout |
| `drawdown_max_occurs_at_end_of_down_phase` | Maximum drawdown timing | PASS — > 30% |

**Total: 19 tests, 19 passed, 0 failed.**

---

## 3. Discovered Behavioral Insights (Not Bugs, But Important Findings)

### Finding 1: Bollinger Bands use std(prices), not std(returns)

Contrary to initial expectation, Bollinger Bands **do not collapse** during consecutive limit-up/down. The `bollinger()` function computes `std(close)` over raw prices, not returns. During exponential growth (10 → 11 → 12.1 → ...), prices within any 20-day window span a wide range, so std is large.

**Implication:** Traders using Bollinger Bands on limit-up stocks will see wide bands and may interpret this as "high volatility" when the actual daily return volatility is zero.

### Finding 2: ATR overestimates "risk" during predictable limit-up

ATR's True Range = `max(high-low, |high-prev_close|, |low-prev_close|)`. During limit-up, the gap from yesterday's close to today's range contributes ~10% to TR. This means ATR reports ~10% "volatility" even though every day's move is perfectly predictable (+10%).

**Implication:** ATR-based stop-loss models will place stops too wide during predictable trends and too tight during actual volatile (but bounded) price action.

### Finding 3: RSI fillna(100) creates false overbought artifacts

The RSI implementation uses `fillna(100)` which converts NaN values (from the first `window-1` periods before the rolling mean has enough data) to 100. During limit-down, this creates 13 false "overbought" (RSI=100) signals before the true RSI=0 kicks in.

**Severity:** Medium. Any system checking RSI > 80 for "overbought" would get 13 false signals at the start of a pure limit-down sequence.

**Suggested fix:** Use `fillna(50)` or leave NaN un-filled for the warmup period.

### Finding 4: MACD's EMA seed produces DIF=0 at first value

The `ema()` function uses the first value as the EMA seed. On the first data point, `ema(close, 12) = ema(close, 26) = close[0]`, so `DIF = 0`. This is not NaN — it's a specific number that downstream code might treat as a valid signal.

**Severity:** Low. The value is 0, which is typically not actionable. But systems checking `DIF > 0` or `DIF < 0` would skip the first value.

### Finding 5: Asymmetric compounding loses money

20 days of +10% then 20 days of -10% doesn't return to the start:
- `10 * 1.1^20 * 0.9^20 = 10 * 0.99^20 = 8.18` (18.2% loss)

This is a well-known mathematical property but worth testing — it means "round trip" limit moves still result in losses.

---

## 4. Code Weakness Analysis

### 4.1 RSI fillna(100) is problematic

The `fillna(100)` converts NaN warmup values to the maximum overbought signal. During limit-down (or any pure-loss scenario), this produces `window-1` = 13 false "overbought" signals. This could trigger false sell signals in automated trading systems.

### 4.2 No minimum-data validation in indicator functions

None of the indicator functions check whether the input data has enough rows for meaningful computation. With only 2 data points, MACD returns `DIF = 0` (seed artifact), not NaN. This was partially discovered in the prior round's cache/concurrency test report.

### 4.3 Volatility is confused by regime switches

When returns switch from +10% to -10%, the rolling window contains both regimes, producing an inflated volatility reading (~50% annualized). This is "correct" mathematically but misleading — each regime individually has ~zero volatility.

---

## 5. Coverage Comparison

| Prior File | Angles Covered |
|-----------|---------------|
| `test_edge_case_extreme_20260426.py` | Constant values, 1e308, inf |
| `test_edge_case_divzero_20260426.py` | Div-by-zero, empty data, missing columns |
| `test_edge_case_index_20260426.py` | Non-datetime, duplicate, unsorted indices |
| `test_edge_case_cache_concurrency_time_20260426.py` | Cache staleness, concurrency, holidays |
| `test_edge_case_type_cache_crossmarket_20260427.py` | Type pollution, cross-market prices |
| **`test_edge_case_limitmove_20260427.py`** | **Consecutive limit-up/down, reversal patterns** |

This is the first test file to exercise the full indicator suite under pathological return series conditions.
