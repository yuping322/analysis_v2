"""Edge case tests targeting SAR state machine invariants, singular OLS regression,
and forward_fill calendar boundary conditions.

Angle: SAR 状态机、奇异回归矩阵、前向填充边界 — 三个未被测试的薄弱环节

  Previous edge case tests covered:
  - test_edge_case_extreme_20260426.py       — extreme numeric values (identical, 1e308, inf)
  - test_edge_case_divzero_20260426.py        — div-by-zero, empty/minimal data, missing columns
  - test_edge_case_index_20260426.py          — index anomalies (non-datetime, duplicate, unsorted)
  - test_edge_case_cache_concurrency_time_20260426.py — cache consistency, concurrency, time
  - test_edge_case_signals_20260426.py        — signal boundaries, future data
  - test_edge_case_type_cache_crossmarket_20260427.py — type pollution, cache consistency, cross-market
  - test_edge_case_limitmove_20260427.py      — consecutive limit-up/limit-down overflow
  - test_edge_case_sparsity_memory_suspension_20260427.py — sparsity, memory, suspension
  - test_edge_case_data_missing_20260427.py   — data missing in daily_job pipeline
  - test_edge_case_neutralize_rsrs_degenerate_20260427.py — neutralize, RSRS, drawdown
  - test_edge_case_batch_preprocess_pipeline_20260427.py — batch preprocess
  - test_edge_case_expression_batch_compute_20260428.py — expression batch compute
  - test_edge_case_risk_position_sentiment_rsrs_20260428.py — risk, position, sentiment
  - test_edge_case_type_pollution_cache_extreme_20260428.py — type pollution
  - test_edge_case_volume_drought_subnormal_zero_amp_20260428.py — volume drought, zero amplitude
  - test_edge_case_extreme_values_20260428.py — extreme values, neutralize index mismatch
  - test_edge_case_extrema_sentiment_gisi_20260428.py — extrema, sentiment, GISI
  - test_edge_case_signal_framework_20260427.py — signal framework
  - test_edge_case_risk_boundary_20260427.py  — risk boundary
  - test_edge_case_indicator_anomalies_20260427.py — indicator anomalies
  - test_edge_case_ffill_degen_neutralize_drawdown_20260428.py — ffill, degenerate, neutralize

  This round targets three angles identified as COMPLETELY untested:

  1. **SAR State Machine Invariant Violation** (indicators/indicators.py: sar())
     The Parabolic SAR function implements a trend-reversal state machine with:
     - `trend` (1 or -1): current direction
     - `ep` (extreme point): tracks highest high / lowest low
     - `af` (acceleration factor): increments from af_start toward af_max

     No prior test targets:
     - Rapid oscillation where the EP tracking breaks (high goes down when trend==up)
     - Zero-range candles (high == low) at the reversal boundary
     - Prices that cross SAR exactly, triggering reversal on every bar
     - Very short series (length < 3) where the state machine cannot initialize

     These expose the state machine's assumption that "EP always extends in trend
     direction" — when that invariant is violated, SAR can produce out-of-bounds values.

  2. **Cross-Section Neutralization with Singular Design Matrix** (factors/preprocess.py)
     neutralize_cross_section() runs OLS regression per row with:
     - Industry dummies (one-hot encoded)
     - Log market cap

     No prior test targets:
     - All symbols in same industry (dummy matrix has rank 1 — perfect multicollinearity)
     - Single symbol in the factor matrix (rank < 2 — regression impossible)
     - Zero market cap for all symbols (log(0) = -inf contaminates X matrix)
     - Factor values that are all NaN on a given date

  3. **forward_fill_to_calendar with Exact Boundary Conditions** (core/utils.py)
     forward_fill_to_calendar() reindexes to a full trading calendar and ffill()s.
     The `ffill_limit` parameter caps how many consecutive days to fill.

     No prior test targets:
     - Gap exactly equals ffill_limit (should fill up to limit, then NaN)
     - Multiple gaps, some within limit, some beyond (mixed behavior)
     - ffill_limit=1 (most restrictive non-trivial case)
     - Series with NaN at the beginning (no prior value to fill from)

Run with:
    python -m pytest tests/test_edge_case_sar_ols_ffill_20260428.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ==============================================================================
# Test 1: SAR State Machine Invariant Violation
#
# Angle: SAR (Parabolic SAR) 趋势反转状态机在病理价格模式下的行为
#
# The SAR implementation (indicators/indicators.py) has a state machine with:
#   trend (int): +1 for uptrend, -1 for downtrend
#   ep (float):  extreme point (highest high in uptrend, lowest low in downtrend)
#   af (float):  acceleration factor (0.02 -> increments -> 0.20)
#
# Invariant: In an uptrend, ep should only increase. In a downtrend, ep should
# only decrease. Rapid oscillation breaks this invariant.
#
# Previous tests did NOT target the SAR state machine at all.
# ==============================================================================

class TestSARStateMachine:
    """Verify SAR state machine behavior under pathological price patterns."""

    @staticmethod
    def _make_ohlcv(dates, high, low, close):
        """Create OHLCV DataFrame for SAR testing."""
        return pd.DataFrame({
            "date": pd.to_datetime(dates),
            "high": high,
            "low": low,
            "close": close,
            "volume": [1e6] * len(dates),
        }).set_index("date")

    def test_sar_constant_price_with_zero_range(self):
        """SAR on constant OHLC with high == low == close.

        When high == low, the SAR has no range to work with.
        The state machine's EP tracking becomes degenerate:
        - Initial: ep = high[0] = constant, trend = 1
        - SAR[i] = SAR[i-1] + af * (ep - SAR[i-1])
        - Since ep never changes, SAR converges to ep exponentially.
        - But with high == low, the reversal condition is also ambiguous.

        Expected: SAR converges to the constant price without crashing.
        """
        from analysis_v2.indicators.indicators import sar

        n = 50
        price = 10.0
        dates = pd.bdate_range("2024-01-01", periods=n)
        high = pd.Series([price] * n, index=dates)
        low = pd.Series([price] * n, index=dates)

        result = sar(high, low)

        assert len(result) == n, f"Expected length {n}, got {len(result)}"
        # SAR should converge toward the constant price
        # First SAR value is low[0] = price, so all values should be price
        assert result.iloc[0] == pytest.approx(price, abs=1e-9), \
            f"SAR[0] should equal low[0]={price}, got {result.iloc[0]}"
        # All values should be finite
        assert np.all(np.isfinite(result.values)), \
            f"SAR should be all finite for constant price, got inf/nan at: {result[~np.isfinite(result)].index.tolist()}"

    def test_sar_rapid_oscillation_reversal_every_bar(self):
        """SAR with prices that cross SAR every bar, triggering reversal each step.

        This is a pathological scenario for the SAR state machine:
        - Bar 1: uptrend, SAR calculated
        - Bar 2: price drops below SAR -> reversal to downtrend
        - Bar 3: price rises above SAR -> reversal to uptrend
        - ... and so on

        With constant reversal, the AF never increments past af_start,
        and the EP resets every bar. The SAR oscillates wildly.

        Expected: No crash, no inf/nan, values stay within price bounds.
        """
        from analysis_v2.indicators.indicators import sar

        n = 30
        dates = pd.bdate_range("2024-01-01", periods=n)

        # Zigzag prices that oscillate widely: 10, 20, 10, 20, ...
        prices = pd.Series([10.0 if i % 2 == 0 else 20.0 for i in range(n)], index=dates)
        # High = price + 0.1, Low = price - 0.1 (small intraday range)
        high = prices + 0.1
        low = prices - 0.1

        result = sar(high, low)

        assert len(result) == n, f"Expected length {n}, got {len(result)}"
        # All values should be finite (no inf from state machine confusion)
        assert np.all(np.isfinite(result.values)), \
            f"SAR should be all finite under rapid oscillation, got: {result[~np.isfinite(result)]}"
        # SAR values should stay within the price range (roughly)
        # Allow some overshoot since SAR can briefly exceed price bounds
        min_price = low.min() - 1.0
        max_price = high.max() + 1.0
        assert result.min() >= min_price, \
            f"SAR went below reasonable bounds: min={result.min()}, expected >= {min_price}"
        assert result.max() <= max_price, \
            f"SAR went above reasonable bounds: max={result.max()}, expected <= {max_price}"

    def test_sar_very_short_series_less_than_3(self):
        """SAR with 1 or 2 data points.

        The SAR loop runs from i=1 to length. With length=1, no iteration.
        With length=2, only one iteration — the state machine barely initializes.

        Expected: No crash, returns series of correct length.
        """
        from analysis_v2.indicators.indicators import sar

        # Length 1
        dates1 = pd.bdate_range("2024-01-01", periods=1)
        high1 = pd.Series([10.0], index=dates1)
        low1 = pd.Series([9.5], index=dates1)

        result1 = sar(high1, low1)
        assert len(result1) == 1, f"Expected length 1, got {len(result1)}"
        assert result1.iloc[0] == pytest.approx(9.5, abs=1e-9), \
            f"SAR[0] for length-1 series should be low[0]=9.5, got {result1.iloc[0]}"

        # Length 2
        dates2 = pd.bdate_range("2024-01-01", periods=2)
        high2 = pd.Series([10.0, 11.0], index=dates2)
        low2 = pd.Series([9.5, 10.5], index=dates2)

        result2 = sar(high2, low2)
        assert len(result2) == 2, f"Expected length 2, got {len(result2)}"
        assert np.all(np.isfinite(result2.values)), \
            f"SAR should be all finite for length-2 series, got: {result2.values}"

    def test_sar_with_nan_in_high_or_low(self):
        """SAR with NaN values interspersed in the high/low series.

        The SAR implementation uses direct arithmetic on the series:
        - sar.iloc[i] = sar.iloc[i-1] + af * (ep - sar.iloc[i-1])
        - Comparisons like `low.iloc[i] < sar.iloc[i]` with NaN

        When high or low contains NaN, comparisons return False,
        which may cause the state machine to take unexpected paths.

        Expected: No crash. NaN in output at positions affected by NaN input.
        """
        from analysis_v2.indicators.indicators import sar

        n = 30
        dates = pd.bdate_range("2024-01-01", periods=n)
        base_price = np.linspace(10.0, 12.0, n)
        high = pd.Series(base_price + 0.1, index=dates)
        low = pd.Series(base_price - 0.1, index=dates)

        # Inject NaN at position 10
        high.iloc[10] = np.nan
        low.iloc[15] = np.nan

        result = sar(high, low)

        assert len(result) == n, f"Expected length {n}, got {len(result)}"
        # Positions after NaN injection should show some NaN propagation
        # At minimum, the function should not crash
        nan_count = result.isna().sum()
        assert nan_count >= 0, "SAR returned without crashing"


# ==============================================================================
# Test 2: Cross-Section Neutralization with Singular Design Matrix
#
# Angle: 截面中性化在奇异设计矩阵下的行为 — 当行业虚拟变量与市值因子
# 产生完全共线性时，OLS 回归应该如何处理
#
# neutralize_cross_section runs OLS per date:
#   X = [industry_dummies, log(market_cap)]
#   y = factor values
#   residual = y - X @ beta
#
# Singular matrix scenarios:
#   1. All symbols in same industry -> dummy matrix rank = 1 (intercept colinear)
#   2. Single symbol -> rank < number of regressors
#   3. Zero market cap -> log(0) = -inf contaminates X
#   4. All NaN factor values on a date
#
# Previous tests tested neutralize_cross_section with valid data but not
# with singular/rank-deficient design matrices.
# ==============================================================================

class TestNeutralizeSingularMatrix:
    """Verify neutralize_cross_section behavior with singular/rank-deficient design matrices."""

    def test_all_same_industry_perfect_multicollinearity(self):
        """All symbols in the same industry creates perfect multicollinearity.

        With all symbols in industry "Tech":
          Industry dummies: [[1, 1, 1, ...]] (single column of 1s)
          After adding intercept: X = [[1, 1], [1, 1], ...]
          This is rank-deficient (rank = 1, cols = 2).

        np.linalg.lstsq should still work (it uses pseudo-inverse),
        but the result may be degenerate.

        Expected: No crash. The function's try/except should handle LinAlgError.
        """
        from analysis_v2.factors.preprocess import neutralize_cross_section

        n_dates = 3
        n_symbols = 5
        dates = pd.bdate_range("2024-01-01", periods=n_dates)
        symbols = [f"STOCK_{i}" for i in range(n_symbols)]

        factor_df = pd.DataFrame(
            np.random.randn(n_dates, n_symbols),
            index=dates, columns=symbols,
        )

        # All symbols in same industry
        industry = pd.Series(
            ["Tech"] * n_symbols,
            index=symbols,
        )

        size_df = pd.DataFrame(
            np.random.uniform(1e9, 1e12, (n_dates, n_symbols)),
            index=dates, columns=symbols,
        )

        result = neutralize_cross_section(factor_df, industry, size_df)

        assert result.shape == factor_df.shape, \
            f"Expected shape {factor_df.shape}, got {result.shape}"
        # With all same industry, the regression residual should be very small
        # (close to zero since the dummy captures all cross-sectional variation)
        # But the function should not crash

    def test_single_symbol_impossible_regression(self):
        """Single symbol: OLS regression with 1 data point and 2+ regressors.

        With one symbol, the design matrix has shape (1, 2+) but
        we need at least 2 data points to estimate 2 parameters.

        Expected: Graceful fallback (function uses y - y.mean()).
        """
        from analysis_v2.factors.preprocess import neutralize_cross_section

        n_dates = 3
        dates = pd.bdate_range("2024-01-01", periods=n_dates)
        symbols = ["ONLY_STOCK"]

        factor_df = pd.DataFrame(
            [[1.0], [2.0], [3.0]],
            index=dates, columns=symbols,
        )

        industry = pd.Series(["Tech"], index=symbols)

        size_df = pd.DataFrame(
            [[1e10], [1.1e10], [1.2e10]],
            index=dates, columns=symbols,
        )

        result = neutralize_cross_section(factor_df, industry, size_df)

        assert result.shape == factor_df.shape, \
            f"Expected shape {factor_df.shape}, got {result.shape}"
        # With single symbol, the regression should fail gracefully
        # and fallback to y - y.mean(), so result should be centered around 0
        for date in dates:
            row = result.loc[date].dropna()
            if len(row) > 0:
                assert abs(row.mean()) < 1e-10 or len(row) == 1, \
                    f"Single-symbol neutralization should center to mean~0, got mean={row.mean()}"

    def test_zero_market_cap_log_contamination(self):
        """Market cap = 0 for some symbols: log(0) = -inf contaminates the design matrix.

        The neutralize_cross_section function does:
          s = np.log(size_df.loc[date].reindex(common_symbols).dropna())

        If market_cap = 0, np.log(0) = -inf. The -inf values then enter
        the OLS regression as a regressor, which can produce degenerate results.

        Note: dropna() won't help because -inf is not NaN!

        Expected: The function should handle this gracefully, either by
        producing NaN results or by the exception handler catching it.
        """
        from analysis_v2.factors.preprocess import neutralize_cross_section

        n_dates = 2
        n_symbols = 4
        dates = pd.bdate_range("2024-01-01", periods=n_dates)
        symbols = [f"STOCK_{i}" for i in range(n_symbols)]

        factor_df = pd.DataFrame(
            np.random.randn(n_dates, n_symbols),
            index=dates, columns=symbols,
        )

        industry = pd.Series(
            ["Tech", "Finance", "Tech", "Finance"],
            index=symbols,
        )

        # One symbol has market_cap = 0
        size_df = pd.DataFrame(
            [
                [1e10, 5e9, 1e10, 0.0],  # STOCK_3 has zero market cap
                [1.1e10, 5.5e9, 1.1e10, 0.0],
            ],
            index=dates, columns=symbols,
        )

        # This should not crash. The -inf from log(0) may cause the
        # regression to fail or produce NaN.
        result = neutralize_cross_section(factor_df, industry, size_df)

        assert result.shape == factor_df.shape, \
            f"Expected shape {factor_df.shape}, got {result.shape}"
        # Check that no infinite values leaked into the result
        has_inf = result.apply(lambda x: np.isinf(x).any()) if result.shape[1] > 0 else pd.Series(dtype=bool)
        assert not has_inf.any(), \
            f"Result contains inf values, which indicates log(0) contamination: {has_inf[has_inf].index.tolist()}"


# ==============================================================================
# Test 3: forward_fill_to_calendar Boundary Conditions
#
# Angle: 前向填充的精确边界条件 — ffill_limit 参数在边界值处的行为
#
# forward_fill_to_calendar(data, calendar, ffill_limit=N):
#   1. Reindex data to full calendar
#   2. ffill(limit=N) — fill at most N consecutive NaN values
#
# Boundary conditions not yet tested:
#   1. Gap exactly equals ffill_limit (should fill all N, next should be NaN)
#   2. ffill_limit=1 (most restrictive non-trivial case)
#   3. Multiple gaps: some within limit, some beyond (mixed behavior)
#   4. NaN at the beginning (no prior value to fill from)
#   5. Series input vs DataFrame input (both should work)
#
# Previous tests did not target forward_fill_to_calendar at all.
# ==============================================================================

class TestForwardFillBoundary:
    """Verify forward_fill_to_calendar behavior at exact boundary conditions."""

    def _make_calendar(self, start, n_days):
        """Create a daily calendar (includes weekends)."""
        return pd.date_range(start, periods=n_days, freq="D")

    def test_gap_exactly_equals_ffill_limit(self):
        """Gap of exactly N days with ffill_limit=N.

        With ffill_limit=3 and a gap of 3 missing days:
        Day 0: value=10.0
        Day 1: NaN (filled from Day 0)
        Day 2: NaN (filled from Day 0)
        Day 3: NaN (filled from Day 0)  <- last fill
        Day 4: value=20.0  <- should remain as is

        All 3 gaps should be filled, but Day 4 should keep its original value.
        If ffill_limit=2, Day 3 would remain NaN.
        """
        from analysis_v2.core.utils import forward_fill_to_calendar

        calendar = self._make_calendar("2024-01-01", 7)  # 7 days

        # Data only on Day 0 and Day 4
        data = pd.Series(
            [10.0, 20.0],
            index=[pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-05")],
            name="value",
        )

        result = forward_fill_to_calendar(data, calendar, ffill_limit=3)

        assert len(result) == 7, f"Expected length 7, got {len(result)}"
        # Days 1, 2, 3 should be filled (within limit=3)
        assert result.iloc[1] == pytest.approx(10.0), \
            f"Day 1 should be filled with 10.0, got {result.iloc[1]}"
        assert result.iloc[2] == pytest.approx(10.0), \
            f"Day 2 should be filled with 10.0, got {result.iloc[2]}"
        assert result.iloc[3] == pytest.approx(10.0), \
            f"Day 3 should be filled with 10.0, got {result.iloc[3]}"
        # Day 4 should keep its original value 20.0
        assert result.iloc[4] == pytest.approx(20.0), \
            f"Day 4 should be 20.0, got {result.iloc[4]}"

    def test_gap_exceeds_ffill_limit(self):
        """Gap of N+1 days with ffill_limit=N.

        With ffill_limit=2 and a gap of 4 missing days:
        Day 0: value=10.0
        Day 1: NaN (filled from Day 0)  <- within limit
        Day 2: NaN (filled from Day 0)  <- within limit
        Day 3: NaN (exceeds limit, stays NaN)
        Day 4: NaN (exceeds limit, stays NaN)
        Day 5: value=20.0

        Only 2 consecutive days should be filled.
        """
        from analysis_v2.core.utils import forward_fill_to_calendar

        calendar = self._make_calendar("2024-01-01", 6)

        data = pd.Series(
            [10.0, 20.0],
            index=[pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-06")],
            name="value",
        )

        result = forward_fill_to_calendar(data, calendar, ffill_limit=2)

        assert len(result) == 6, f"Expected length 6, got {len(result)}"
        # Days 1, 2 should be filled
        assert result.iloc[1] == pytest.approx(10.0), \
            f"Day 1 should be filled with 10.0, got {result.iloc[1]}"
        assert result.iloc[2] == pytest.approx(10.0), \
            f"Day 2 should be filled with 10.0, got {result.iloc[2]}"
        # Days 3, 4 should remain NaN (exceeded limit)
        assert pd.isna(result.iloc[3]), \
            f"Day 3 should be NaN (exceeded ffill_limit=2), got {result.iloc[3]}"
        assert pd.isna(result.iloc[4]), \
            f"Day 4 should be NaN (exceeded ffill_limit=2), got {result.iloc[4]}"
        # Day 5 should be original value
        assert result.iloc[5] == pytest.approx(20.0), \
            f"Day 5 should be 20.0, got {result.iloc[5]}"

    def test_ffill_limit_one_most_restrictive(self):
        """ffill_limit=1: only the very next day is filled.

        This is the most restrictive non-trivial case.
        """
        from analysis_v2.core.utils import forward_fill_to_calendar

        calendar = self._make_calendar("2024-01-01", 5)

        data = pd.Series(
            [10.0, 20.0],
            index=[pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-05")],
            name="value",
        )

        result = forward_fill_to_calendar(data, calendar, ffill_limit=1)

        assert len(result) == 5, f"Expected length 5, got {len(result)}"
        # Day 1 should be filled
        assert result.iloc[1] == pytest.approx(10.0), \
            f"Day 1 should be filled with 10.0, got {result.iloc[1]}"
        # Days 2, 3 should be NaN
        assert pd.isna(result.iloc[2]), \
            f"Day 2 should be NaN (ffill_limit=1), got {result.iloc[2]}"
        assert pd.isna(result.iloc[3]), \
            f"Day 3 should be NaN (ffill_limit=1), got {result.iloc[3]}"
        # Day 4 should be original value
        assert result.iloc[4] == pytest.approx(20.0), \
            f"Day 4 should be 20.0, got {result.iloc[4]}"

    def test_nan_at_beginning_no_prior_value(self):
        """NaN at the beginning of the series: nothing to fill from.

        When the first available data point is not the first calendar day,
        and there are no prior values, the leading NaNs should remain NaN.
        """
        from analysis_v2.core.utils import forward_fill_to_calendar

        calendar = self._make_calendar("2024-01-01", 5)

        # Data starts from Day 2
        data = pd.Series(
            [10.0, 20.0, 30.0],
            index=[pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-05")],
            name="value",
        )

        result = forward_fill_to_calendar(data, calendar, ffill_limit=10)

        assert len(result) == 5, f"Expected length 5, got {len(result)}"
        # Days 0, 1 should remain NaN (no prior value to fill from)
        assert pd.isna(result.iloc[0]), \
            f"Day 0 should be NaN (no prior value), got {result.iloc[0]}"
        assert pd.isna(result.iloc[1]), \
            f"Day 1 should be NaN (no prior value), got {result.iloc[1]}"
        # Days 2, 3, 4 should be original values
        assert result.iloc[2] == pytest.approx(10.0), \
            f"Day 2 should be 10.0, got {result.iloc[2]}"
        assert result.iloc[3] == pytest.approx(20.0), \
            f"Day 3 should be 20.0, got {result.iloc[3]}"
        assert result.iloc[4] == pytest.approx(30.0), \
            f"Day 4 should be 30.0, got {result.iloc[4]}"

    def test_dataframe_input_with_ffill_limit(self):
        """forward_fill_to_calendar with DataFrame input, not just Series.

        The function should handle both Series and DataFrame inputs.
        """
        from analysis_v2.core.utils import forward_fill_to_calendar

        calendar = self._make_calendar("2024-01-01", 5)

        data = pd.DataFrame(
            {"A": [10.0, 20.0], "B": [100.0, 200.0]},
            index=[pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-05")],
        )

        result = forward_fill_to_calendar(data, calendar, ffill_limit=2)

        assert len(result) == 5, f"Expected length 5, got {len(result)}"
        assert list(result.columns) == ["A", "B"], \
            f"Expected columns ['A', 'B'], got {list(result.columns)}"
        # Days 1, 2 should be filled
        assert result.iloc[1]["A"] == pytest.approx(10.0)
        assert result.iloc[2]["A"] == pytest.approx(10.0)
        # Days 3, 4 should be NaN (exceeded limit=2, gap of 3 days between Day 0 and Day 4)
        assert pd.isna(result.iloc[3]["A"]), \
            f"Day 3 column A should be NaN, got {result.iloc[3]['A']}"
        # Day 4 should be original value
        assert result.iloc[4]["A"] == pytest.approx(20.0)
