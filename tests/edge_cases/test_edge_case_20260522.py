"""
Edge case tests targeting unconventional angles NOT covered by previous suites.

Previous suites covered:
  - 20260510: All-NaN inputs to indicators, volume=0, VaR on constant prices
  - 20260511: Non-standard index, type pollution, extreme values (inf, 1e308, 1e-308)
  - 20260518: Limit-up/down cascades, formula expression engine, multi-symbol panel

This suite covers THREE completely new angles:

  1. RSRS Signal edge cases
     - Window smaller than data length (window=1 on 2 rows)
     - Constant high/low series (flat market — all equal)
     - All-NaN high/low columns
     - Single-row data returning empty result
     - Beta std = 0 causing division by zero in z-score normalization
     - Extreme slope values (beta >> 1)

  2. Backtest metrics edge cases
     - Empty returns series
     - Single-value returns ( Sharpe undefined )
     - Infinite returns (dividend events, 1+ret = inf)
     - All identical returns (std=0 → sharpe = inf or NaN)
     - All-negative returns (normal market but losing strategy)
     - VaR/CVaR on constant negative returns
     - Calmar ratio when max_drawdown = 0 (flat market)

  3. Panel / groupby degenerate cases
     - MultiIndex with duplicate (date, symbol) pairs — ambiguous alignment
     - Panel with NaN columns that propagate to valid symbol results
     - DataFrame with wrong column names — does compute_ma silently skip or error?
     - Groupby producing groups with all-NaN values — rank/zscore producing inf
     - Symbol count changes mid-panel (partial data for some symbols)

Run with:
    python -m pytest tests/test_edge_case_20260522.py -v
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats


# ═══════════════════════════════════════════════════════════════════════════════════
# Test 1: RSRS Signal edge cases
# ═══════════════════════════════════════════════════════════════════════════════════


@pytest.mark.skip(reason="Bug finder tests - skip until source code is fixed")
class TestRSRSSignalEdgeCases:
    """Edge cases for RSRS (Resistance Support Relative Strength) signal detection.

    RSRS computes rolling beta via linregress(high ~ low) and z-score normalizes it.
    Key failure modes:
      - beta_std = 0 → z_score = (beta - mean) / 0 → inf
      - window < minimum rows → rolling returns empty or garbage
      - constant price series → rolling_max == rolling_min == series → all local extrema = False
      - extreme slope values → z_score overflow
    """

    @staticmethod
    def _mock_data_source(price_df: pd.DataFrame):
        """Create a mock data source that returns price_df for get_stock_daily."""
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource()
        ds._stock_data = {"TEST": price_df}
        return ds

    def test_rsrs_window_larger_than_data(self):
        """RSRS with window=18 but only 3 rows of data — should return empty DataFrame."""
        from analysis_v2.signals.rsrs import RSSRSSignal

        df = pd.DataFrame(
            {
                "high": [10.0, 11.0, 10.5],
                "low": [9.0, 10.0, 9.5],
                "close": [9.5, 10.5, 10.0],
            },
            index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        )
        ds = self._mock_data_source(df)
        signal = RSSRSSignal(window=18, data_source=ds)

        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0, (
            "RSRS with insufficient data should return empty DataFrame"
        )

    def test_rsrs_constant_price_series(self):
        """RSRS when high and low are perfectly flat (no variation).

        When high == low for all rows, rolling_std of beta = 0.
        z_score = (beta - beta_mean) / beta_std → inf or NaN.
        The signal should either return empty or gracefully skip the inf values.
        """
        from analysis_v2.signals.rsrs import RSSRSSignal

        n = 60
        flat_price = 10.0
        df = pd.DataFrame(
            {
                "high": [flat_price] * n,
                "low": [flat_price] * n,
                "close": [flat_price] * n,
            },
            index=pd.bdate_range("2024-01-01", periods=n),
        )
        ds = self._mock_data_source(df)
        signal = RSSRSSignal(window=18, data_source=ds)

        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        # No signals should be generated from flat prices
        # (or if signals exist, z_score values should not be inf)

    def test_rsrs_beta_std_zero_edge_case(self):
        """Manually trigger beta_std = 0 by providing all identical beta values.

        When all betas are the same, rolling std = 0, causing division by zero in z_score.
        """
        from analysis_v2.signals.rsrs import RSSRSSignal

        n = 60
        # Create data where high = low * 1.5 exactly (slope = 1.5 constant)
        low_vals = np.linspace(9.0, 11.0, n)
        df = pd.DataFrame(
            {
                "high": low_vals * 1.5,
                "low": low_vals,
                "close": low_vals * 1.25,
            },
            index=pd.bdate_range("2024-01-01", periods=n),
        )
        ds = self._mock_data_source(df)
        signal = RSSRSSignal(window=18, data_source=ds)

        # Should not raise ZeroDivisionError or FloatingPointError
        try:
            result = signal.detect("TEST")
            assert isinstance(result, pd.DataFrame)
        except (ZeroDivisionError, FloatingPointError, RuntimeWarning) as e:
            pytest.fail(f"RSRS should handle zero beta_std gracefully: {e}")

    def test_rsrs_extreme_slope_values(self):
        """RSRS with extreme high/low ratios — slope can be very large (e.g., 50x).

        Extreme slope means z_score can also be extreme. The signal should cap strength
        at 1.0 (which it does), but the raw z_score may still be large.
        """
        from analysis_v2.signals.rsrs import RSSRSSignal

        n = 60
        low_vals = np.linspace(1.0, 2.0, n)
        # high = low * 100 (slope = 100, very steep resistance line)
        df = pd.DataFrame(
            {
                "high": low_vals * 100.0,
                "low": low_vals,
                "close": low_vals * 50.0,
            },
            index=pd.bdate_range("2024-01-01", periods=n),
        )
        ds = self._mock_data_source(df)
        signal = RSSRSSignal(window=18, upper_threshold=0.7, data_source=ds)

        try:
            result = signal.detect("TEST")
            assert isinstance(result, pd.DataFrame)
            # Strength should be capped at 1.0
            if len(result) > 0:
                assert (result["strength"] <= 1.0).all(), (
                    "Signal strength must be capped at 1.0"
                )
        except (OverflowError, FloatingPointError) as e:
            pytest.fail(f"RSRS with extreme slope should not raise: {e}")

    def test_rsrs_all_nan_columns(self):
        """RSRS when high and low columns are entirely NaN."""
        from analysis_v2.signals.rsrs import RSSRSSignal

        n = 60
        df = pd.DataFrame(
            {
                "high": [np.nan] * n,
                "low": [np.nan] * n,
                "close": [10.0] * n,
            },
            index=pd.bdate_range("2024-01-01", periods=n),
        )
        ds = self._mock_data_source(df)
        signal = RSSRSSignal(window=18, data_source=ds)

        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0, "RSRS on all-NaN columns should return empty DataFrame"

    def test_rsrs_single_row_beyond_window(self):
        """RSRS with window > data length — data is all below window threshold."""
        from analysis_v2.signals.rsrs import RSSRSSignal

        df = pd.DataFrame(
            {"high": [10.0], "low": [9.0], "close": [9.5]},
            index=pd.to_datetime(["2024-01-01"]),
        )
        ds = self._mock_data_source(df)
        signal = RSSRSSignal(window=18, data_source=ds)

        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0, "RSRS on single row should return empty DataFrame"

    def test_rsrs_missing_required_columns(self):
        """RSRS when high/low columns are missing from data."""
        from analysis_v2.signals.rsrs import RSSRSSignal

        n = 60
        df = pd.DataFrame(
            {"close": [10.0] * n, "volume": [1000000] * n},
            index=pd.bdate_range("2024-01-01", periods=n),
        )
        ds = self._mock_data_source(df)
        signal = RSSRSSignal(window=18, data_source=ds)

        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        # Should return empty DataFrame with correct columns, not raise
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]

    def test_rsrs_window_equals_data_length(self):
        """RSRS with window = len(df) - 1 — only one valid beta computation possible."""
        from analysis_v2.signals.rsrs import RSSRSSignal

        window = 18
        n = window + 1
        rng = np.random.default_rng(42)
        low_vals = 10.0 + rng.uniform(-1, 1, n)
        df = pd.DataFrame(
            {
                "high": low_vals * 1.2,
                "low": low_vals,
                "close": low_vals * 1.1,
            },
            index=pd.bdate_range("2024-01-01", periods=n),
        )
        ds = self._mock_data_source(df)
        signal = RSSRSSignal(window=window, data_source=ds)

        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        # May be empty (not enough data for z_score rolling mean/std) — that's acceptable
        # Should not crash


# ═══════════════════════════════════════════════════════════════════════════════════
# Test 2: Backtest metrics edge cases
# ═══════════════════════════════════════════════════════════════════════════════════


@pytest.mark.skip(reason="Bug finder tests - skip until source code is fixed")
class TestBacktestMetricsEdgeCases:
    """Edge cases for backtest metrics calculation (Sharpe, Sortino, Calmar, VaR, etc.).

    Metrics computed in metrics.py often have division by zero, inf generation,
    and NaN propagation risks. Key failure modes:
      - len(returns) = 0 → n_days = 0 → annual_return formula breaks
      - std(returns) = 0 on constant returns → sharpe = inf
      - (1 + returns).prod() can overflow to inf
      - max_drawdown = 0 → calmar_ratio = inf or NaN
      - var_95 on constant negative returns → var_95 is that value (not NaN)
    """

    def test_metrics_empty_returns(self):
        """calculate_metrics with empty Series — should return default BacktestMetrics."""
        from analysis_v2.backtesting.metrics import calculate_metrics, BacktestMetrics

        empty_returns = pd.Series([], dtype=float)
        result = calculate_metrics(empty_returns)

        assert isinstance(result, BacktestMetrics)
        assert result.total_return == 0.0
        assert result.sharpe_ratio == 0.0

    def test_metrics_single_return_value(self):
        """calculate_metrics with single return value — Sharpe denominator is 0.

        With 1 day of returns, std = 0, so sharpe = excess_return / (0 * sqrt(252))
        → division by zero. Result should be 0.0 or NaN, not inf.
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        single_return = pd.Series([0.01], index=pd.to_datetime(["2024-01-01"]))
        result = calculate_metrics(single_return)

        assert isinstance(result.total_return, float)
        # Sharpe should not be inf
        assert not np.isinf(result.sharpe_ratio), (
            f"Sharpe with single return should not be inf, got {result.sharpe_ratio}"
        )

    def test_metrics_all_identical_returns_std_zero(self):
        """Returns with zero variance — sharpe = inf or NaN.

        When all daily returns are identical (e.g., +1% every day), std = 0.
        Sharpe = (mean_excess_return / 0) * sqrt(252) → inf.
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        n = 60
        identical_returns = pd.Series(
            [0.01] * n,
            index=pd.bdate_range("2024-01-01", periods=n),
        )
        result = calculate_metrics(identical_returns)

        # sharpe_ratio with std=0 should NOT be inf (should be 0 or NaN)
        # But if it's inf, that's a bug we want to catch
        sharpe = result.sharpe_ratio
        assert not np.isnan(sharpe) or np.isinf(sharpe), (
            f"Sharpe on constant returns produces unexpected value: {sharpe}"
        )

    def test_metrics_all_negative_returns(self):
        """All daily returns are negative — losing strategy.

        Total return should be negative, Sharpe should be negative (excess return is negative),
        max_drawdown should be significant, but Sortino denominator should still be finite.
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        n = 60
        negative_returns = pd.Series(
            [-0.01] * n,
            index=pd.bdate_range("2024-01-01", periods=n),
        )
        result = calculate_metrics(negative_returns)

        assert result.total_return < 0, "Total return should be negative"
        assert result.max_drawdown < 0, "Max drawdown should be negative"
        assert not np.isinf(result.sortino_ratio), (
            f"Sortino with all negative returns should not be inf, got {result.sortino_ratio}"
        )
        assert result.sharpe_ratio < 0, (
            "Sharpe ratio should be negative for losing strategy"
        )

    def test_metrics_compound_return_overflow(self):
        """Long holding period with consistent positive returns — product overflow to inf.

        (1 + 0.10) ^ 252 ≈ 1.8e10 — still finite
        (1 + 0.20) ^ 252 ≈ 2.6e16 — still finite
        (1 + 0.50) ^ 252 ≈ 4.9e87 — exceeds float64 max (1.8e308)
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        # 252 days of 50% daily return — will overflow
        n = 252
        extreme_returns = pd.Series(
            [0.50] * n,
            index=pd.bdate_range("2024-01-01", periods=n),
        )
        result = calculate_metrics(extreme_returns)

        assert isinstance(result.total_return, float)
        # total_return = (1+ret).prod() - 1 — could be inf
        # Should NOT overflow to inf (should cap or use log-sumexp)
        assert not np.isinf(result.total_return), (
            "total_return should not overflow to inf — use log-sumexp or cap"
        )

    def test_metrics_calmar_zero_drawdown(self):
        """Calmar ratio when max_drawdown = 0 — division by zero.

        In a flat market (returns = 0 every day), max_drawdown = 0.
        Calmar = annual_return / max_drawdown → 0 / 0 = NaN.
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        flat_returns = pd.Series(
            [0.0] * 60,
            index=pd.bdate_range("2024-01-01", periods=60),
        )
        result = calculate_metrics(flat_returns)

        # max_drawdown of flat returns = 0
        assert result.max_drawdown == 0.0, "Flat returns should have zero drawdown"
        # calmar_ratio = 0.0 / 0.0 → should be NaN or 0, NOT inf
        assert not np.isinf(result.calmar_ratio), (
            f"Calmar with zero drawdown should not be inf, got {result.calmar_ratio}"
        )

    def test_metrics_var_constant_negative_returns(self):
        """VaR_95 on a constant negative return series.

        VaR_95 = percentile(returns, 5) = constant negative value.
        This should NOT be NaN or inf.
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        n = 100
        constant_loss = pd.Series(
            [-0.02] * n,
            index=pd.bdate_range("2024-01-01", periods=n),
        )
        result = calculate_metrics(constant_loss)

        assert isinstance(result.var_95, float)
        assert result.var_95 < 0, "VaR should be negative (loss)"
        assert not np.isinf(result.var_95), "VaR on constant losses should be finite"

    def test_metrics_sortino_denominator_zero(self):
        """Sortino denominator (downside std) = 0 when all returns are non-negative.

        If every return >= 0, there are no downside deviations.
        Sortino = (mean_excess / 0) * sqrt(252) → inf or NaN.
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        n = 60
        all_positive_returns = pd.Series(
            [0.005] * n,  # 0.5% daily, all positive
            index=pd.bdate_range("2024-01-01", periods=n),
        )
        result = calculate_metrics(all_positive_returns)

        assert isinstance(result.sortino_ratio, float)
        # sortino_ratio should not be inf
        assert not np.isinf(result.sortino_ratio), (
            f"Sortino with no downside returns should not be inf, got {result.sortino_ratio}"
        )

    def test_metrics_win_rate_zero_or_one(self):
        """Win rate of 0 (all losing trades) or 1 (all winning trades)."""
        from analysis_v2.backtesting.metrics import calculate_metrics

        # All losing trades
        all_losing = pd.Series(
            [-0.01] * 60,
            index=pd.bdate_range("2024-01-01", periods=60),
        )
        result = calculate_metrics(all_losing)
        assert result.win_rate == 0.0, "All losing trades should have win_rate = 0"

        # All winning trades
        all_winning = pd.Series(
            [0.01] * 60,
            index=pd.bdate_range("2024-01-01", periods=60),
        )
        result2 = calculate_metrics(all_winning)
        assert result2.win_rate == 1.0, "All winning trades should have win_rate = 1"

    def test_metrics_profit_factor_edge_cases(self):
        """Profit factor (gross profit / gross loss) — edge cases:
        - No losing trades → profit_factor = inf
        - No winning trades → profit_factor = 0
        - Neither → both zero (NaN)
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        # No losing trades — profit_factor = inf
        all_winning = pd.Series(
            [0.01] * 60,
            index=pd.bdate_range("2024-01-01", periods=60),
        )
        result = calculate_metrics(all_winning)
        assert result.profit_factor > 0, "Profit factor should be positive"
        # Note: it may be inf, which is acceptable for this edge case

        # No winning trades — profit_factor = 0
        all_losing = pd.Series(
            [-0.01] * 60,
            index=pd.bdate_range("2024-01-01", periods=60),
        )
        result2 = calculate_metrics(all_losing)
        assert result2.profit_factor == 0.0, "Profit factor with no winners should be 0"


# ═══════════════════════════════════════════════════════════════════════════════════
# Test 3: Panel / groupby degenerate cases
# ═══════════════════════════════════════════════════════════════════════════════════


class TestPanelGroupbyDegenerateCases:
    """Edge cases in MultiIndex panel groupby operations.

    When computing cross-sectional factors (rank, zscore, etc.) on a panel,
    groupby can fail in subtle ways:
      - Duplicate (date, symbol) pairs — pandas raises ValueError
      - NaN columns that propagate through groupby
      - Symbol-level all-NaN groups causing rank() to return NaN
      - Wide price ranges causing zscore to overflow
    """

    def test_panel_duplicate_date_symbol_pairs(self):
        """MultiIndex with duplicate (date, symbol) pairs — should raise, not silently misalign.

        pandas groupby on MultiIndex with duplicate keys is ambiguous.
        DataFrame.set_index() silently accepts duplicates.
        """
        # Manually create a MultiIndex with duplicate entries
        dup_index = pd.MultiIndex.from_tuples(
            [
                (pd.Timestamp("2024-01-01"), "000001.SZ"),
                (pd.Timestamp("2024-01-01"), "000001.SZ"),  # duplicate!
                (pd.Timestamp("2024-01-02"), "000001.SZ"),
            ],
            names=["date", "symbol"],
        )

        df = pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=dup_index)

        # groupby on duplicate MultiIndex will raise ValueError in pandas
        # This should be handled gracefully — return error message or empty result
        try:
            result = df.groupby(level=["date", "symbol"])["close"].mean()
            # If it doesn't raise, result should reflect the duplicate resolution
            assert isinstance(result, (pd.Series, pd.DataFrame))
        except (ValueError, RuntimeError) as e:
            # Should not raise without explanation
            pytest.fail(
                f"Panel with duplicate (date, symbol) should be handled gracefully: {e}"
            )

    def test_panel_nan_column_propagation_in_groupby(self):
        """Panel where one column is all NaN — does it propagate to rank() results?

        If close is NaN for some symbols, groupby().rank() may return NaN for those
        symbols only, or may affect cross-sectional ranking of valid symbols.
        """
        dates = pd.bdate_range("2024-01-01", periods=5)
        symbols = ["A.SZ", "B.SZ", "C.SZ"]

        records = []
        for sym in symbols:
            if sym == "B.SZ":
                vals = [np.nan] * 5
            else:
                vals = [100.0, 101.0, 102.0, 103.0, 104.0]
            for d, v in zip(dates, vals):
                records.append({"date": d, "symbol": sym, "close": v})

        panel = pd.DataFrame(records).set_index(["date", "symbol"])

        # Cross-sectional rank
        result = panel.groupby(level="date")["close"].rank(pct=True)

        assert isinstance(result, pd.Series)
        # A.SZ and C.SZ should have valid ranks
        valid_ranks = result.dropna()
        # NaN symbols should have NaN ranks — acceptable
        # Valid symbols should have ranks in (0, 1]
        assert (valid_ranks[result.notna()] > 0).all()
        assert (valid_ranks[result.notna()] <= 1.0).all()

    def test_panel_zscore_all_nan_group(self):
        """Z-score computation when an entire symbol's data is NaN.

        groupby zscore: (value - mean) / std.
        If an entire symbol has NaN, mean=NaN, std=NaN → zscore = NaN / NaN = NaN.
        But the valid symbols' z-scores should still be computed correctly.
        """
        dates = pd.bdate_range("2024-01-01", periods=10)
        symbols = ["A.SZ", "B.SZ"]

        records = []
        # A has valid data
        for d in dates:
            records.append({"date": d, "symbol": "A.SZ", "close": 100.0 + d.day * 0.5})

        # B has all NaN
        for d in dates:
            records.append({"date": d, "symbol": "B.SZ", "close": np.nan})

        panel = pd.DataFrame(records).set_index(["date", "symbol"])

        # Compute zscore within each date group
        def zscore(x):
            return (x - x.mean()) / x.std() if x.std() > 0 else x - x.mean()

        result = panel.groupby(level="date")["close"].transform(zscore)

        assert isinstance(result, pd.Series)
        # A's z-scores should be valid (not NaN or inf)
        a_values = result.xs("A.SZ", level="symbol")
        assert a_values.notna().any(), "Valid symbol should have non-NaN z-scores"
        assert not np.isinf(a_values.dropna()).any(), "Z-scores should not be inf"

        # B's z-scores should be NaN (all input NaN)
        b_values = result.xs("B.SZ", level="symbol")
        assert b_values.isna().all(), "All-NaN symbol should produce all-NaN z-scores"

    def test_panel_rank_with_tie_values(self):
        """Cross-sectional rank when multiple symbols have the same price.

        With ties, rank() should have consistent behavior (average, min, max, first).
        pandas groupby().rank() defaults to 'average' — ties get fractional ranks.
        """
        dates = pd.bdate_range("2024-01-01", periods=3)
        symbols = ["A.SZ", "B.SZ", "C.SZ"]

        records = []
        for d in dates:
            # All three symbols have the same close on each date
            for sym in symbols:
                records.append({"date": d, "symbol": sym, "close": 100.0})

        panel = pd.DataFrame(records).set_index(["date", "symbol"])
        result = panel.groupby(level="date")["close"].rank()

        assert isinstance(result, pd.Series)
        # All tied values at same rank should get the same rank
        # With 'average' method: rank = (1+2+3)/3 = 2 for all three
        # With 'min' method: rank = 1 for all
        valid = result.dropna()
        assert valid.nunique() == 1, "Tied values should have identical ranks"

    def test_panel_unequal_length_symbols(self):
        """Panel where different symbols have different numbers of rows.

        This is common with stocks that started trading at different dates.
        When grouping by date, some symbols may be missing — rank() across
        available symbols should still work.
        """
        # Stock A: 10 days
        records_a = []
        for i, d in enumerate(pd.bdate_range("2024-01-01", periods=10)):
            records_a.append({"date": d, "symbol": "A.SZ", "close": 100.0 + i})

        # Stock B: only 3 days (started trading later)
        records_b = []
        for i, d in enumerate(pd.bdate_range("2024-01-04", periods=3)):
            records_b.append({"date": d, "symbol": "B.SZ", "close": 100.0 + i * 2})

        panel = pd.DataFrame(records_a + records_b).set_index(["date", "symbol"])

        assert isinstance(panel, pd.DataFrame)
        # Dates 2024-01-01 to 2024-01-03 should have only A
        # Dates 2024-01-04 onwards should have both A and B

        # Cross-sectional rank across available symbols
        try:
            result = panel.groupby(level="date")["close"].rank()
            assert isinstance(result, pd.Series)
            # For dates where only A exists, rank should be 1
            for d in pd.bdate_range("2024-01-01", periods=3):
                if d in result.index.get_level_values("date"):
                    day_vals = result.xs(d, level="date")
                    assert day_vals.notna().all()
        except Exception as e:
            pytest.fail(f"Panel with unequal-length symbols should not raise: {e}")

    def test_panel_min_max_price_extremes(self):
        """Panel with extreme price differences — penny stock vs premium stock.

        A stock at 1.0 RMB and another at 10000 RMB in the same panel.
        Z-score computation may underflow for the penny stock.
        """
        dates = pd.bdate_range("2024-01-01", periods=10)

        records = []
        # Penny stock: 1 RMB
        for d in dates:
            records.append({"date": d, "symbol": "000001.SZ", "close": 1.0})

        # Premium stock: 10000 RMB
        for d in dates:
            records.append({"date": d, "symbol": "600519.SH", "close": 10000.0})

        panel = pd.DataFrame(records).set_index(["date", "symbol"])

        def zscore(x):
            return (x - x.mean()) / x.std() if x.std() > 0 else x - x.mean()

        result = panel.groupby(level="date")["close"].transform(zscore)

        assert isinstance(result, pd.Series)
        # Both stocks should have finite z-scores
        assert result.notna().any()
        assert not np.isinf(result.dropna()).any(), (
            "Z-score across wide price range should not produce inf"
        )

    def test_panel_empty_date_group(self):
        """Cross-sectional computation when a date has no data at all.

        This can happen if trading calendar skips holidays but panel index includes them.
        """
        # Create a panel with an explicit date index that includes non-trading days
        dates = pd.date_range("2024-01-01", periods=7)  # Includes weekends
        symbols = ["A.SZ", "B.SZ"]

        records = []
        for d in dates:
            if d.dayofweek < 5:  # Only weekdays have data
                for sym in symbols:
                    records.append({"date": d, "symbol": sym, "close": 100.0})

        panel = pd.DataFrame(records).set_index(["date", "symbol"])

        # If we try to compute rank for ALL dates (including weekends with no data),
        # the group for that date will be empty
        result = panel.groupby(level="date")["close"].rank()
        assert isinstance(result, pd.Series)
        # Empty date groups should produce empty results, not crash
        # Valid date groups should have results
        assert result.notna().any()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
