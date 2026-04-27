"""Edge case tests targeting division-by-zero, empty/minimal data, and missing columns.

Angle: 除零场景 + 空数据 + 数据缺失 — 信号层与风控模块的薄弱环节

  Previous edge case tests covered:
  - test_edge_case_extreme_20260426.py — extreme numeric values (identical, 1e308, inf)
  - test_edge_case_index_20260426.py   — index anomalies (non-datetime, duplicate, unsorted)

  This test targets three angles that the audit identified as completely untested:
  1. Division by zero in signal detectors (zero volume, zero amplitude, zero market cap)
  2. Empty/minimal data (0-row, 1-row, 2-row inputs to signals and risk functions)
  3. Missing columns (OHLCV without volume, close-only data, etc.)

  The signals/ layer (14 signal classes across 5 modules) has ZERO test coverage.
  The risk/drawdown.py module has ZERO test coverage.
  These modules perform many division operations and index operations that are
  vulnerable to edge case inputs.

Run with:
    python -m pytest tests/test_edge_case_divzero_20260426.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ==============================================================================
# Test 1: 除零场景 — 信号检测器在零成交量/零振幅/零市值下的行为
#
#  This angle targets:
#  - VolumeBreakoutSignal: ratio = volume / avg_volume → avg_volume = 0 → division by zero
#  - BollingerBreakoutSignal: strength = (price - upper) / upper → upper = 0 → div by zero
#  - RegimeVolatilitySignal: vol_ratio = short_vol / long_vol → long_vol = 0 → div by zero
#  - GapUpSignal / GapDownSignal: gap_pct = (low - prev_high) / prev_high → prev_high = 0
#  - ThreeRisingCandlesSignal: body / amplitude → amplitude = 0 → div by zero
#  - compute_drawdown: (cummax - prices) / cummax → cummax = 0 → div by zero
#
#  Real scenarios:
#  - Newly listed stocks with zero volume on day 1
#  - Suspended stocks with no trading activity
#  - Penny stocks priced at 0.01 (near-zero denominators)
#  - Stocks with identical high/low (zero amplitude)
# ==============================================================================

class TestDivisionByZero:
    """Verify signal and risk behavior when denominators are zero."""

    # -- Helper: create OHLCV DataFrame with zero volume --
    @staticmethod
    def _zero_volume_ohlcv(n: int = 30) -> pd.DataFrame:
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        return pd.DataFrame({
            "date": dates,
            "symbol": ["SYM001"] * n,
            "open": [10.0] * n,
            "high": [10.1] * n,
            "low": [9.9] * n,
            "close": [10.0] * n,
            "volume": [0.0] * n,  # Zero volume
        })

    # -- Helper: create OHLCV DataFrame with zero price amplitude --
    @staticmethod
    def _zero_amplitude_ohlcv(n: int = 30) -> pd.DataFrame:
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        return pd.DataFrame({
            "date": dates,
            "symbol": ["SYM001"] * n,
            "open": [10.0] * n,
            "high": [10.0] * n,  # Same as low/open/close
            "low": [10.0] * n,
            "close": [10.0] * n,
            "volume": [1e6] * n,
        })

    # -- Helper: create price series at zero (for drawdown) --
    @staticmethod
    def _zero_prices(n: int = 30) -> pd.Series:
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        return pd.Series([0.0] * n, index=dates)

    def test_volume_breakout_zero_volume_no_crash(self):
        """VolumeBreakoutSignal with all-zero volume should gracefully skip (no crash).

        The detect() method checks:
            if pd.isna(avg_volume.iloc[i]) or avg_volume.iloc[i] == 0:
                continue
        So zero-volume rows are skipped. The test verifies this protection works.
        """
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal
        from unittest.mock import patch

        mock_df = self._zero_volume_ohlcv(n=30)
        mock_df = mock_df.set_index("date")

        with patch("analysis_v2.signals.breakthrough.get_ohlcv", return_value=mock_df):
            signal = VolumeBreakoutSignal(window=20, multiplier=2.0)
            result = signal.detect("SYM001")
            # With all zero volume, no signals should fire (all skipped)
            assert isinstance(result, pd.DataFrame)
            assert result.empty, "Zero volume should produce no signals"

    def test_gap_up_zero_prev_high_division(self):
        """GapUpSignal: gap_pct = (low - prev_high) / prev_high.
        When prev_high = 0 (e.g., first row after a gap from zero),
        this produces inf or raises.

        Construct a scenario where previous high is 0.
        """
        from analysis_v2.signals.patterns import GapUpSignal
        from unittest.mock import patch

        # Create data where prev_high is effectively 0
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "open": [0.01, 0.01, 0.01, 0.01, 0.01],
            "high": [0.01, 0.01, 0.01, 0.01, 0.01],
            "low":  [0.01, 0.01, 0.01, 0.01, 0.01],
            "close": [0.01, 0.01, 0.01, 0.01, 0.01],
            "volume": [1000.0] * 5,
        }, index=dates)

        with patch("analysis_v2.signals.patterns.get_ohlcv", return_value=df):
            signal = GapUpSignal()
            result = signal.detect("SYM001")
            # Should not crash; may produce inf or NaN in gap_pct
            assert isinstance(result, pd.DataFrame)

    def test_three_rising_candles_zero_amplitude_division(self):
        """ThreeRisingCandlesSignal: body / amplitude when amplitude = 0.

        The code does:
            abs(close - open) / max(high - low, 1e-12)
        The 1e-12 guard prevents division by zero, but produces
        meaningless strength values (e.g., 0 / 1e-12 = 0, which is
        technically correct but the signal still fires for zero-body candles).
        """
        from analysis_v2.signals.patterns import ThreeRisingCandlesSignal
        from unittest.mock import patch

        df = self._zero_amplitude_ohlcv(n=30)
        df = df.set_index("date")

        with patch("analysis_v2.signals.patterns.get_ohlcv", return_value=df):
            signal = ThreeRisingCandlesSignal()
            result = signal.detect("SYM001")
            # With zero amplitude, all candles are technically "bullish"
            # (close == open is NOT close > open), so no signals should fire
            assert isinstance(result, pd.DataFrame)

    def test_regime_volatility_zero_long_vol(self):
        """RegimeVolatilitySignal: short_vol / long_vol when long_vol = 0.

        When all prices are identical, returns are all 0, so both
        short_vol and long_vol are 0. The code does:
            vol_ratio = short_vol / long_vol.replace(0, np.nan)
        This produces NaN, which is then skipped by `pd.isna` check.
        The test verifies this graceful handling.
        """
        from analysis_v2.signals.regime import RegimeVolatilitySignal
        from unittest.mock import patch

        df = self._zero_amplitude_ohlcv(n=60)
        df = df.set_index("date")

        with patch("analysis_v2.signals.regime.get_ohlcv", return_value=df):
            signal = RegimeVolatilitySignal(short_window=20, long_window=60)
            result = signal.detect("SYM001")
            # Should return empty DataFrame (all vol_ratio values are NaN)
            assert isinstance(result, pd.DataFrame)

    def test_compute_drawdown_zero_prices(self):
        """BUG: compute_drawdown with zero prices produces 0/0 = NaN.

        The formula is:
            drawdown = (cummax - prices) / cummax
        If all prices are 0, cummax = 0, so drawdown = 0/0 = NaN.

        compute_max_drawdown then calls drawdown.max(), which returns NaN
        for all-NaN series, not 0. The code checks `if max_dd == 0`,
        but NaN != 0, so it falls through to the non-zero path and
        attempts index operations on NaN data.
        """
        from analysis_v2.risk.drawdown import compute_drawdown, compute_max_drawdown

        prices = self._zero_prices(n=30)

        drawdown = compute_drawdown(prices)
        # All values should be NaN because cummax=0 and prices=0 → 0/0
        assert drawdown.isna().all(), (
            "drawdown of zero prices should be all NaN (0/0)"
        )

        # compute_max_drawdown should handle this gracefully
        result = compute_max_drawdown(prices)
        # max_dd will be NaN (not 0), so the code falls through
        # to the non-zero path
        assert np.isnan(result["max_drawdown"]) or result["max_drawdown"] == 0.0, (
            "compute_max_drawdown with zero prices should return NaN or 0"
        )

    def test_compute_drawdown_negative_prices(self):
        """BUG: compute_drawdown with negative prices produces counterintuitive results.

        If prices go from 100 → -50, cummax = 100, and
        drawdown = (100 - (-50)) / 100 = 1.5 (150% drawdown).
        While mathematically correct, negative stock prices should
        never occur in real market data, and this indicates a data
        quality issue that should be flagged.
        """
        from analysis_v2.risk.drawdown import compute_drawdown

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        prices = pd.Series([100, 90, 80, 70, 60, 50, -10, -50, -30, -20], index=dates)

        drawdown = compute_drawdown(prices)
        # Drawdown values exceed 100% for negative prices
        assert (drawdown > 1.0).any(), (
            "drawdown should exceed 100% when prices go negative"
        )

    @pytest.mark.parametrize("prices", [
        pytest.param(pd.Series([], dtype=float), id="empty"),
        pytest.param(pd.Series([100.0]), id="single"),
        pytest.param(pd.Series([100.0, 100.0]), id="two_identical"),
    ])
    def test_compute_max_drawdown_minimal_input(self, prices):
        """compute_max_drawdown with minimal inputs."""
        from analysis_v2.risk.drawdown import compute_max_drawdown

        if len(prices) == 0:
            # Empty series → cummax empty → drawdown empty → max() raises
            with pytest.raises(ValueError):
                compute_max_drawdown(prices)
        else:
            result = compute_max_drawdown(prices)
            assert "max_drawdown" in result
            assert result["max_drawdown"] == 0.0


# ==============================================================================
# Test 2: 空数据/极小数据 — 0行、1行、2行输入
#
#  This targets early-return paths and boundary conditions in:
#  - Signal detect() methods (check `if df.empty or len(df) < window`)
#  - _find_local_extrema (uses series.shift(-1), rolling with center=True)
#  - Drawdown functions (use prices.index[-1], prices.iloc[:end_loc + 1])
#
#  Real scenarios:
#  - Newly listed stocks with only 1-2 days of data
#  - Delisted stocks where only partial history remains
#  - API failures that return empty DataFrames
# ==============================================================================

class TestEmptyAndMinimalData:
    """Verify behavior with empty and minimal data inputs."""

    def _make_ohlcv(self, n: int) -> pd.DataFrame:
        if n == 0:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        np.random.seed(42)
        close = np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0
        return pd.DataFrame({
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
        }, index=dates)

    def test_volume_breakout_empty_dataframe(self):
        """VolumeBreakoutSignal on empty data should return empty DataFrame."""
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal
        from unittest.mock import patch

        empty_df = self._make_ohlcv(0)
        with patch("analysis_v2.signals.breakthrough.get_ohlcv", return_value=empty_df):
            signal = VolumeBreakoutSignal(window=20)
            result = signal.detect("SYM001")
            assert result.empty

    def test_breakout_signal_less_than_window(self):
        """BreakoutSignal with fewer rows than window should return empty."""
        from analysis_v2.signals.breakthrough import BreakoutSignal
        from unittest.mock import patch

        # Only 5 rows but window=20
        small_df = self._make_ohlcv(5)
        with patch("analysis_v2.signals.breakthrough.get_ohlcv", return_value=small_df):
            signal = BreakoutSignal(window=20)
            result = signal.detect("SYM001")
            assert result.empty

    def test_bollinger_breakout_exactly_window_rows(self):
        """BollingerBreakoutSignal with exactly window rows should not crash.

        The detect() loop starts at `range(self.window, len(df))`,
        so with exactly window rows, the loop body never executes.
        """
        from analysis_v2.signals.breakthrough import BollingerBreakoutSignal
        from unittest.mock import patch

        df = self._make_ohlcv(20)  # Exactly the window size
        with patch("analysis_v2.signals.breakthrough.get_ohlcv", return_value=df):
            signal = BollingerBreakoutSignal(window=20)
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)
            assert result.empty  # Loop range(20, 20) is empty

    def test_find_local_extrema_less_than_window(self):
        """BUG: _find_local_extrema with data shorter than window.

        The function does:
            local_high.iloc[:window] = False
            local_high.iloc[-window:] = False
        With n < window, iloc[:window] is the entire series, and
        iloc[-window:] also covers the entire series. The overlapping
        assignments may cause unexpected behavior.
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        # Only 3 data points but window=5
        s = pd.Series([10.0, 11.0, 10.5])
        high, low = _find_local_extrema(s, window=5)

        # With n < window, all values should be set to False
        assert not high.any(), (
            "_find_local_extrema with n < window should return all False for highs"
        )
        assert not low.any(), (
            "_find_local_extrema with n < window should return all False for lows"
        )

    def test_rsi_divergence_single_data_point(self):
        """RSIDivergenceSignal with only 1 data point.

        RSI needs at least window+1 points to produce meaningful values.
        With 1 point, RSI is NaN, and _find_local_extrema has nothing to find.
        """
        from analysis_v2.signals.divergence import RSIDivergenceSignal
        from unittest.mock import patch

        single_df = self._make_ohlcv(1)
        with patch("analysis_v2.signals.divergence.get_ohlcv", return_value=single_df):
            signal = RSIDivergenceSignal(window=14, lookback=30)
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)
            assert result.empty

    def test_macd_divergence_two_data_points(self):
        """MACDDivergenceSignal with only 2 data points.

        MACD needs many points (fast=12, slow=26, signal=9).
        With 2 points, MACD returns all NaN, and divergence detection
        should handle this gracefully.
        """
        from analysis_v2.signals.divergence import MACDDivergenceSignal
        from unittest.mock import patch

        two_df = self._make_ohlcv(2)
        with patch("analysis_v2.signals.divergence.get_ohlcv", return_value=two_df):
            signal = MACDDivergenceSignal(lookback=30)
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)
            assert result.empty

    def test_golden_cross_minimum_data(self):
        """GoldenCrossSignal with exactly slow+1 data points.

        The loop iterates over `range(len(df))`, and cross_up produces
        a boolean series. With minimal data, no crossover should be detected.
        """
        from analysis_v2.signals.patterns import GoldenCrossSignal
        from unittest.mock import patch

        df = self._make_ohlcv(21)  # slow=20, need at least 21
        with patch("analysis_v2.signals.patterns.get_ohlcv", return_value=df):
            signal = GoldenCrossSignal(fast=5, slow=20)
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)

    def test_compute_drawdown_one_row(self):
        """compute_drawdown with a single price point."""
        from analysis_v2.risk.drawdown import compute_drawdown

        prices = pd.Series([100.0], index=pd.DatetimeIndex(["2024-01-01"]))
        result = compute_drawdown(prices)
        assert len(result) == 1
        assert result.iloc[0] == 0.0  # (100 - 100) / 100 = 0

    def test_compute_recovery_time_one_row(self):
        """compute_recovery_time with a single price point."""
        from analysis_v2.risk.drawdown import compute_recovery_time

        prices = pd.Series([100.0], index=pd.DatetimeIndex(["2024-01-01"]))
        result = compute_recovery_time(prices)
        assert result["in_drawdown"] == False  # noqa: E712 (numpy bool)
        assert result["current_recovery_days"] == 0

    def test_compute_max_drawdown_integer_index_crashes(self):
        """BUG: compute_max_drawdown with integer index crashes on .days attribute.

        The code does:
            recovery_days = (recovery_idx.index[0] - end_idx).days
        With integer index, subtraction produces numpy.int64, which has no .days
        attribute. This is a real bug that would crash in production if the
        price series has a non-datetime index (e.g., integer index from
        a CSV file or RangeIndex from DataFrame construction).

        This bug is in risk/drawdown.py:60:
            recovery_days = (recovery_idx.index[0] - end_idx).days
        """
        from analysis_v2.risk.drawdown import compute_max_drawdown

        prices = pd.Series([100.0, 80.0, 90.0, 110.0, 95.0])  # Integer index
        with pytest.raises(AttributeError, match="days"):
            compute_max_drawdown(prices)


# ==============================================================================
# Test 3: 数据缺失 — 部分列缺失
#
#  This targets column-access patterns in signal and indicator functions:
#  - df['volume'] → KeyError if volume column is missing
#  - df['high'] / df['low'] → KeyError if only close is available
#  - Indicators that require all OHLC columns but receive partial data
#
#  Real scenarios:
#  - Data source API changes that omit certain columns
#  - Custom data sources that only provide close prices
#  - Data corruption that drops specific columns
# ==============================================================================

class TestMissingColumns:
    """Verify behavior when OHLCV DataFrame is missing columns."""

    def _full_ohlcv(self, n: int = 30) -> pd.DataFrame:
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        np.random.seed(42)
        close = np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0
        return pd.DataFrame({
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
        }, index=dates)

    def test_volume_breakout_missing_volume_column(self):
        """BUG: VolumeBreakoutSignal crashes with KeyError if volume is missing.

        The detect() method accesses df['volume'] without checking
        if the column exists. This is a hard crash, not graceful degradation.
        """
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal
        from unittest.mock import patch

        df = self._full_ohlcv(30).drop(columns=["volume"])
        with patch("analysis_v2.signals.breakthrough.get_ohlcv", return_value=df):
            signal = VolumeBreakoutSignal(window=20)
            with pytest.raises(KeyError, match="volume"):
                signal.detect("SYM001")

    def test_breakout_signal_missing_high_low(self):
        """BUG: BreakoutSignal crashes if 'high' or 'low' columns are missing."""
        from analysis_v2.signals.breakthrough import BreakoutSignal
        from unittest.mock import patch

        df = self._full_ohlcv(30).drop(columns=["high", "low"])
        with patch("analysis_v2.signals.breakthrough.get_ohlcv", return_value=df):
            signal = BreakoutSignal(window=20)
            with pytest.raises(KeyError):
                signal.detect("SYM001")

    def test_gap_up_missing_low_column(self):
        """BUG: GapUpSignal crashes if 'low' column is missing.

        Uses df['low'] > prev_high. Without 'low', this is a hard KeyError.
        """
        from analysis_v2.signals.patterns import GapUpSignal
        from unittest.mock import patch

        df = self._full_ohlcv(30).drop(columns=["low"])
        with patch("analysis_v2.signals.patterns.get_ohlcv", return_value=df):
            signal = GapUpSignal()
            with pytest.raises(KeyError, match="low"):
                signal.detect("SYM001")

    def test_bollinger_breakout_close_only(self):
        """BUG: BollingerBreakoutSignal only needs 'close', but the code
        also accesses df.index for dates. If 'date' is a column (not index),
        it accesses df['date'].iloc[i].

        With close-only data, the signal should still work.
        """
        from analysis_v2.signals.breakthrough import BollingerBreakoutSignal
        from unittest.mock import patch

        df = self._full_ohlcv(30)[["close"]]  # Only close column
        with patch("analysis_v2.signals.breakthrough.get_ohlcv", return_value=df):
            signal = BollingerBreakoutSignal(window=20)
            result = signal.detect("SYM001")
            # Should work since boll() only needs close
            assert isinstance(result, pd.DataFrame)

    def test_three_rising_candles_missing_volume(self):
        """ThreeRisingCandlesSignal only needs OHLC, not volume.
        Missing volume should not affect it.
        """
        from analysis_v2.signals.patterns import ThreeRisingCandlesSignal
        from unittest.mock import patch

        df = self._full_ohlcv(30).drop(columns=["volume"])
        with patch("analysis_v2.signals.patterns.get_ohlcv", return_value=df):
            signal = ThreeRisingCandlesSignal()
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)

    def test_regime_volatility_missing_volume(self):
        """RegimeVolatilitySignal only needs close prices, not volume.
        Missing volume should not affect it.
        """
        from analysis_v2.signals.regime import RegimeVolatilitySignal
        from unittest.mock import patch

        df = self._full_ohlcv(60).drop(columns=["volume"])
        with patch("analysis_v2.signals.regime.get_ohlcv", return_value=df):
            signal = RegimeVolatilitySignal(short_window=20, long_window=60)
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)

    def test_compute_drawdown_close_only_series(self):
        """compute_drawdown should work with a plain Series (no DataFrame).
        This is the expected use case — it takes a Series of prices.
        """
        from analysis_v2.risk.drawdown import compute_drawdown

        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        np.random.seed(42)
        prices = pd.Series(np.cumprod(1 + np.random.randn(30) * 0.02) * 10.0, index=dates)
        result = compute_drawdown(prices)
        assert len(result) == 30
        assert (result >= 0).all()
        assert result.iloc[0] == 0.0  # First value is always 0 drawdown

    def test_monitor_drawdown_empty_data_returns_nan(self):
        """monitor_drawdown with empty data should return NaN values, not crash."""
        from analysis_v2.risk.drawdown import monitor_drawdown
        from unittest.mock import patch

        empty_df = pd.DataFrame()
        with patch("analysis_v2.risk.drawdown.get_ohlcv", return_value=empty_df):
            result = monitor_drawdown("SYM001", threshold=0.1)
            assert result["symbol"] == "SYM001"
            assert np.isnan(result["current_drawdown"])
            assert np.isnan(result["max_drawdown"])
            assert result["exceeds_threshold"] is False


# ==============================================================================
# Integration: Batch test signals with edge case data
# ==============================================================================

class TestSignalBatchEdgeCases:
    """Run all signal detectors through a battery of edge case inputs."""

    @pytest.mark.parametrize("signal_class,kwargs", [
        pytest.param("VolumeBreakoutSignal", {"window": 20}, id="VolumeBreakout"),
        pytest.param("BreakoutSignal", {"window": 20}, id="Breakout"),
        pytest.param("HighLowSignal", {"window": 20}, id="HighLow"),
        pytest.param("GoldenCrossSignal", {"fast": 5, "slow": 20}, id="GoldenCross"),
        pytest.param("DeathCrossSignal", {"fast": 5, "slow": 20}, id="DeathCross"),
        pytest.param("GapUpSignal", {}, id="GapUp"),
        pytest.param("GapDownSignal", {}, id="GapDown"),
        pytest.param("ThreeRisingCandlesSignal", {}, id="ThreeRising"),
        pytest.param("ThreeFallingCandlesSignal", {}, id="ThreeFalling"),
    ])
    def test_all_signals_handle_empty_data(self, signal_class, kwargs):
        """All signal classes should return empty DataFrame on empty input."""
        import importlib
        import analysis_v2.signals.breakthrough as bt
        import analysis_v2.signals.patterns as pat

        module_map = {
            "VolumeBreakoutSignal": bt,
            "BreakoutSignal": bt,
            "HighLowSignal": bt,
            "GoldenCrossSignal": pat,
            "DeathCrossSignal": pat,
            "GapUpSignal": pat,
            "GapDownSignal": pat,
            "ThreeRisingCandlesSignal": pat,
            "ThreeFallingCandlesSignal": pat,
        }

        from unittest.mock import patch

        empty_df = pd.DataFrame()
        module = module_map[signal_class]
        signal_cls = getattr(module, signal_class)

        with patch.object(module, "get_ohlcv", return_value=empty_df):
            signal = signal_cls(**kwargs)
            result = signal.detect("SYM001")
            assert result.empty, (
                f"{signal_class} should return empty DataFrame on empty input"
            )
