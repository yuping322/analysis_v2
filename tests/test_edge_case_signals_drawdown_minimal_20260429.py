"""Edge case tests targeting signals/ layer and risk/drawdown.py — audit-identified as ZERO test coverage.

Angles:
  1. Minimal data (0/1/2 rows) passed to signal detectors
  2. Type pollution (string/bool columns where numeric expected)
  3. Degenerate _find_local_extrema (all-identical series, insufficient length)
  4. compute_max_drawdown with integer index (not DatetimeIndex)
  5. Drawdown functions with empty series
  6. Candle pattern zero amplitude causing ZeroDivisionError

Run with:
    python -m pytest /sessions/upbeat-charming-fermi/mnt/outputs/test_edge_case_signals_drawdown_minimal_20260429.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

# ==============================================================================
# Test 1 — Minimal data (0/1/2 rows) passed to signal detectors
# ==============================================================================

class TestSignalsMinimalData:
    """Signal detectors with 0/1/2-row DataFrames — expecting graceful empty returns."""

    @staticmethod
    def _make_ohlcv(n_rows: int, symbol: str = "SYM001") -> pd.DataFrame:
        dates = pd.date_range("2024-01-01", periods=n_rows, freq="D")
        base = {"open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1e6}
        records = []
        for i in range(n_rows):
            records.append({**base, "date": dates[i], "symbol": symbol})
        return pd.DataFrame(records)

    @staticmethod
    def _mock_ds(df: pd.DataFrame) -> MagicMock:
        ds = MagicMock()
        ds.get_stock_daily.return_value = df
        return ds

    @pytest.mark.parametrize("signal_cls,signal_kwargs", [
        ("VolumeBreakoutSignal", {"window": 20, "multiplier": 2.0}),
        ("BreakoutSignal",       {"window": 20}),
        ("BollingerBreakoutSignal", {"window": 20}),
        ("GoldenCrossSignal",    {"fast": 5, "slow": 20}),
        ("DeathCrossSignal",     {"fast": 5, "slow": 20}),
        ("GapUpSignal",          {}),
        ("GapDownSignal",        {}),
        ("ThreeRisingCandlesSignal", {}),
        ("ThreeFallingCandlesSignal", {}),
        ("RSIDivergenceSignal",  {"window": 14, "lookback": 30}),
        ("MACDDivergenceSignal", {"lookback": 30}),
    ])
    def test_zero_rows_returns_empty_dataframe(self, signal_cls, signal_kwargs):
        from analysis_v2.signals.breakthrough import (
            VolumeBreakoutSignal, BreakoutSignal, BollingerBreakoutSignal,
        )
        from analysis_v2.signals.patterns import (
            GoldenCrossSignal, DeathCrossSignal, GapUpSignal, GapDownSignal,
            ThreeRisingCandlesSignal, ThreeFallingCandlesSignal,
        )
        from analysis_v2.signals.divergence import RSIDivergenceSignal, MACDDivergenceSignal

        cls_map = {
            "VolumeBreakoutSignal": VolumeBreakoutSignal,
            "BreakoutSignal": BreakoutSignal,
            "BollingerBreakoutSignal": BollingerBreakoutSignal,
            "GoldenCrossSignal": GoldenCrossSignal,
            "DeathCrossSignal": DeathCrossSignal,
            "GapUpSignal": GapUpSignal,
            "GapDownSignal": GapDownSignal,
            "ThreeRisingCandlesSignal": ThreeRisingCandlesSignal,
            "ThreeFallingCandlesSignal": ThreeFallingCandlesSignal,
            "RSIDivergenceSignal": RSIDivergenceSignal,
            "MACDDivergenceSignal": MACDDivergenceSignal,
        }

        signal = cls_map[signal_cls](**signal_kwargs, data_source=self._mock_ds(pd.DataFrame()))
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame), f"{signal_cls} did not return a DataFrame"
        assert result.empty, f"{signal_cls} with 0 rows should return empty DataFrame, got {len(result)} rows"
        for col in ['date', 'type', 'direction', 'strength', 'metadata']:
            assert col in result.columns, f"{signal_cls} missing column '{col}' in empty result"

    @pytest.mark.parametrize("signal_cls,signal_kwargs", [
        ("VolumeBreakoutSignal", {"window": 20, "multiplier": 2.0}),
        ("BreakoutSignal",       {"window": 20}),
        ("BollingerBreakoutSignal", {"window": 20}),
        ("GoldenCrossSignal",    {"fast": 5, "slow": 20}),
        ("DeathCrossSignal",     {"fast": 5, "slow": 20}),
        ("GapUpSignal",          {}),
        ("GapDownSignal",        {}),
        ("ThreeRisingCandlesSignal", {}),
        ("ThreeFallingCandlesSignal", {}),
        ("RSIDivergenceSignal",  {"window": 14, "lookback": 30}),
        ("MACDDivergenceSignal", {"lookback": 30}),
    ])
    def test_one_row_returns_empty_dataframe(self, signal_cls, signal_kwargs):
        from analysis_v2.signals.breakthrough import (
            VolumeBreakoutSignal, BreakoutSignal, BollingerBreakoutSignal,
        )
        from analysis_v2.signals.patterns import (
            GoldenCrossSignal, DeathCrossSignal, GapUpSignal, GapDownSignal,
            ThreeRisingCandlesSignal, ThreeFallingCandlesSignal,
        )
        from analysis_v2.signals.divergence import RSIDivergenceSignal, MACDDivergenceSignal

        cls_map = {
            "VolumeBreakoutSignal": VolumeBreakoutSignal,
            "BreakoutSignal": BreakoutSignal,
            "BollingerBreakoutSignal": BollingerBreakoutSignal,
            "GoldenCrossSignal": GoldenCrossSignal,
            "DeathCrossSignal": DeathCrossSignal,
            "GapUpSignal": GapUpSignal,
            "GapDownSignal": GapDownSignal,
            "ThreeRisingCandlesSignal": ThreeRisingCandlesSignal,
            "ThreeFallingCandlesSignal": ThreeFallingCandlesSignal,
            "RSIDivergenceSignal": RSIDivergenceSignal,
            "MACDDivergenceSignal": MACDDivergenceSignal,
        }

        signal = cls_map[signal_cls](**signal_kwargs, data_source=self._mock_ds(self._make_ohlcv(1)))
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame)
        assert result.empty, f"{signal_cls} with 1 row should return empty DataFrame, got {len(result)} rows"

    def test_three_rising_candles_two_rows_returns_empty(self):
        from analysis_v2.signals.patterns import ThreeRisingCandlesSignal
        signal = ThreeRisingCandlesSignal(data_source=self._mock_ds(self._make_ohlcv(2)))
        result = signal.detect("SYM001")
        assert isinstance(result, pd.DataFrame)
        assert result.empty, "ThreeRisingCandlesSignal with 2 rows should return empty"

    def test_three_falling_candles_two_rows_returns_empty(self):
        from analysis_v2.signals.patterns import ThreeFallingCandlesSignal
        signal = ThreeFallingCandlesSignal(data_source=self._mock_ds(self._make_ohlcv(2)))
        result = signal.detect("SYM001")
        assert isinstance(result, pd.DataFrame)
        assert result.empty, "ThreeFallingCandlesSignal with 2 rows should return empty"

    def test_volume_breakout_exactly_window_rows(self):
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal
        df = self._make_ohlcv(20)
        signal = VolumeBreakoutSignal(window=20, multiplier=2.0, data_source=self._mock_ds(df))
        result = signal.detect("SYM001")
        assert isinstance(result, pd.DataFrame)

    def test_rsi_divergence_exactly_needed_rows(self):
        from analysis_v2.signals.divergence import RSIDivergenceSignal
        df = self._make_ohlcv(54)
        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=self._mock_ds(df))
        result = signal.detect("SYM001")
        assert isinstance(result, pd.DataFrame)


# ==============================================================================
# Test 2 — Type pollution: string/bool columns where numeric expected
# ==============================================================================

class TestSignalsTypePollution:
    """Signal and risk functions with string/bool/None values in numeric columns."""

    @staticmethod
    def _polluted_ohlcv(polluted_col: str, polluted_vals: list) -> pd.DataFrame:
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        base = {
            "date": dates, "symbol": ["SYM001"] * 30,
            "open": [10.0] * 30, "high": [10.5] * 30,
            "low": [9.5] * 30, "close": [10.0] * 30,
            "volume": [1e6] * 30,
        }
        base[polluted_col] = polluted_vals
        return pd.DataFrame(base)

    @staticmethod
    def _mock_ds(df: pd.DataFrame) -> MagicMock:
        ds = MagicMock()
        ds.get_stock_daily.return_value = df
        return ds

    def test_volume_breakout_string_volume_raises_or_silent_nan(self):
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal
        polluted = self._polluted_ohlcv("volume", ["N/A"] * 30)
        signal = VolumeBreakoutSignal(window=20, data_source=self._mock_ds(polluted))
        try:
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)
        except (TypeError, ValueError):
            pass

    def test_rsi_divergence_string_close_raises_typeerror(self):
        from analysis_v2.signals.divergence import RSIDivergenceSignal
        polluted = self._polluted_ohlcv("close", ["N/A"] + [10.0] * 29)
        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=self._mock_ds(polluted))
        with pytest.raises(TypeError):
            signal.detect("SYM001")

    def test_rsi_divergence_all_string_close_raises_typeerror(self):
        from analysis_v2.signals.divergence import RSIDivergenceSignal
        polluted = self._polluted_ohlcv("close", ["abc"] * 30)
        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=self._mock_ds(polluted))
        with pytest.raises(TypeError):
            signal.detect("SYM001")

    def test_bollinger_breakout_bool_close_silent_nan(self):
        from analysis_v2.signals.breakthrough import BollingerBreakoutSignal
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        df = pd.DataFrame({
            "date": dates, "symbol": ["SYM001"] * 30,
            "open": [10.0] * 30, "high": [10.5] * 30,
            "low": [9.5] * 30,
            "close": [True] * 30,
            "volume": [1e6] * 30,
        })
        signal = BollingerBreakoutSignal(window=20, data_source=self._mock_ds(df))
        result = signal.detect("SYM001")
        assert isinstance(result, pd.DataFrame)

    def test_compute_drawdown_all_zero_prices(self):
        from analysis_v2.backtesting.risk_drawdown import compute_drawdown
        zero_prices = pd.Series([0.0] * 10, index=pd.date_range("2024-01-01", periods=10))
        result = compute_drawdown(zero_prices)
        assert isinstance(result, pd.Series)
        # All-zero prices: cummax stays 0, so (0-0)/0 = 0/0 = NaN in pandas
        # But with our fix, cummax[-1] == 0 returns 0.0 series
        assert (result == 0.0).all(), "All-zero prices should produce 0.0 drawdown (cummax is 0)"

    def test_compute_max_drawdown_all_zero_prices(self):
        from analysis_v2.backtesting.risk_drawdown import compute_max_drawdown
        zero_prices = pd.Series([0.0] * 10, index=pd.date_range("2024-01-01", periods=10))
        result = compute_max_drawdown(zero_prices)
        assert isinstance(result, dict)
        assert result['max_drawdown'] == 0.0

    def test_gap_up_none_in_low_column(self):
        from analysis_v2.signals.patterns import GapUpSignal
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        df = pd.DataFrame({
            "date": dates, "symbol": ["SYM001"] * 10,
            "open": [10.0] * 10, "high": [10.5] * 10,
            "low": [None] * 10,
            "close": [10.0] * 10,
            "volume": [1e6] * 10,
        })
        signal = GapUpSignal(data_source=self._mock_ds(df))
        with pytest.raises(TypeError):
            signal.detect("SYM001")


# ==============================================================================
# Test 3 — Degenerate _find_local_extrema
# ==============================================================================

class TestDivergenceDegenerateExtrema:
    """_find_local_extrema on degenerate data (all-same, too-short series)."""

    @staticmethod
    def _mock_ds(df: pd.DataFrame) -> MagicMock:
        ds = MagicMock()
        ds.get_stock_daily.return_value = df
        return ds

    @staticmethod
    def _make_ohlcv(n_rows: int) -> pd.DataFrame:
        dates = pd.date_range("2024-01-01", periods=n_rows, freq="D")
        base = {"open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1e6}
        records = []
        for i in range(n_rows):
            records.append({**base, "date": dates[i], "symbol": "SYM001"})
        return pd.DataFrame(records)

    def test_rsi_divergence_flat_price_all_identical(self):
        from analysis_v2.signals.divergence import RSIDivergenceSignal
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        df = pd.DataFrame({
            "date": dates, "symbol": ["SYM001"] * 60,
            "open": [10.0] * 60, "high": [10.1] * 60,
            "low": [9.9] * 60, "close": [10.0] * 60,
            "volume": [1e6] * 60,
        })
        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=self._mock_ds(df))
        result = signal.detect("SYM001")
        assert isinstance(result, pd.DataFrame)
        assert result.empty, "Flat price (all identical) should produce no divergence signals"

    def test_rsi_divergence_insufficient_length(self):
        from analysis_v2.signals.divergence import RSIDivergenceSignal
        df = self._make_ohlcv(10)
        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=self._mock_ds(df))
        result = signal.detect("SYM001")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_find_local_extrema_all_nan(self):
        from analysis_v2.signals.divergence import _find_local_extrema
        series = pd.Series([np.nan] * 20, index=pd.date_range("2024-01-01", periods=20))
        local_high, local_low = _find_local_extrema(series, window=5)
        assert isinstance(local_high, pd.Series)
        assert isinstance(local_low, pd.Series)
        assert not local_high.any()
        assert not local_low.any()

    def test_find_local_extrema_single_unique_value(self):
        from analysis_v2.signals.divergence import _find_local_extrema
        series = pd.Series([5.0] * 30, index=pd.date_range("2024-01-01", periods=30))
        local_high, local_low = _find_local_extrema(series, window=5)
        assert isinstance(local_high, pd.Series)
        assert isinstance(local_low, pd.Series)
        assert not local_high.any()
        assert not local_low.any()

    def test_find_local_extrema_window_exceeds_series_length(self):
        from analysis_v2.signals.divergence import _find_local_extrema
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0],
                          index=pd.date_range("2024-01-01", periods=5))
        local_high, local_low = _find_local_extrema(series, window=10)
        assert isinstance(local_high, pd.Series)
        assert isinstance(local_low, pd.Series)
        assert not local_high.any()
        assert not local_low.any()


# ==============================================================================
# Test 4 — compute_max_drawdown with non-DatetimeIndex (integer index)
# ==============================================================================

class TestDrawdownIntegerIndex:
    """compute_max_drawdown with integer index (not DatetimeIndex)."""

    def test_compute_max_drawdown_integer_index(self):
        from analysis_v2.backtesting.risk_drawdown import compute_max_drawdown
        prices = pd.Series([100.0, 90.0, 80.0, 70.0, 60.0, 55.0, 50.0, 40.0, 30.0, 20.0],
                          index=list(range(10)))
        try:
            result = compute_max_drawdown(prices)
            assert isinstance(result, dict)
            assert 'max_drawdown' in result
            assert 'start_date' in result
            assert 'end_date' in result
            assert abs(result['max_drawdown'] - 0.80) < 0.001, \
                f"Expected max_drawdown=0.80, got {result['max_drawdown']}"
        except TypeError as e:
            pytest.fail(f"compute_max_drawdown fails with integer index: {e}")

    def test_monitor_drawdown_from_prices_integer_index(self):
        from analysis_v2.backtesting.risk_drawdown import monitor_drawdown_from_prices
        prices = pd.Series([100.0, 90.0, 80.0, 70.0, 60.0, 55.0, 50.0, 40.0, 30.0, 20.0],
                          index=list(range(10)))
        result = monitor_drawdown_from_prices(prices, threshold=0.1)
        assert isinstance(result, dict)
        assert 'current_drawdown' in result
        assert abs(result['current_drawdown'] - 0.80) < 0.001


# ==============================================================================
# Test 5 — Drawdown functions with empty series
# ==============================================================================

class TestDrawdownEmpty:
    """Drawdown functions with empty series."""

    def test_compute_recovery_time_empty_series(self):
        from analysis_v2.backtesting.risk_drawdown import compute_recovery_time
        empty_prices = pd.Series(dtype=float)
        result = compute_recovery_time(empty_prices)
        assert isinstance(result, dict)
        assert result['max_recovery_days'] == 0
        assert result['current_recovery_days'] == 0
        assert result['in_drawdown'] is False

    def test_compute_max_drawdown_empty_series(self):
        from analysis_v2.backtesting.risk_drawdown import compute_max_drawdown
        empty_prices = pd.Series(dtype=float)
        result = compute_max_drawdown(empty_prices)
        assert isinstance(result, dict)
        assert result['max_drawdown'] == 0.0

    def test_compute_drawdown_empty_series(self):
        from analysis_v2.backtesting.risk_drawdown import compute_drawdown
        empty_prices = pd.Series(dtype=float)
        result = compute_drawdown(empty_prices)
        assert isinstance(result, pd.Series)
        assert result.empty

    def test_monitor_drawdown_from_prices_empty_series(self):
        from analysis_v2.backtesting.risk_drawdown import monitor_drawdown_from_prices
        empty_prices = pd.Series(dtype=float)
        result = monitor_drawdown_from_prices(empty_prices, threshold=0.1)
        assert isinstance(result, dict)
        assert np.isnan(result['current_drawdown'])
        assert np.isnan(result['max_drawdown'])
        assert result['alert'] is False


# ==============================================================================
# Test 6 — Candle pattern zero amplitude causing ZeroDivisionError
# ==============================================================================

class TestCandlePatternZeroAmplitude:
    """ThreeRisingCandlesSignal with degenerate candles (zero amplitude)."""

    @staticmethod
    def _mock_ds(df: pd.DataFrame) -> MagicMock:
        ds = MagicMock()
        ds.get_stock_daily.return_value = df
        return ds

    def test_three_rising_zero_amplitude_do_not_divide_by_zero(self):
        from analysis_v2.signals.patterns import ThreeRisingCandlesSignal
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        df = pd.DataFrame({
            "date": dates, "symbol": ["SYM001"] * 10,
            "open": [10.0] * 10, "high": [10.0] * 10,
            "low": [10.0] * 10, "close": [10.0] * 10,
            "volume": [1e6] * 10,
        })
        signal = ThreeRisingCandlesSignal(min_body_ratio=0.0, data_source=self._mock_ds(df))
        try:
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)
        except ZeroDivisionError:
            pytest.fail("ThreeRisingCandlesSignal raises ZeroDivisionError when amplitude=0")

    def test_three_falling_zero_amplitude_do_not_divide_by_zero(self):
        from analysis_v2.signals.patterns import ThreeFallingCandlesSignal
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        df = pd.DataFrame({
            "date": dates, "symbol": ["SYM001"] * 10,
            "open": [10.0] * 10, "high": [10.0] * 10,
            "low": [10.0] * 10, "close": [10.0] * 10,
            "volume": [1e6] * 10,
        })
        signal = ThreeFallingCandlesSignal(min_body_ratio=0.0, data_source=self._mock_ds(df))
        try:
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)
        except ZeroDivisionError:
            pytest.fail("ThreeFallingCandlesSignal raises ZeroDivisionError when amplitude=0")

    def test_gap_up_zero_prev_high_divide_by_zero(self):
        from analysis_v2.signals.patterns import GapUpSignal
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "date": dates, "symbol": ["SYM001"] * 5,
            "open": [0.0, 10.0, 10.0, 10.0, 10.0],
            "high": [0.0, 10.5, 10.5, 10.5, 10.5],
            "low":  [0.0, 10.0, 9.5,  9.5,  9.5],
            "close": [0.0, 10.0, 10.0, 10.0, 10.0],
            "volume": [0.0, 1e6, 1e6, 1e6, 1e6],
        })
        signal = GapUpSignal(data_source=self._mock_ds(df))
        try:
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)
        except ZeroDivisionError:
            pytest.fail("GapUpSignal raises ZeroDivisionError when prev_high=0")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
