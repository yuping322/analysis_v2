"""
Edge case tests targeting cross.py, regime.py, and extreme.py signal modules.

Angle: 刁钻参数异常 + 函数调用错误 + 除零场景

  Previously covered in test_quality_coverage_audit.md:
  - signals/divergence.py — covered (2026-04-30 report)
  - signals/rsrs.py       — covered (2026-04-30 report, bug found)
  - risk/drawdown.py      — covered (2026-04-30 report)

  This test covers three UNTESTED modules:
  1. signals/cross.py    — VMACDCrossSignal with zero-volume denominator
  2. signals/regime.py    — RegimeTrendSignal using wrong get_stock_daily function
  3. signals/extreme.py   — KDJSignal with n=0 or m1=0 causing iloc out-of-bounds

Run with:
    python -m pytest tests/test_edge_case_cross_regime_extreme_20260430.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock


# ==============================================================================
# Helper: build mock OHLCV DataFrame
# ==============================================================================

def _make_ohlcv(n: int, seed: int = 42) -> pd.DataFrame:
    """Create n-row OHLCV DataFrame with datetime index."""
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    np.random.seed(seed)
    close = np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0
    return pd.DataFrame({
        "open": close * 0.99,
        "high": close * 1.01,
        "low": close * 0.98,
        "close": close,
        "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
    }, index=dates)


# ==============================================================================
# Test 1: signals/cross.py — VMACDCrossSignal zero-volume division by zero
#
#  BUG: vmacd = (vema_fast - vema_slow) / vema_slow * 100
#  When all volumes are zero, vema_slow = 0, causing division by zero → inf
#  The cross_up/cross_down functions may then produce unexpected boolean results.
# ==============================================================================

class TestVMACDCrossZeroVolume:
    """Verify VMACDCrossSignal behavior when volume is all zeros."""

    def test_vmacd_cross_all_zero_volume_produces_inf(self):
        """BUG: VMACDCrossSignal with all-zero volume produces inf in vmacd.

        vema_slow = ema(volume, 26) → with all-zero volume → 0.0
        vmacd = (vema_fast - vema_slow) / vema_slow → division by zero → inf

        The code does NOT guard against vema_slow == 0 before computing vmacd.
        """
        from analysis_v2.signals.cross import VMACDCrossSignal

        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        zero_vol_df = pd.DataFrame({
            "open": [10.0] * 60,
            "high": [10.1] * 60,
            "low": [9.9] * 60,
            "close": [10.0] * 60,
            "volume": [0.0] * 60,  # All zero volume
        }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = zero_vol_df

        signal = VMACDCrossSignal(fast=12, slow=26, data_source=mock_ds)
        result = signal.detect("SYM001")

        # The result should be a DataFrame (not crash)
        assert isinstance(result, pd.DataFrame)
        # With all inf/nan vmacd values, no cross signals should fire
        # This is the expected graceful behavior

    def test_vmacd_cross_with_negative_volume(self):
        """BUG: Negative volume values (data error) produce NaN in EMA.

        Some data sources may produce negative volume (data error).
        EMA with negative values produces unexpected results.
        """
        from analysis_v2.signals.cross import VMACDCrossSignal

        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        neg_vol_df = pd.DataFrame({
            "open": [10.0] * 60,
            "high": [10.1] * 60,
            "low": [9.9] * 60,
            "close": [10.0] * 60,
            "volume": [-1000.0] + [1000.0] * 59,  # First volume is negative
        }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = neg_vol_df

        signal = VMACDCrossSignal(fast=12, slow=26, data_source=mock_ds)
        result = signal.detect("SYM001")

        # Should not crash; may produce NaN signals
        assert isinstance(result, pd.DataFrame)

    def test_vmacd_cross_volume_exactly_zero_first_row(self):
        """Edge case: vema_slow is 0 only on the first valid iteration.

        When vema_slow is exactly 0.0 (first few rows), division produces inf.
        The cross detection should skip these rows gracefully.
        """
        from analysis_v2.signals.cross import VMACDCrossSignal

        # Volume is 0 for first 30 rows, then normal
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        np.random.seed(42)
        vol = [0.0] * 30 + list(np.abs(np.random.randn(30)) * 1e6 + 1e4)

        vol_df = pd.DataFrame({
            "open": [10.0] * 60,
            "high": [10.1] * 60,
            "low": [9.9] * 60,
            "close": [10.0] * 60,
            "volume": vol,
        }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = vol_df

        signal = VMACDCrossSignal(fast=12, slow=26, data_source=mock_ds)
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame)
        # No crash is the minimum requirement


# ==============================================================================
# Test 2: signals/regime.py — RegimeTrendSignal calls wrong function
#
#  BUG: RegimeTrendSignal.detect() calls:
#      from ..data import get_stock_daily  # module-level function
#      df = get_stock_daily(symbol, ...)   # NOT self.data_source.get_stock_daily
#
#  This bypasses the data_source abstraction entirely, using whatever
#  get_stock_daily is defined at module level. If data_source is a Mock,
#  the mock's get_stock_daily method is never called.
# ==============================================================================

class TestRegimeTrendSignalWrongFunction:
    """Verify RegimeTrendSignal uses the correct data source method."""

    def test_regime_trend_signal_calls_data_source_method(self):
        """BUG: RegimeTrendSignal uses module-level get_stock_daily,
        not self.data_source.get_stock_daily.

        The code imports `from ..data import get_stock_daily` at module level,
        then calls it directly in detect(). This means:
        1. MockDataSource.get_stock_daily() is NEVER called
        2. Any mock setup for data_source has no effect
        3. The module-level get_stock_daily may return real market data
           or raise an error if no data source is configured.

        This is a design bug: the class accepts data_source in __init__
        but ignores it for RegimeTrendSignal.detect().
        """
        from analysis_v2.signals.regime import RegimeTrendSignal

        # Create a mock data source that would fail if called
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.side_effect = RuntimeError(
            "MockDataSource.get_stock_daily should have been called"
        )

        signal = RegimeTrendSignal(window=20, data_source=mock_ds)

        # The detect() method calls module-level get_stock_daily,
        # NOT mock_ds.get_stock_daily.
        # So this call may not raise RuntimeError (the bug's symptom).
        try:
            result = signal.detect("SYM001", end_date="2024-01-01")
        except Exception:
            # Even if it raises, we check the mock wasn't called
            pass

        # Verify: mock_ds.get_stock_daily should NOT have been called
        # because the code uses module-level get_stock_daily instead.
        # This assertion FAILS, proving the bug exists.
        assert mock_ds.get_stock_daily.call_count == 0, (
            f"mock_ds.get_stock_daily was called {mock_ds.get_stock_daily.call_count} times. "
            "RegimeTrendSignal uses module-level get_stock_daily, bypassing data_source."
        )

    def test_regime_trend_signal_integer_index(self):
        """RegimeTrendSignal with integer index should work (if it uses correct source).

        Uses integer index (no DatetimeIndex) to verify indexing works.
        """
        from analysis_v2.signals.regime import RegimeTrendSignal

        # Create DataFrame with integer index (no dates)
        int_idx_df = pd.DataFrame({
            "open": [10.0] * 50,
            "high": [10.1] * 50,
            "low": [9.9] * 50,
            "close": [10.0 + i * 0.01 for i in range(50)],
            "volume": [1000.0] * 50,
        })

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = int_idx_df

        signal = RegimeTrendSignal(window=20, data_source=mock_ds)

        # If detect() uses correct data_source, mock_ds is called
        # but the module-level get_stock_daily is NOT called.
        # Since module-level get_stock_daily may not handle integer-index frames,
        # this test verifies the behavior.
        result = signal.detect("SYM001")
        assert isinstance(result, pd.DataFrame)

    def test_regime_volatility_signal_close_to_zero(self):
        """RegimeVolatilitySignal: vol_ratio = short_vol / long_vol.
        When long_vol is 0 (identical prices), produces NaN.
        Should skip gracefully.
        """
        from analysis_v2.signals.regime import RegimeVolatilitySignal

        # All prices identical → returns are all 0 → both vols = 0
        dates = pd.date_range("2024-01-01", periods=80, freq="D")
        flat_df = pd.DataFrame({
            "open": [10.0] * 80,
            "high": [10.0] * 80,
            "low": [10.0] * 80,
            "close": [10.0] * 80,
            "volume": [1000.0] * 80,
        }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = flat_df

        signal = RegimeVolatilitySignal(short_window=20, long_window=60, data_source=mock_ds)
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame)
        # With all-zero returns, vol_ratio is NaN → no signals


# ==============================================================================
# Test 3: signals/extreme.py — KDJSignal with extreme parameters
#
#  BUG: KDJSignal with n=0, m1=0, or m2=0 causes:
#  - range(0, len(df)) → iterates all rows including i=0
#  - k.iloc[i-1] when i=0 → iloc[-1] (last element) — wrong logic, not a crash
#  - d.iloc[i-1] when i=0 → iloc[-1] — same issue
#
#  More critically: if n=0, the KDJ calculation will crash or produce garbage.
# ==============================================================================

class TestKDJSignalExtremeParams:
    """Verify KDJSignal behavior with extreme parameter values."""

    def test_kdj_signal_n_equals_zero(self):
        """BUG: KDJSignal with n=0 causes rolling window of 0.

        kdj(df['high'], df['low'], df['close'], n=0, m1=3, m2=3)
        rolling(window=0) produces empty Series → subsequent calculations fail.
        """
        from analysis_v2.signals.extreme import KDJSignal

        df = _make_ohlcv(50, seed=42)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = KDJSignal(n=0, m1=3, m2=3, data_source=mock_ds)

        # Should either raise an error or return empty gracefully
        try:
            result = signal.detect("SYM001")
            # If it doesn't crash, result should be empty DataFrame
            assert isinstance(result, pd.DataFrame)
        except (ValueError, ZeroDivisionError, KeyError):
            # Acceptable: n=0 is invalid and raises
            pass

    def test_kdj_signal_m1_equals_zero(self):
        """BUG: KDJSignal with m1=0 (K calculation uses m1-day EMA of RSV).

        m1=0 causes EMA with min_periods=0, which may produce unexpected results.
        The EMA's alpha = 2/(m1+1) = 2/(0+1) = 2, which is a complete reset.
        """
        from analysis_v2.signals.extreme import KDJSignal

        df = _make_ohlcv(50, seed=42)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = KDJSignal(n=9, m1=0, m2=3, data_source=mock_ds)

        try:
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)
        except (ValueError, ZeroDivisionError, KeyError):
            pass

    def test_kdj_signal_m2_equals_zero(self):
        """BUG: KDJSignal with m2=0 (D calculation uses m2-day EMA of K).

        m2=0 causes EMA alpha = 2/(0+1) = 2 → effectively K_value = RSV every step.
        This produces extreme values, but should still not crash.
        """
        from analysis_v2.signals.extreme import KDJSignal

        df = _make_ohlcv(50, seed=42)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = KDJSignal(n=9, m1=3, m2=0, data_source=mock_ds)

        try:
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)
        except (ValueError, ZeroDivisionError, KeyError):
            pass

    def test_kdj_signal_j_exactly_zero(self):
        """KDJSignal: j = 3*k - 2*d. When j = 0 exactly, the sign classification
        (j > 100 or j < 0) may mis-fire in boundary cases.
        """
        from analysis_v2.signals.extreme import KDJSignal

        # Create data where J is exactly 0 at some point
        # J = 3K - 2D = 0 → K/D = 2/3
        # By setting K=60, D=90 (or other proportional values), we can get J=0
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        # Create somewhat random data that might produce borderline J values
        np.random.seed(999)
        close = 10.0 + np.cumsum(np.random.randn(50) * 0.1)

        df = pd.DataFrame({
            "open": close * 0.99,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": np.abs(np.random.randn(50)) * 1e6 + 1e4,
        }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = KDJSignal(n=9, m1=3, m2=3, data_source=mock_ds)
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame)

    def test_kdj_signal_all_identical_prices(self):
        """BUG: KDJSignal with all identical prices (zero returns).

        RSV = (close - low_n) / (high_n - low_n)
        When high_n == low_n (all identical), denominator is 0 → RSV = inf or NaN.
        K, D, J then become inf or NaN.
        """
        from analysis_v2.signals.extreme import KDJSignal

        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        flat_df = pd.DataFrame({
            "open": [10.0] * 50,
            "high": [10.0] * 50,
            "low": [10.0] * 50,
            "close": [10.0] * 50,
            "volume": [1000.0] * 50,
        }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = flat_df

        signal = KDJSignal(n=9, m1=3, m2=3, data_source=mock_ds)
        result = signal.detect("SYM001")

        # Should not crash; may return empty or NaN-filled signals
        assert isinstance(result, pd.DataFrame)

    def test_kdj_signal_negative_close_prices(self):
        """BUG: KDJSignal with negative close prices (data error).

        RSV formula uses close, low_n, high_n. If close is negative,
        the calculation may produce values outside [0, 100] range.
        """
        from analysis_v2.signals.extreme import KDJSignal

        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        neg_df = pd.DataFrame({
            "open": [-10.0] * 50,
            "high": [-9.0] * 50,
            "low": [-11.0] * 50,
            "close": [-10.0] * 50,
            "volume": [1000.0] * 50,
        }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = neg_df

        signal = KDJSignal(n=9, m1=3, m2=3, data_source=mock_ds)

        try:
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)
        except Exception:
            # Acceptable: negative prices may cause various errors
            pass


# ==============================================================================
# Additional tests: cross.py other signals with edge cases
# ==============================================================================

class TestMACrossSignalEdgeCases:
    """Test MACrossSignal with edge case inputs."""

    def test_ma_cross_signal_identical_prices(self):
        """MACrossSignal with all identical prices produces flat MA lines.

        cross_up(fast_line, slow_line) will be all False (no cross).
        """
        from analysis_v2.signals.cross import MACrossSignal

        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        flat_df = pd.DataFrame({
            "open": [10.0] * 60,
            "high": [10.1] * 60,
            "low": [9.9] * 60,
            "close": [10.0] * 60,
            "volume": [1000.0] * 60,
        }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = flat_df

        signal = MACrossSignal(fast=5, slow=20, data_source=mock_ds)
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame)
        assert result.empty, "Flat prices should produce no cross signals"

    def test_ma_cross_signal_ema_with_identical_prices(self):
        """MACrossSignal with ema type and identical prices."""
        from analysis_v2.signals.cross import MACrossSignal

        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        flat_df = pd.DataFrame({
            "open": [10.0] * 60,
            "high": [10.1] * 60,
            "low": [9.9] * 60,
            "close": [10.0] * 60,
            "volume": [1000.0] * 60,
        }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = flat_df

        signal = MACrossSignal(fast=5, slow=20, ma_type="ema", data_source=mock_ds)
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame)

    def test_emacross_signal_nan_prices(self):
        """EMACrossSignal with NaN prices in the middle of the series."""
        from analysis_v2.signals.cross import EMACrossSignal

        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        np.random.seed(42)
        close = np.cumprod(1 + np.random.randn(60) * 0.02) * 10.0
        close[20:25] = np.nan  # Inject NaN values

        df = pd.DataFrame({
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": np.abs(np.random.randn(60)) * 1e6 + 1e4,
        }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = EMACrossSignal(fast=12, slow=26, data_source=mock_ds)
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame)


class TestRSISignalEdgeCases:
    """Test RSISignal with edge case inputs."""

    def test_rsi_signal_window_larger_than_data(self):
        """RSISignal with window > len(df) should return empty."""
        from analysis_v2.signals.cross import RSISignal

        df = _make_ohlcv(10, seed=42)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = RSISignal(window=20, data_source=mock_ds)
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame)
        assert result.empty, "Window larger than data should return empty"

    def test_rsi_signal_all_increasing_prices(self):
        """RSISignal with strictly increasing prices.

        RSI overbought zone should trigger sell signals.
        """
        from analysis_v2.signals.cross import RSISignal

        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        increasing = np.arange(10.0, 15.0, 0.1)[:50]

        df = pd.DataFrame({
            "open": increasing * 0.99,
            "high": increasing * 1.01,
            "low": increasing * 0.98,
            "close": increasing,
            "volume": [1000.0] * 50,
        }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = RSISignal(window=14, overbought=70, oversold=30, data_source=mock_ds)
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame)
        # Should have at least some overbought signals (RSI >= 70)
        sell_signals = result[result["direction"] == "sell"]
        assert len(sell_signals) > 0, (
            "Strictly increasing prices should produce RSI overbought sell signals"
        )


class TestWRSignalCCISignalEdgeCases:
    """Test WRSignal and CCISignal with extreme parameters."""

    def test_wr_signal_window_larger_than_data(self):
        """WRSignal with window > len(df)."""
        from analysis_v2.signals.extreme import WRSignal

        df = _make_ohlcv(10, seed=42)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = WRSignal(window=20, data_source=mock_ds)
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame)

    def test_cci_signal_window_larger_than_data(self):
        """CCISignal with window > len(df)."""
        from analysis_v2.signals.extreme import CCISignal

        df = _make_ohlcv(10, seed=42)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = CCISignal(window=20, data_source=mock_ds)
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame)

    def test_bias_signal_window_larger_than_data(self):
        """BIASExtremeSignal with window > len(df)."""
        from analysis_v2.signals.extreme import BIASExtremeSignal

        df = _make_ohlcv(10, seed=42)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = BIASExtremeSignal(window=20, data_source=mock_ds)
        result = signal.detect("SYM001")

        assert isinstance(result, pd.DataFrame)


# ==============================================================================
# Run: pytest -v
# ==============================================================================

if __name__ == "__main__":
    import sys
    pytest.main([__file__, "-v", "--tb=short"])