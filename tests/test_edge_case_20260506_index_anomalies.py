"""
Edge Case Tests: Index Anomalies in High-Level APIs

Test angle:
  1. 重复索引 - Duplicate dates in data passed to Signal.detect()
  2. 乱序索引 - Shuffled/reversed dates in data passed to Factor.compute()
  3. 非日期索引 - Integer index instead of DatetimeIndex in both APIs

Goal: Ensure high-level APIs (Signal, Factor) handle index anomalies gracefully
without uncaught exceptions.
"""

import sys
import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

# Mock heavy external dependencies
heavy_modules = ["akshare", "talib", "talib.abstract", "numba", "duckdb"]
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()


# =====================================================
# Test 1: 重复索引 - Duplicate dates in signal detection
# =====================================================

class TestDuplicateIndexInSignals:
    """Test signal detection with duplicate dates in input data."""

    @staticmethod
    def _create_mock_data_with_duplicates():
        """Create mock OHLCV data with duplicate dates."""
        dates = pd.to_datetime([
            "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03",
            "2024-01-04", "2024-01-05", "2024-01-06", "2024-01-07",
            "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11",
            "2024-01-12", "2024-01-13", "2024-01-14", "2024-01-15",
        ])
        np.random.seed(42)
        close = 100 + np.cumsum(np.random.normal(0, 1, len(dates)))
        return pd.DataFrame({
            "open": close * 0.995,
            "high": close * 1.015,
            "low": close * 0.985,
            "close": close,
            "volume": np.random.randint(1_000_000, 100_000_000, len(dates)),
        }, index=dates)

    def test_macross_signal_with_duplicate_dates(self):
        """MACrossSignal.detect() should handle duplicate dates gracefully."""
        from analysis_v2.signals import MACrossSignal

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = self._create_mock_data_with_duplicates()

        signal = MACrossSignal(fast=5, slow=10, data_source=mock_ds)

        try:
            result = signal.detect("000001.SZ", end_date="2024-01-15")
            assert isinstance(result, pd.DataFrame)
            if not result.empty:
                assert all(col in result.columns for col in ["date", "type", "direction", "strength", "metadata"])
        except Exception as e:
            pytest.fail(f"MACrossSignal.detect() raised {type(e).__name__}: {e}")

    def test_rsi_signal_with_many_duplicates(self):
        """RSISignal with many duplicate dates should not crash."""
        from analysis_v2.signals import RSISignal

        # Create data with multiple duplicates per date
        dates = []
        for d in pd.date_range("2024-01-01", periods=20):
            dates.extend([d, d, d])  # 3 duplicates per date
        dates = pd.to_datetime(dates)
        np.random.seed(42)
        close = 100 + np.cumsum(np.random.normal(0, 1, len(dates)))
        df = pd.DataFrame({
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": np.random.randint(1_000_000, 10_000_000, len(dates)),
        }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = RSISignal(window=14, data_source=mock_ds)

        try:
            result = signal.detect("000001.SZ", end_date="2024-01-20")
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"RSISignal.detect() raised {type(e).__name__}: {e}")

    def test_candlestick_signals_with_duplicates(self):
        """Candlestick signals (Doji, Engulfing) should handle duplicates."""
        from analysis_v2.signals import DojiSignal, EngulfingSignal

        df = self._create_mock_data_with_duplicates()
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        for signal_cls in [DojiSignal, EngulfingSignal]:
            try:
                signal = signal_cls(data_source=mock_ds)
                result = signal.detect("000001.SZ", end_date="2024-01-15")
                assert isinstance(result, pd.DataFrame)
            except Exception as e:
                pytest.fail(f"{signal_cls.__name__} raised {type(e).__name__}: {e}")


# =====================================================
# Test 2: 乱序索引 - Shuffled/reversed dates in factor compute
# =====================================================

class TestUnsortedIndexInFactors:
    """Test factor computation with shuffled/reversed dates."""

    @staticmethod
    def _create_shuffled_mock_data():
        """Create shuffled (unsorted by date) mock OHLCV data."""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        np.random.seed(42)
        shuffled_dates = dates[np.random.permutation(60)]  # shuffle dates
        close = 100 + np.cumsum(np.random.normal(0, 1, 60))
        return pd.DataFrame({
            "open": close * 0.995,
            "high": close * 1.015,
            "low": close * 0.985,
            "close": close,
            "volume": np.random.randint(1_000_000, 100_000_000, 60),
        }, index=shuffled_dates)

    def test_expression_factor_with_shuffled_data(self):
        """ExpressionFactor.compute() should handle shuffled data gracefully."""
        from analysis_v2.factors.base import ExpressionFactor

        df = self._create_shuffled_mock_data()
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        with patch("analysis_v2.factors.base.DataSourceContext") as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            try:
                factor = ExpressionFactor(
                    name="test_shuffled_sma",
                    expression="SMA(close, 20)",
                    description="Test SMA on shuffled data"
                )
                result = factor.compute("TEST_SYM")
                assert isinstance(result, pd.Series)
                assert len(result) == 60
            except Exception as e:
                pytest.fail(f"ExpressionFactor.compute() raised {type(e).__name__}: {e}")

    def test_momentum_factor_with_reversed_data(self):
        """Momentum factor with reversed dates should compute without crash."""
        from analysis_v2.factors.momentum import Momentum1M

        dates = pd.date_range("2024-01-01", periods=50)
        close = 100 + np.cumsum(np.random.normal(0, 0.5, 50))
        df = pd.DataFrame({
            "open": close * 0.99, "high": close * 1.01, "low": close * 0.98,
            "close": close, "volume": np.random.randint(1_000_000, 10_000_000, 50)
        }, index=dates.iloc[::-1])  # reversed index

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        try:
            factor = Momentum1M()
            factor._data_source = mock_ds  # inject mock data source
            result = factor.compute("TEST_SYM")
            assert isinstance(result, pd.Series)
        except Exception as e:
            pytest.fail(f"Momentum1M.compute() raised {type(e).__name__}: {e}")


# =====================================================
# Test 3: 非日期索引 - Integer index instead of DatetimeIndex
# =====================================================

class TestNonDatetimeIndexInAPIs:
    """Test APIs with non-DatetimeIndex (integer index)."""

    @staticmethod
    def _create_integer_index_data():
        """Create data with integer RangeIndex."""
        idx = pd.RangeIndex(0, 60, step=1)  # integer index
        close = 100 + np.cumsum(np.random.normal(0, 1, 60))
        return pd.DataFrame({
            "open": close * 0.995, "high": close * 1.015, "low": close * 0.985,
            "close": close, "volume": np.random.randint(1_000_000, 100_000_000, 60),
        }, index=idx)

    def test_signal_detect_with_integer_index(self):
        """Signal.detect() should handle integer index without crash."""
        from analysis_v2.signals import EMACrossSignal

        df = self._create_integer_index_data()
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = EMACrossSignal(fast=12, slow=26, data_source=mock_ds)

        try:
            # Even though end_date is a date, data has integer index
            result = signal.detect("TEST_SYM", end_date="2024-03-01")
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"EMACrossSignal raised {type(e).__name__}: {e}")

    def test_factor_compute_with_integer_index(self):
        """Factor.compute() should handle integer index gracefully."""
        from analysis_v2.factors.risk import RiskVolatility20D

        df = self._create_integer_index_data()
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        try:
            factor = RiskVolatility20D()
            factor._data_source = mock_ds
            result = factor.compute("TEST_SYM")
            assert isinstance(result, pd.Series)
        except Exception as e:
            pytest.fail(f"RiskVolatility20D raised {type(e).__name__}: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
