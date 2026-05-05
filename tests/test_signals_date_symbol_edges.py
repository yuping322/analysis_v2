"""
测试信号在不同symbol和date参数下的边缘情况。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from analysis_v2.signals import (
    MACrossSignal, RSISignal, EMACrossSignal, BreakoutSignal,
    GoldenCrossSignal, GapUpSignal, GapDownSignal,
    RegimeTrendSignal, ADXTrendSignal,
    VolatilityRegimeSignal, DonchianChannelSignal,
    PERatioSignal, PBRatioSignal,
)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _make_ohlcv(n=100):
    rng = np.random.RandomState(42)
    dates = pd.bdate_range("2023-06-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=dates)


def _make_ohlcv_index(dates):
    """Create OHLCV with specific dates (for cross-year testing)."""
    n = len(dates)
    rng = np.random.RandomState(42)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=pd.to_datetime(dates))


ALL_SIGNALS = [
    ("MACrossSignal", MACrossSignal(5, 20)),
    ("EMACrossSignal", EMACrossSignal(12, 26)),
    ("RSISignal", RSISignal(14)),
    ("BreakoutSignal", BreakoutSignal(20)),
    ("GoldenCrossSignal", GoldenCrossSignal()),
    ("GapUpSignal", GapUpSignal()),
    ("GapDownSignal", GapDownSignal()),
    ("RegimeTrendSignal", RegimeTrendSignal()),
    ("ADXTrendSignal", ADXTrendSignal()),
    ("VolatilityRegimeSignal", VolatilityRegimeSignal()),
    ("DonchianChannelSignal", DonchianChannelSignal(20)),
]


class TestSymbolEdgeCases:
    
    @pytest.mark.parametrize("name,signal", ALL_SIGNALS, ids=[n for n, _ in ALL_SIGNALS])
    @pytest.mark.parametrize("symbol", [
        "000001.SZ",
        "600000.SH",
        "AAPL",           # US stock format
        "000300",         # Index without suffix
        "000001.XSHE",    # Full format
        "SZ.000001",      # Reversed format
    ])
    def test_various_symbol_formats(self, name, signal, symbol):
        """Signal should handle various symbol formats."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        signal._data_source = mock_ds
        
        try:
            result = signal.detect(symbol, end_date="2024-01-15")
            assert isinstance(result, pd.DataFrame)
            assert result is not None
        except Exception as e:
            pytest.fail(f"{name} with symbol '{symbol}': {type(e).__name__}: {e}")
    
    @pytest.mark.parametrize("name,signal", ALL_SIGNALS, ids=[n for n, _ in ALL_SIGNALS])
    def test_none_symbol(self, name, signal):
        """Signal must handle None symbol (should still return DataFrame)."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        signal._data_source = mock_ds
        
        try:
            result = signal.detect(None, end_date="2024-01-15")
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"{name} with None symbol: {type(e).__name__}: {e}")
    
    @pytest.mark.parametrize("name,signal", ALL_SIGNALS, ids=[n for n, _ in ALL_SIGNALS])
    def test_empty_string_symbol(self, name, signal):
        """Signal must handle empty string symbol."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        signal._data_source = mock_ds
        
        try:
            result = signal.detect("", end_date="2024-01-15")
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"{name} with '' symbol: {type(e).__name__}: {e}")


class TestDateEdgeCases:
    
    @pytest.mark.parametrize("name,signal", ALL_SIGNALS, ids=[n for n, _ in ALL_SIGNALS])
    @pytest.mark.parametrize("date_str", [
        "2024-01-15",    # Standard format
        "20240115",      # Compact format
        None,            # None date (should use today)
    ])
    def test_date_formats(self, name, signal, date_str):
        """Signal should handle various date formats."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        signal._data_source = mock_ds
        
        try:
            result = signal.detect("000001.SZ", end_date=date_str)
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"{name} with date '{date_str}': {type(e).__name__}: {e}")
    
    @pytest.mark.parametrize("name,signal", ALL_SIGNALS, ids=[n for n, _ in ALL_SIGNALS])
    def test_future_date(self, name, signal):
        """Signal must handle future dates (data_source returns empty)."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal._data_source = mock_ds
        
        try:
            result = signal.detect("000001.SZ", end_date="2099-12-31")
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"{name} with future date: {type(e).__name__}: {e}")
    
    @pytest.mark.parametrize("name,signal", ALL_SIGNALS, ids=[n for n, _ in ALL_SIGNALS])
    def test_cross_year_data(self, name, signal):
        """Signal must handle data spanning year boundary."""
        dates = pd.date_range("2023-12-15", periods=50, freq="B")
        df = _make_ohlcv_index(dates)
        
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal._data_source = mock_ds
        
        try:
            result = signal.detect("000001.SZ", end_date="2024-02-15")
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"{name} cross-year: {type(e).__name__}: {e}")
    
    @pytest.mark.parametrize("name,signal", ALL_SIGNALS, ids=[n for n, _ in ALL_SIGNALS])
    def test_single_date_data(self, name, signal):
        """Signal must handle data_src returning just one row on the end_date."""
        df = _make_ohlcv(30)
        # Keep only the last row
        df = df.iloc[[-1]]
        
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal._data_source = mock_ds
        
        try:
            result = signal.detect("000001.SZ", end_date="2024-06-15")
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"{name} single date: {type(e).__name__}: {e}")


class TestDateColumnConsistency:
    
    @pytest.mark.parametrize("name,signal", ALL_SIGNALS, ids=[n for n, _ in ALL_SIGNALS])
    def test_date_column_format(self, name, signal):
        """Signal date column should all have the same datetime format (no mixed types)."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        signal._data_source = mock_ds
        result = signal.detect("000001.SZ", end_date="2024-01-15")
        
        if result.empty:
            return
        
        # Check date type consistency
        date_types = result['date'].apply(type).unique()
        assert len(date_types) == 1, \
            f"{name}: mixed date types: {date_types}"
        
        # Check no string dates
        for d in result['date']:
            assert not isinstance(d, str), \
                f"{name}: date column contains string: {d}"
            assert isinstance(d, (pd.Timestamp, np.datetime64)), \
                f"{name}: unexpected date type: {type(d)}"
