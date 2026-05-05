"""
测试非标准日期索引输入兼容性。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from analysis_v2.signals import (
    MACrossSignal, RSISignal, BreakoutSignal,
    GapUpSignal, GoldenCrossSignal, KDJSignal,
    DojiSignal, ADXTrendSignal, VolumeBreakoutSignal,
    SupportBounceSignal, VolatilityBreakoutSignal,
)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _make_ohlcv_with_index(index, seed=42):
    """Create OHLCV with a specific index type.
    If index is None, creates RangeIndex and puts dates in a 'date' column."""
    rng = np.random.RandomState(seed)
    n = len(index) if hasattr(index, '__len__') else 100
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=index)


ALL_SIGNALS = [
    ("MACross(5,20)", MACrossSignal(fast=5, slow=20)),
    ("RSI(14)", RSISignal(window=14)),
    ("Breakout(20)", BreakoutSignal(window=20)),
    ("GapUp", GapUpSignal()),
    ("GoldenCross(5,20)", GoldenCrossSignal(fast=5, slow=20)),
    ("KDJ(9)", KDJSignal(n=9)),
    ("Doji", DojiSignal()),
    ("ADX(14)", ADXTrendSignal(window=14)),
    ("VolBreakout(20)", VolumeBreakoutSignal(window=20)),
    ("SupportBounce(20)", SupportBounceSignal(window=20)),
    ("VolBreakoutSig", VolatilityBreakoutSignal(bb_window=20)),
]


class TestNonStandardIndex:

    def test_range_index_with_date_column(self):
        """DataFrame has RangeIndex and a 'date' column instead of DatetimeIndex."""
        n = 150
        dates = pd.bdate_range("2024-01-01", periods=n)
        rng = np.random.RandomState(42)
        close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
        high = close * (1 + rng.rand(n) * 0.03)
        low = close * (1 - rng.rand(n) * 0.03)
        open_p = close * (1 + rng.randn(n) * 0.01)
        volume = rng.randint(1000000, 10000000, n)
        df = pd.DataFrame({
            'date': dates,
            'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
        })
        assert not isinstance(df.index, pd.DatetimeIndex)

        for name, sig in ALL_SIGNALS:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-06-15")
                assert isinstance(result, pd.DataFrame)
            except Exception as e:
                pytest.fail(f"{name}/RangeIndex+date_col: {type(e).__name__}: {e}")

    def test_string_date_column(self):
        """DataFrame has 'date' column as strings."""
        n = 150
        dates = [f"2024-{m:02d}-{d:02d}" for m, d in
                 [(1, 2), (1, 3), (1, 4), (1, 5), (1, 8), (1, 9), (1, 10), (1, 11),
                  (1, 12), (1, 15), (1, 16), (1, 17), (1, 18), (1, 19), (1, 22)]]
        n = len(dates)
        rng = np.random.RandomState(42)
        close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
        high = close * (1 + rng.rand(n) * 0.03)
        low = close * (1 - rng.rand(n) * 0.03)
        open_p = close * (1 + rng.randn(n) * 0.01)
        volume = rng.randint(1000000, 10000000, n)
        df = pd.DataFrame({
            'date': dates, 'open': open_p, 'high': high, 'low': low,
            'close': close, 'volume': volume,
        })

        for name, sig in ALL_SIGNALS[:5]:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-06-15")
                assert isinstance(result, pd.DataFrame)
            except Exception as e:
                pytest.fail(f"{name}/string_dates: {type(e).__name__}: {e}")

    def test_no_date_at_all(self):
        """DataFrame has NO date column and NO DatetimeIndex (just RangeIndex)."""
        n = 100
        rng = np.random.RandomState(42)
        close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
        high = close * (1 + rng.rand(n) * 0.03)
        low = close * (1 - rng.rand(n) * 0.03)
        open_p = close * (1 + rng.randn(n) * 0.01)
        volume = rng.randint(1000000, 10000000, n)
        df = pd.DataFrame({
            'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
        })

        for name, sig in ALL_SIGNALS[:5]:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-06-15")
                assert isinstance(result, pd.DataFrame)
            except Exception as e:
                pytest.fail(f"{name}/no_date: {type(e).__name__}: {e}")

    def test_unsorted_index(self):
        """DataFrame has dates NOT in chronological order."""
        n = 150
        dates = pd.bdate_range("2024-01-01", periods=n)
        rng = np.random.RandomState(42)
        close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
        high = close * (1 + rng.rand(n) * 0.03)
        low = close * (1 - rng.rand(n) * 0.03)
        open_p = close * (1 + rng.randn(n) * 0.01)
        volume = rng.randint(1000000, 10000000, n)
        df = pd.DataFrame({
            'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
        }, index=dates)
        df_shuffled = df.sample(frac=1, random_state=99)

        for name, sig in ALL_SIGNALS[:5]:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df_shuffled
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-06-15")
                assert isinstance(result, pd.DataFrame)
            except Exception as e:
                pytest.fail(f"{name}/unsorted: {type(e).__name__}: {e}")
