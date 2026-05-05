"""
测试信号构造函数参数类型转换。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from analysis_v2.signals import (
    MACrossSignal, MACDSignal, RSISignal, EMACrossSignal, VMACDCrossSignal,
    BreakoutSignal, BollingerBreakoutSignal, VolumeBreakoutSignal, HighLowSignal,
    BIASExtremeSignal, KDJSignal, WRSignal, CCISignal,
    GoldenCrossSignal, DeathCrossSignal,
    ADXTrendSignal, DMICrossSignal,
    SuperTrendSignal, DonchianChannelSignal,
    SupportBounceSignal, ResistanceBreakSignal,
    RoundNumberSignal, VolatilityRegimeSignal,
)


def _make_ohlcv(n=100, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=dates)


EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _test_signal(sig, name, desc):
    mock_ds = MagicMock()
    mock_ds.get_stock_daily.return_value = _make_ohlcv()
    sig._data_source = mock_ds
    try:
        result = sig.detect("000001.SZ", end_date="2024-06-15")
        assert isinstance(result, pd.DataFrame), f"{name}/{desc}: not DataFrame"
    except Exception as e:
        pytest.fail(f"{name}/{desc}: crashed: {type(e).__name__}: {e}")


class TestParamCoercion:

    def test_numpy_int_for_window(self):
        for name, sig in [
            ("MACross(np5,np20)", MACrossSignal(fast=np.int64(5), slow=np.int64(20))),
            ("RSI(np14)", RSISignal(window=np.int64(14))),
            ("EMACross(np12,np26)", EMACrossSignal(fast=np.int64(12), slow=np.int64(26))),
            ("Breakout(np20)", BreakoutSignal(window=np.int64(20))),
            ("KDJ(np9)", KDJSignal(n=np.int64(9))),
            ("WR(np14)", WRSignal(window=np.int64(14))),
            ("CCI(np14)", CCISignal(window=np.int64(14))),
            ("BIAS(np6)", BIASExtremeSignal(window=np.int64(6))),
            ("ADX(np14)", ADXTrendSignal(window=np.int64(14))),
            ("DMI(np14)", DMICrossSignal(window=np.int64(14))),
            ("Donchian(np20)", DonchianChannelSignal(window=np.int64(20))),
            ("SupportBounce(np20)", SupportBounceSignal(window=np.int64(20))),
        ]:
            _test_signal(sig, name, "numpy_int")

    def test_numpy_float_for_params(self):
        for name, sig in [
            ("Bollinger(np2.0)", BollingerBreakoutSignal(num_std=np.float64(2.0))),
            ("MACD(np12,np26,np9)", MACDSignal(fast=np.int64(12), slow=np.int64(26), signal_period=np.int64(9))),
            ("VMACD(np12,np26)", VMACDCrossSignal(fast=np.int64(12), slow=np.int64(26))),
            ("SuperTrend(np10,np3.0)", SuperTrendSignal(atr_window=np.int64(10), multiplier=np.float64(3.0))),
            ("VolBreakout(np20,np2.0)", VolumeBreakoutSignal(window=np.int64(20), multiplier=np.float64(2.0))),
            ("RoundNumber(np0.5)", RoundNumberSignal(tolerance_pct=np.float64(0.5))),
        ]:
            _test_signal(sig, name, "numpy_float")

    def test_very_large_window(self):
        for name, sig in [
            ("MACross(5,999999)", MACrossSignal(fast=5, slow=999999)),
            ("RSI(999999)", RSISignal(window=999999)),
            ("Breakout(999999)", BreakoutSignal(window=999999)),
        ]:
            _test_signal(sig, name, "large_window")

    def test_inverted_params(self):
        for name, sig in [
            ("MACross(20,5)", MACrossSignal(fast=20, slow=5)),
            ("EMACross(26,12)", EMACrossSignal(fast=26, slow=12)),
            ("MACD(26,12,9)", MACDSignal(fast=26, slow=12, signal_period=9)),
        ]:
            _test_signal(sig, name, "swapped")
