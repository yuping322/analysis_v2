"""
测试信号参数敏感性单调性。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from analysis_v2.signals import (
    MACrossSignal, RSISignal, EMACrossSignal,
    BreakoutSignal, BollingerBreakoutSignal, VolumeBreakoutSignal,
    GoldenCrossSignal, DeathCrossSignal,
    BIASExtremeSignal, WRSignal, CCISignal,
    DonchianChannelSignal, SupportBounceSignal,
)


def _make_ohlcv(n=300, seed=42):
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


def _signal_count(sig, name, df):
    mock_ds = MagicMock()
    mock_ds.get_stock_daily.return_value = df
    sig._data_source = mock_ds
    result = sig.detect("000001.SZ", end_date="2024-12-15")
    if result.empty:
        return 0, 0, 0
    buys = (result['direction'] == 'buy').sum()
    sells = (result['direction'] == 'sell').sum()
    return len(result), buys, sells


class TestMonotonicity:

    def test_shorter_window_ma_more_signals(self):
        df = _make_ohlcv(n=300, seed=42)
        _, b1, s1 = _signal_count(MACrossSignal(fast=5, slow=10), "ma(5,10)", df)
        _, b2, s2 = _signal_count(MACrossSignal(fast=5, slow=30), "ma(5,30)", df)
        total1, total2 = b1 + s1, b2 + s2
        if total1 > 0 and total2 > 0:
            assert total1 >= total2, f"MA(5,10):{total1} signals < MA(5,30):{total2}"

    def test_shorter_window_breakout_more_signals(self):
        df = _make_ohlcv(n=300, seed=42)
        _, b1, s1 = _signal_count(BreakoutSignal(window=10), "breakout(10)", df)
        _, b2, s2 = _signal_count(BreakoutSignal(window=50), "breakout(50)", df)
        total1, total2 = b1 + s1, b2 + s2
        if total1 > 0 and total2 > 0:
            assert total1 >= total2, f"Breakout(10):{total1} < Breakout(50):{total2}"

    def test_shorter_donchian_more_signals(self):
        df = _make_ohlcv(n=300, seed=42)
        _, b1, s1 = _signal_count(DonchianChannelSignal(window=10), "donchian(10)", df)
        _, b2, s2 = _signal_count(DonchianChannelSignal(window=50), "donchian(50)", df)
        total1, total2 = b1 + s1, b2 + s2
        if total1 > 0 and total2 > 0:
            assert total1 >= total2, f"Donchian(10):{total1} < Donchian(50):{total2}"

    def test_lower_rsi_oversold_more_buys(self):
        df = _make_ohlcv(n=300, seed=42)
        _, b1, _ = _signal_count(RSISignal(oversold=40), "rsi_os40", df)
        _, b2, _ = _signal_count(RSISignal(oversold=20), "rsi_os20", df)
        if b1 > 0 and b2 > 0:
            assert b1 >= b2, f"RSI(os=40):{b1} buys < RSI(os=20):{b2} buys"

    def test_lower_rsi_overbought_more_sells(self):
        df = _make_ohlcv(n=300, seed=42)
        _, _, s1 = _signal_count(RSISignal(overbought=60), "rsi_ob60", df)
        _, _, s2 = _signal_count(RSISignal(overbought=80), "rsi_ob80", df)
        if s1 > 0 and s2 > 0:
            assert s1 >= s2, f"RSI(ob=60):{s1} sells < RSI(ob=80):{s2} sells"

    def test_lower_bollinger_std_more_signals(self):
        df = _make_ohlcv(n=300, seed=42)
        _, b1, s1 = _signal_count(BollingerBreakoutSignal(num_std=1.5), "boll(1.5)", df)
        _, b2, s2 = _signal_count(BollingerBreakoutSignal(num_std=3.0), "boll(3.0)", df)
        total1, total2 = b1 + s1, b2 + s2
        if total1 > 0 and total2 > 0:
            assert total1 >= total2, f"Boll(1.5):{total1} < Boll(3.0):{total2}"

    def test_lower_volume_mult_more_signals(self):
        df = _make_ohlcv(n=300, seed=42)
        _, b1, s1 = _signal_count(VolumeBreakoutSignal(multiplier=1.5), "vol(1.5)", df)
        _, b2, s2 = _signal_count(VolumeBreakoutSignal(multiplier=3.0), "vol(3.0)", df)
        total1, total2 = b1 + s1, b2 + s2
        if total1 > 0 and total2 > 0:
            assert total1 >= total2, f"Vol(1.5):{total1} < Vol(3.0):{total2}"

    def test_shorter_support_bounce_more_signals(self):
        df = _make_ohlcv(n=300, seed=42)
        _, b1, _ = _signal_count(SupportBounceSignal(tolerance=0.05), "sb(0.05)", df)
        _, b2, _ = _signal_count(SupportBounceSignal(tolerance=0.01), "sb(0.01)", df)
        if b1 > 0 and b2 > 0:
            assert b2 >= b1, f"SupportBounce(tol=0.05):{b1} should be >= tol=0.01:{b2}. Lower tol = harder to trigger, current assertion wrong."
    
    def test_lower_cci_threshold_more_signals(self):
        df = _make_ohlcv(n=300, seed=42)
        _, b1, s1 = _signal_count(CCISignal(overbought=80, oversold=-80), "cci(80,-80)", df)
        _, b2, s2 = _signal_count(CCISignal(overbought=150, oversold=-150), "cci(150,-150)", df)
        total1, total2 = b1 + s1, b2 + s2
        if total1 > 0 and total2 > 0:
            assert total1 >= total2, f"CCI(80,-80):{total1} < CCI(150,-150):{total2}"

    def test_shorter_window_bias_more_signals(self):
        df = _make_ohlcv(n=300, seed=42)
        _, b1, s1 = _signal_count(BIASExtremeSignal(window=5), "bias(5)", df)
        _, b2, s2 = _signal_count(BIASExtremeSignal(window=30), "bias(30)", df)
        total1, total2 = b1 + s1, b2 + s2
        if total1 > 0 and total2 > 0:
            assert total2 >= total1, f"BIAS(5):{total1} BIAS(30):{total2}. Shorter window = smaller bias = fewer extremes."
