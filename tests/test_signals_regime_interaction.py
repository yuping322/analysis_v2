"""
测试信号在不同市场状态下的行为差异。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from analysis_v2.signals import (
    MACrossSignal, RSISignal, EMACrossSignal, BreakoutSignal,
    BollingerBreakoutSignal, VolumeBreakoutSignal,
    GoldenCrossSignal, DeathCrossSignal,
    BIASExtremeSignal, WRSignal, CCISignal,
    RegimeVolatilitySignal, RegimeTrendSignal,
    ADXTrendSignal, VolatilityRegimeSignal,
    AroonSignal, DonchianChannelSignal,
)


def _make_regime_ohlcv(n=250, drift=0.0, vol=0.02, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    returns = rng.randn(n) * vol + drift
    close = 100 * np.exp(np.cumsum(returns))
    high = close * (1 + rng.rand(n) * vol)
    low = close * (1 - rng.rand(n) * vol)
    open_p = close * (1 + rng.randn(n) * vol * 0.5)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=dates)


REGM = {
    "bull": lambda s: _make_regime_ohlcv(n=250, drift=0.003, vol=0.015, seed=s),
    "bear": lambda s: _make_regime_ohlcv(n=250, drift=-0.003, vol=0.015, seed=s),
    "sideways": lambda s: _make_regime_ohlcv(n=250, drift=0.0, vol=0.005, seed=s),
    "high_vol": lambda s: _make_regime_ohlcv(n=250, drift=0.0, vol=0.040, seed=s),
}


def _signal_counts(sig, df):
    mock_ds = MagicMock()
    mock_ds.get_stock_daily.return_value = df
    sig._data_source = mock_ds
    result = sig.detect("000001.SZ", end_date="2024-09-15")
    if result.empty:
        return 0, 0, 0
    buys = (result['direction'] == 'buy').sum()
    sells = (result['direction'] == 'sell').sum()
    return len(result), buys, sells


class TestRegimeInteraction:

    def test_trend_following_more_buys_in_bull(self):
        df = REGM["bull"](42)
        for name, sig in [
            ("MACross(5,20)", MACrossSignal(fast=5, slow=20)),
            ("EMACross(12,26)", EMACrossSignal(fast=12, slow=26)),
            ("GoldenCross(5,20)", GoldenCrossSignal(fast=5, slow=20)),
        ]:
            total, buys, sells = _signal_counts(sig, df)
            if total > 0:
                assert buys >= sells, f"{name} in bull: buys={buys} < sells={sells}"

    def test_trend_following_more_sells_in_bear(self):
        df = REGM["bear"](42)
        for name, sig in [
            ("MACross(5,20)", MACrossSignal(fast=5, slow=20)),
            ("EMACross(12,26)", EMACrossSignal(fast=12, slow=26)),
            ("DeathCross(5,20)", DeathCrossSignal(fast=5, slow=20)),
        ]:
            total, buys, sells = _signal_counts(sig, df)
            if total > 0:
                assert sells >= buys, f"{name} in bear: sells={sells} < buys={buys}"

    def test_breakout_more_in_trend_than_sideways(self):
        df_bull = REGM["bull"](42)
        df_side = REGM["sideways"](42)
        for name, sig in [
            ("Breakout(20)", BreakoutSignal(window=20)),
            ("Bollinger(20)", BollingerBreakoutSignal(window=20)),
            ("Donchian(20)", DonchianChannelSignal(window=20)),
        ]:
            t_bull, _, _ = _signal_counts(sig, df_bull)
            t_side, _, _ = _signal_counts(sig, df_side)
            if t_bull > 0 and t_side >= 0:
                assert t_bull >= t_side, f"{name}: bull({t_bull}) < sideways({t_side})"

    def test_volume_breakout_more_in_high_vol(self):
        df_hv = REGM["high_vol"](42)
        df_side = REGM["sideways"](42)
        t_hv, _, _ = _signal_counts(VolumeBreakoutSignal(window=20), df_hv)
        t_side, _, _ = _signal_counts(VolumeBreakoutSignal(window=20), df_side)
        if t_hv > 0 and t_side > 0:
            assert t_hv >= t_side, f"VolBreakout: high_vol({t_hv}) < sideways({t_side})"

    def test_mean_reversion_more_in_sideways(self):
        df_side = REGM["sideways"](42)
        for name, sig in [
            ("RSI(14)", RSISignal(window=14)),
            ("WR(14)", WRSignal(window=14)),
            ("CCI(14)", CCISignal(window=14)),
        ]:
            total, buys, sells = _signal_counts(sig, df_side)
            if total > 0:
                assert buys > 0 and sells > 0, \
                    f"{name} sideways: buys({buys}) sells({sells}) - both should be >0"

    def test_volatility_signal_identifies_high_vol(self):
        df_hv = REGM["high_vol"](42)
        df_lv = REGM["sideways"](42)
        total_hv, _, _ = _signal_counts(VolatilityRegimeSignal(), df_hv)
        total_lv, _, _ = _signal_counts(VolatilityRegimeSignal(), df_lv)
        if total_hv > 0 and total_lv > 0:
            assert total_hv >= total_lv, \
                f"High vol should produce >= signals than low vol ({total_hv} < {total_lv})"

    def test_total_signals_highest_in_high_vol(self):
        df_hv = REGM["high_vol"](42)
        df_lv = REGM["sideways"](42)
        hv_total = 0
        lv_total = 0
        for name, sig in [
            ("MACross", MACrossSignal(fast=5, slow=20)),
            ("RSI", RSISignal(window=14)),
            ("Breakout", BreakoutSignal(window=20)),
            ("BIAS", BIASExtremeSignal()),
            ("WR", WRSignal(window=14)),
            ("CCI", CCISignal(window=14)),
        ]:
            thv, _, _ = _signal_counts(sig, df_hv)
            tlv, _, _ = _signal_counts(sig, df_lv)
            hv_total += thv
            lv_total += tlv
        assert hv_total > 0, "High vol should produce at least some total signals"
        if lv_total > 0:
            assert hv_total >= lv_total, \
                f"Total high_vol({hv_total}) < low_vol({lv_total})"
