"""
验证相关信号之间的方向一致性。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from analysis_v2.signals import (
    MACrossSignal, MACDSignal, EMACrossSignal,
    RSIDivergenceSignal, MACDDivergenceSignal,
    GoldenCrossSignal, DeathCrossSignal,
    RegimeTrendSignal, DMICrossSignal,
)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _make_ohlcv(n=200, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2023-06-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=dates)


class TestSignalDirectionConsistency:
    
    def test_ema_cross_vs_ma_cross_ema_agreement(self):
        """EMACrossSignal and MACrossSignal(ma_type='ema') should agree on direction."""
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        s1 = EMACrossSignal(fast=12, slow=26)
        s2 = MACrossSignal(fast=12, slow=26, ma_type='ema')
        s1._data_source = mock_ds
        s2._data_source = mock_ds
        
        r1 = s1.detect("000001.SZ", end_date="2024-01-15")
        r2 = s2.detect("000001.SZ", end_date="2024-01-15")
        
        if r1.empty and r2.empty:
            return
        
        # Align by date
        r1 = r1.copy()
        r2 = r2.copy()
        r1['date_str'] = r1['date'].astype(str)
        r2['date_str'] = r2['date'].astype(str)
        
        r1_buys = set(r1[r1['direction'] == 'buy']['date_str'])
        r1_sells = set(r1[r1['direction'] == 'sell']['date_str'])
        r2_buys = set(r2[r2['direction'] == 'buy']['date_str'])
        r2_sells = set(r2[r2['direction'] == 'sell']['date_str'])
        
        # Both are essentially the same signal. They should agree on direction.
        # Disagreement: one says buy, the other says sell on same day
        buy_disagree = r1_buys & r2_sells
        sell_disagree = r1_sells & r2_buys
        
        total_disagree = len(buy_disagree) + len(sell_disagree)
        assert total_disagree == 0, \
            f"EMACross vs MACross(ema) disagree on {total_disagree} dates: " \
            f"buy_disagree={buy_disagree}, sell_disagree={sell_disagree}"
    
    def test_golden_cross_vs_ema_cross_agreement(self):
        """GoldenCrossSignal direction must match EMACrossSignal's buy signals."""
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        gc = GoldenCrossSignal(fast=5, slow=20)
        ec = EMACrossSignal(fast=5, slow=20)
        gc._data_source = mock_ds
        ec._data_source = mock_ds
        
        r_gc = gc.detect("000001.SZ", end_date="2024-01-15")
        r_ec = ec.detect("000001.SZ", end_date="2024-01-15")
        
        # GoldenCrossSignal signal_type='cross', only produces buy signals
        # EMACrossSignal produces both buy and sell. On GC buy dates, EC must also be buy.
        if r_gc.empty:
            return
        
        gc_dates = set(r_gc['date'].astype(str))
        ec_buys = set(r_ec[r_ec['direction'] == 'buy']['date'].astype(str)) if not r_ec.empty else set()
        
        missing_buys = gc_dates - ec_buys
        assert len(missing_buys) == 0, \
            f"GoldenCross buy on {len(missing_buys)} dates where EMACross not buy: {list(missing_buys)[:5]}"
    
    def test_death_cross_vs_ema_cross_agreement(self):
        """DeathCrossSignal direction must match EMACrossSignal's sell signals."""
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        dc = DeathCrossSignal(fast=5, slow=20)
        ec = EMACrossSignal(fast=5, slow=20)
        dc._data_source = mock_ds
        ec._data_source = mock_ds
        
        r_dc = dc.detect("000001.SZ", end_date="2024-01-15")
        r_ec = ec.detect("000001.SZ", end_date="2024-01-15")
        
        if r_dc.empty:
            return
        
        dc_dates = set(r_dc['date'].astype(str))
        ec_sells = set(r_ec[r_ec['direction'] == 'sell']['date'].astype(str)) if not r_ec.empty else set()
        
        missing_sells = dc_dates - ec_sells
        assert len(missing_sells) == 0, \
            f"DeathCross sell on {len(missing_sells)} dates where EMACross not sell: {list(missing_sells)[:5]}"
    
    def test_macd_divergence_consistency(self):
        """MACD buy divergence should not happen during MACD sell cross."""
        df = _make_ohlcv(n=300)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        md = MACDDivergenceSignal(lookback=60)
        mc = MACDSignal(fast=12, slow=26, signal_period=9)
        md._data_source = mock_ds
        mc._data_source = mock_ds
        
        r_md = md.detect("000001.SZ", end_date="2024-06-15")
        r_mc = mc.detect("000001.SZ", end_date="2024-06-15")
        
        if r_md.empty or r_mc.empty:
            return
        
        # MACD buy divergence should not coincide with MACD sell cross
        md_buys = set(r_md[r_md['direction'] == 'buy']['date'].astype(str))
        mc_sells = set(r_mc[r_mc['direction'] == 'sell']['date'].astype(str))
        
        conflict = md_buys & mc_sells
        assert len(conflict) == 0, \
            f"MACD buy divergence coincides with sell cross on: {conflict}"
    
    def test_regime_trend_vs_dmi_consistency(self):
        """RegimeTrendSignal trend direction should match DMICrossSignal direction when ADX>25."""
        df = _make_ohlcv(n=300)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        rt = RegimeTrendSignal(window=20, adx_threshold=25)
        dc = DMICrossSignal(window=14)
        rt._data_source = mock_ds
        dc._data_source = mock_ds
        
        r_rt = rt.detect("000001.SZ", end_date="2024-06-15")
        r_dc = dc.detect("000001.SZ", end_date="2024-06-15")
        
        if r_rt.empty or r_dc.empty:
            return
        
        # When regime says 'buy' (uptrend), DMI should also be buy
        # When regime says 'sell' (downtrend), DMI should also be sell
        rt_buys = set(r_rt[r_rt['direction'] == 'buy']['date'].astype(str))
        rt_sells = set(r_rt[r_rt['direction'] == 'sell']['date'].astype(str))
        dc_buys = set(r_dc[r_dc['direction'] == 'buy']['date'].astype(str))
        dc_sells = set(r_dc[r_dc['direction'] == 'sell']['date'].astype(str))
        
        buy_conflict = rt_buys & dc_sells
        sell_conflict = rt_sells & dc_buys
        
        total = len(buy_conflict) + len(sell_conflict)
        # Allow small tolerance (DMI may be more responsive than ADX+MA filtering)
        assert total <= max(1, len(r_rt) * 0.1), \
            f"RegimeTrend vs DMICross disagree on {total} dates: buy_conflict={buy_conflict}, sell_conflict={sell_conflict}"
    
    def test_rsi_divergence_no_contradiction(self):
        """RSI top divergence (sell) should not appear at same time as RSI bottom divergence (buy)."""
        df = _make_ohlcv(n=500, seed=99)  # Use different seed for more varied data
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        rd = RSIDivergenceSignal(window=14, lookback=60)
        rd._data_source = mock_ds
        
        result = rd.detect("000001.SZ", end_date="2024-06-15")
        
        if result.empty or len(result) < 2:
            return
        
        by_date = result.groupby(result['date'].astype(str))['direction'].apply(set)
        contradictory = by_date[by_date.apply(lambda x: 'buy' in x and 'sell' in x)]
        assert len(contradictory) == 0, \
            f"RSI divergence produced buy+sell on: {list(contradictory.index)}"
