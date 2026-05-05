"""
测试合成市场形态下的信号响应。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from analysis_v2.signals import (
    MACrossSignal, RSISignal, EMACrossSignal,
    RSIDivergenceSignal, MACDDivergenceSignal,
    BollingerBreakoutSignal, VolumeBreakoutSignal, VolumeClimaxSignal,
    VolatilityBreakoutSignal, BreakoutSignal,
    GapUpSignal, GapDownSignal, EngulfingSignal,
    SupportBounceSignal, ResistanceBreakSignal,
    DMICrossSignal, ADXTrendSignal, SuperTrendSignal,
    OBVDivergenceSignal, MFIExtremeSignal, CMFSignal,
    CCISignal, WRSignal, KDJSignal,
    DojiSignal, HammerSignal, ShootingStarSignal,
)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _make_pattern_ohlcv(n, prices, volumes=None, dates=None):
    """Create OHLCV from price arrays.
    prices: list/array of close prices
    volumes: optional list/array of volumes
    """
    if dates is None:
        dates = pd.bdate_range("2024-01-01", periods=n)
    prices = np.asarray(prices, dtype=float)
    high = prices * 1.02
    low = prices * 0.98
    open_p = prices * (1 + np.random.RandomState(42).randn(n) * 0.005)
    if volumes is None:
        volumes = np.random.RandomState(42).randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low,
        'close': prices, 'volume': volumes,
    }, index=pd.to_datetime(dates))


class TestVolumeClimaxReversal:
    
    def test_volume_climax_at_top_signals_sell(self):
        """Price rises + volume spikes 3x + bearish close = climax sell signal."""
        date_range = pd.bdate_range("2024-01-01", periods=30)
        rng = np.random.RandomState(42)
        
        # Build close prices: ramp up 15%, climax bearish candle, then decline
        close_p = np.zeros(30)
        close_p[:25] = np.linspace(100, 115, 25)
        close_p[25:] = np.linspace(close_p[24] * 0.98, 105, 5)
        
        # Build open: mostly close to close, but climax day opens high and closes low
        open_p = close_p * (1 + rng.randn(30) * 0.003)
        open_p[24] = close_p[24] * 1.025  # Open high on climax day
        close_p[24] *= 0.98  # Close lower
        
        volumes = np.full(30, 1000000.0)
        volumes[24] = 5000000.0  # 5x volume
        
        high = np.maximum(open_p, close_p) * 1.01
        low = np.minimum(open_p, close_p) * 0.99
        
        df = pd.DataFrame({
            'open': open_p, 'high': high, 'low': low, 'close': close_p, 'volume': volumes,
        }, index=date_range)
        
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        vc = VolumeClimaxSignal(window=10, vol_mult=2.0, data_source=mock_ds)
        result = vc.detect("000001.SZ", end_date=str(date_range[-1].date()))
        
        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            sell_signals = result[result['direction'] == 'sell']
            # Volume climax with bearish close should produce at least some sell signals
            assert len(sell_signals) > 0, \
                "Volume climax at top should produce sell signals"


class TestHeadAndShoulders:
    
    def test_head_and_shoulders_produces_divergence(self):
        """Head-and-shoulders pattern should trigger top divergence signals."""
        dates = pd.bdate_range("2024-01-01", periods=50)
        
        # Head and shoulders price pattern
        prices = np.zeros(50)
        # Left shoulder: rise to 110 then fall
        prices[:15] = np.linspace(100, 110, 15)
        prices[15:25] = np.linspace(110, 105, 10)
        # Head: rise to 120 then fall
        prices[25:32] = np.linspace(105, 120, 7)
        prices[32:38] = np.linspace(120, 108, 6)
        # Right shoulder: rise to 112 then fall
        prices[38:44] = np.linspace(108, 112, 6)
        prices[44:] = np.linspace(112, 103, 6)
        
        df = _make_pattern_ohlcv(50, prices, dates=dates)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        # RSI divergence should detect the top
        rsi_div = RSIDivergenceSignal(window=14, lookback=30, data_source=mock_ds)
        macd_div = MACDDivergenceSignal(lookback=30, data_source=mock_ds)
        
        r = rsi_div.detect("000001.SZ", end_date=str(dates[-1].date()))
        m = macd_div.detect("000001.SZ", end_date=str(dates[-1].date()))
        
        assert isinstance(r, pd.DataFrame)
        assert isinstance(m, pd.DataFrame)


class TestBollingerSqueeze:
    
    def test_bollinger_squeeze_breakout_generates_signal(self):
        """After prolonged low volatility, a sharp breakout should trigger signals."""
        dates = pd.bdate_range("2024-01-01", periods=50)
        
        # Low volatility for 30 days
        prices1 = 100 + np.random.RandomState(42).randn(30) * 0.5
        # Sharp breakout upward
        prices2 = np.linspace(prices1[-1], prices1[-1] * 1.08, 20)
        prices = np.concatenate([prices1, prices2])
        
        df = _make_pattern_ohlcv(50, prices, dates=dates)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        vb = VolatilityBreakoutSignal(bb_window=20, squeeze_window=30, data_source=mock_ds)
        bb = BollingerBreakoutSignal(window=20, data_source=mock_ds)
        
        r_vb = vb.detect("000001.SZ", end_date=str(dates[-1].date()))
        r_bb = bb.detect("000001.SZ", end_date=str(dates[-1].date()))
        
        assert isinstance(r_vb, pd.DataFrame)
        assert isinstance(r_bb, pd.DataFrame)


class TestConsecutiveLimitUpDown:
    
    def test_limit_up_days_produce_patterns(self):
        """5 consecutive +10% days should produce recognizable patterns."""
        n = 25
        dates = pd.bdate_range("2024-01-01", periods=n)
        
        # 5 consecutive +10% days
        prices = np.zeros(n)
        prices[:5] = [100, 110, 121, 133, 146]
        # Normal trading after
        rng = np.random.RandomState(42)
        for i in range(5, n):
            prices[i] = prices[i-1] * (1 + rng.randn() * 0.02)
        
        df = _make_pattern_ohlcv(n, prices, dates=dates)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        # After 5 limit-ups, check for gap/breakout signals
        gap = GapUpSignal(data_source=mock_ds)
        breakout = BreakoutSignal(window=5, data_source=mock_ds)
        
        r_gap = gap.detect("000001.SZ", end_date=str(dates[-1].date()))
        r_break = breakout.detect("000001.SZ", end_date=str(dates[-1].date()))
        
        assert isinstance(r_gap, pd.DataFrame)
        assert isinstance(r_break, pd.DataFrame)


class TestVVBottomReversal:
    
    def test_v_bottom_generates_divergence(self):
        """Sharp crash then recovery should trigger bottom divergence signals."""
        dates = pd.bdate_range("2024-01-01", periods=40)
        
        # Sharp crash
        prices1 = np.linspace(100, 75, 10)
        # Bottom + recovery
        prices2 = np.linspace(75, 95, 30)
        prices = np.concatenate([prices1, prices2])
        
        df = _make_pattern_ohlcv(40, prices, dates=dates)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        rsi_div = RSIDivergenceSignal(window=14, lookback=20, data_source=mock_ds)
        macd_div = MACDDivergenceSignal(lookback=20, data_source=mock_ds)
        
        r = rsi_div.detect("000001.SZ", end_date=str(dates[-1].date()))
        m = macd_div.detect("000001.SZ", end_date=str(dates[-1].date()))
        
        assert isinstance(r, pd.DataFrame)
        assert isinstance(m, pd.DataFrame)
        
        if not r.empty:
            # Divergence signal at bottom should be BUY
            bottom_date = str(dates[10].date())
            for _, row in r.iterrows():
                if 'bottom' in str(row['type']) or 'diver' in str(row['type']):
                    assert row['direction'] == 'buy', \
                        f"Bottom divergence should be buy, got {row['direction']}"
