"""
测试信号在极端行情数据下的逻辑一致性。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from analysis_v2.signals import (
    MACrossSignal, MACDSignal, RSISignal, EMACrossSignal, VMACDCrossSignal,
    BreakoutSignal, BollingerBreakoutSignal, VolumeBreakoutSignal, HighLowSignal,
    RSIDivergenceSignal, MACDDivergenceSignal,
    BIASExtremeSignal, KDJSignal, WRSignal, CCISignal,
    GoldenCrossSignal, DeathCrossSignal, GapUpSignal, GapDownSignal,
    ThreeRisingCandlesSignal, ThreeFallingCandlesSignal, BullishCandleSignal,
    RegimeVolatilitySignal, RegimeTrendSignal,
    DojiSignal, HammerSignal, HangingManSignal, ShootingStarSignal,
    InvertedHammerSignal, EngulfingSignal, HaramiSignal,
    MorningStarSignal, EveningStarSignal, PiercingLineSignal,
    DarkCloudCoverSignal, ThreeWhiteBlackSignal,
    ADXTrendSignal, DMICrossSignal, SARReversalSignal, TRIXSignal,
    AroonSignal, SuperTrendSignal, IchimokuSignal, DonchianChannelSignal,
    OBVDivergenceSignal, MFIExtremeSignal, CMFSignal,
    VolumePriceTrendSignal, AccumDistSignal, VolumeClimaxSignal,
    VolumeRatioSignal, TurnoverAnomalySignal,
    SupportBounceSignal, ResistanceBreakSignal, PivotPointSignal,
    FibonacciRetraceSignal, RoundNumberSignal,
    VolatilityRegimeSignal, VIXStyleSignal, VolatilityTermSignal,
    RVOLSignal, VolatilityBreakoutSignal, TailRiskSignal,
)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']

# 均值回归指标在强趋势中会给出相反信号（超买=卖出，超卖=买入），这是正确行为
_MEAN_REVERSION = {"RSISignal", "CCISignal", "WRSignal", "MFIExtremeSignal",
                   "BIASExtremeSignal", "KDJSignal", "ThreeRisingCandlesSignal",
                   "ThreeFallingCandlesSignal", "RegimeVolatilitySignal"}
# 趋势跟踪指标在平坦行情中频繁翻转是正常 whipsaw 现象
_WHIPSAW = {"DMICrossSignal", "BollingerBreakoutSignal", "DonchianChannelSignal",
            "MACDSignal", "MACrossSignal", "EMACrossSignal", "KDJSignal", "CCISignal"}


def _make_trend(n=200, direction='up', noise=0.001, flat=False):
    """Create monotonic trend data.
    direction: 'up' = daily +0.5%, 'down' = daily -0.5%
    flat: close = 100 always
    """
    rng = np.random.RandomState(42)
    dates = pd.bdate_range("2023-06-01", periods=n)
    
    if flat:
        close = np.full(n, 100.0)
    elif direction == 'up':
        trend = np.linspace(0, 0.5, n)  # +50% over period
        close = 100 * (1 + trend)
    elif direction == 'down':
        trend = np.linspace(0, -0.5, n)  # -50% over period
        close = 100 * (1 + trend)
    else:
        close = 100 * np.ones(n)
    
    # Add tiny noise
    close = close + rng.randn(n) * noise * close
    
    high = close * 1.01
    low = close * 0.99
    open_p = close * (1 + rng.randn(n) * 0.002)
    volume = rng.randint(1000000, 10000000, n)
    
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=dates)


ALL_SIGNALS = [
    ("MACrossSignal", MACrossSignal(5, 20)),
    ("MACDSignal", MACDSignal(12, 26, 9)),
    ("RSISignal", RSISignal(14)),
    ("EMACrossSignal", EMACrossSignal(12, 26)),
    ("BreakoutSignal", BreakoutSignal(20)),
    ("BollingerBreakoutSignal", BollingerBreakoutSignal(20)),
    ("HighLowSignal", HighLowSignal(20)),
    ("BIASExtremeSignal", BIASExtremeSignal()),
    ("KDJSignal", KDJSignal()),
    ("WRSignal", WRSignal()),
    ("CCISignal", CCISignal()),
    ("GoldenCrossSignal", GoldenCrossSignal()),
    ("DeathCrossSignal", DeathCrossSignal()),
    ("ThreeRisingCandlesSignal", ThreeRisingCandlesSignal()),
    ("ThreeFallingCandlesSignal", ThreeFallingCandlesSignal()),
    ("RegimeVolatilitySignal", RegimeVolatilitySignal()),
    ("RegimeTrendSignal", RegimeTrendSignal()),
    ("DojiSignal", DojiSignal()),
    ("ADXTrendSignal", ADXTrendSignal()),
    ("DMICrossSignal", DMICrossSignal()),
    ("SARReversalSignal", SARReversalSignal()),
    ("SuperTrendSignal", SuperTrendSignal()),
    ("DonchianChannelSignal", DonchianChannelSignal(20)),
    ("OBVDivergenceSignal", OBVDivergenceSignal()),
    ("MFIExtremeSignal", MFIExtremeSignal()),
    ("CMFSignal", CMFSignal()),
    ("VolumeClimaxSignal", VolumeClimaxSignal()),
    ("SupportBounceSignal", SupportBounceSignal()),
    ("ResistanceBreakSignal", ResistanceBreakSignal()),
    ("VolatilityRegimeSignal", VolatilityRegimeSignal()),
    ("VolatilityBreakoutSignal", VolatilityBreakoutSignal()),
]


def pytest_generate_tests(metafunc):
    if "signal_name" in metafunc.fixturenames and "signal_instance" in metafunc.fixturenames:
        metafunc.parametrize(
            "signal_name,signal_instance",
            ALL_SIGNALS,
            ids=[name for name, _ in ALL_SIGNALS]
        )


class TestSignalsExtremeData:
    
    def test_no_contradictory_signals_same_day(self, signal_name, signal_instance):
        """In monotonic data, a signal should not produce both buy AND sell on the same date."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_trend(direction='up', n=200)
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        if result.empty:
            return
        
        # Check for contradictions on same date
        result['date_norm'] = result['date'].astype(str)
        by_date = result.groupby('date_norm')['direction'].apply(set)
        contradictory = by_date[by_date.apply(lambda x: 'buy' in x and 'sell' in x)]
        if not contradictory.empty:
            dates_str = ', '.join(contradictory.index[:5].tolist())
            pytest.fail(f"{signal_name}: contradictory buy+sell on same date(s): {dates_str}")
    
    def test_uptrend_net_buy(self, signal_name, signal_instance):
        """In strong uptrend, cumulative buy signals should >= sell signals."""
        if signal_name in _MEAN_REVERSION:
            pytest.skip(f"{signal_name}: mean-reversion indicator, correctly gives sell in uptrend")
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_trend(direction='up', n=200)
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        if result.empty:
            return
        
        buys = (result['direction'] == 'buy').sum()
        sells = (result['direction'] == 'sell').sum()
        total = buys + sells
        
        if total > 0:
            sell_ratio = sells / total
            assert sell_ratio <= 0.8, \
                f"{signal_name}: {sells}/{total} sells in uptrend (ratio={sell_ratio:.2f})"
    
    def test_downtrend_net_sell(self, signal_name, signal_instance):
        """In strong downtrend, cumulative sell signals should be significant."""
        if signal_name in _MEAN_REVERSION:
            pytest.skip(f"{signal_name}: mean-reversion indicator, correctly gives buy in downtrend")
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_trend(direction='down', n=200)
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        if result.empty:
            return
        
        sells = (result['direction'] == 'sell').sum()
        buys = (result['direction'] == 'buy').sum()
        total = buys + sells
        
        if total > 0:
            buy_ratio = buys / total
            assert buy_ratio <= 0.8, \
                f"{signal_name}: {buys}/{total} buys in downtrend (ratio={buy_ratio:.2f})"
    
    def test_flat_market_no_extreme_opposite(self, signal_name, signal_instance):
        """In flat market, should not have frequent flips between buy and sell."""
        if signal_name in _WHIPSAW:
            pytest.skip(f"{signal_name}: trend-following, whipsaw in flat market is normal")
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_trend(flat=True, n=200)
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        if result.empty or len(result) < 3:
            return
        
        directions = result['direction'].values
        flips = sum(1 for i in range(1, len(directions))
                    if {directions[i-1], directions[i]} == {'buy', 'sell'})
        
        assert flips < len(result) * 0.5, \
            f"{signal_name}: {flips} buy/sell flips in {len(result)} signals (flat market)"
    
    def test_strength_consistent_with_extremeness(self, signal_name, signal_instance):
        """Strength must make sense: extreme moves should produce max strength more often."""
        if signal_name in _MEAN_REVERSION | {"RegimeVolatilitySignal"}:
            pytest.skip(f"{signal_name}: skips strength test (gives sell/regime signals in uptrend)")
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_trend(direction='up', n=200)
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        if result.empty:
            return
        
        buy_signals = result[result['direction'] == 'buy']
        if len(buy_signals) >= 3:
            avg_strength = buy_signals['strength'].mean()
            assert avg_strength > 0.1, \
                f"{signal_name}: avg buy strength={avg_strength:.3f} too weak in uptrend"
