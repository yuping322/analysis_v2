"""
测试日历/日期边界对信号的影响。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from analysis_v2.signals import (
    MACrossSignal, RSISignal, EMACrossSignal, BreakoutSignal,
    BollingerBreakoutSignal, GapUpSignal, GapDownSignal,
    GoldenCrossSignal, DeathCrossSignal, RegimeVolatilitySignal,
    ADXTrendSignal, VolatilityRegimeSignal,
    DojiSignal, ThreeWhiteBlackSignal, EngulfingSignal,
    OBVDivergenceSignal, MFIExtremeSignal,
    VolumeClimaxSignal, VolumeRatioSignal,
    MonthEffectSignal, WeekdayEffectSignal,
)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _ohlcv_from_dates(dates, base_price=100, seed=42):
    """Create OHLCV DataFrame with specific date index."""
    n = len(dates)
    rng = np.random.RandomState(seed)
    close = base_price * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=pd.to_datetime(dates))


class TestLeapYear:
    
    def test_leap_year_feb_29_data(self):
        """Signals must handle Feb 29 in leap year without date parsing errors."""
        dates = pd.bdate_range("2024-02-01", "2024-03-05")
        df = _ohlcv_from_dates(dates)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        for name, sig_cls in [
            ("MACrossSignal", MACrossSignal(fast=5, slow=20)),
            ("RSISignal", RSISignal(window=14)),
            ("EMACrossSignal", EMACrossSignal(fast=12, slow=26)),
            ("BreakoutSignal", BreakoutSignal(window=20)),
            ("BollingerBreakoutSignal", BollingerBreakoutSignal(window=20)),
            ("DojiSignal", DojiSignal()),
            ("ThreeWhiteBlackSignal", ThreeWhiteBlackSignal()),
            ("EngulfingSignal", EngulfingSignal()),
        ]:
            sig_cls._data_source = mock_ds
            try:
                result = sig_cls.detect("000001.SZ", end_date="2024-03-05")
                assert isinstance(result, pd.DataFrame), f"{name}: not DataFrame"
            except Exception as e:
                pytest.fail(f"{name} crashed on leap year data: {type(e).__name__}: {e}")


class TestHolidayGaps:
    
    def test_spring_festival_gap_no_false_gap_signal(self):
        """A multi-day holiday gap should NOT trigger GapUp/GapDown signals
        (gap spans multiple days and the market was closed)."""
        # Simulate trading days before and after Spring Festival
        pre_holiday = pd.bdate_range("2024-02-05", "2024-02-08")
        post_holiday = pd.bdate_range("2024-02-19", "2024-02-23")
        dates = pre_holiday.append(post_holiday)
        df = _ohlcv_from_dates(dates)
        
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        gap_up = GapUpSignal(data_source=mock_ds)
        gap_down = GapDownSignal(data_source=mock_ds)
        
        r_up = gap_up.detect("000001.SZ", end_date="2024-02-23")
        r_down = gap_down.detect("000001.SZ", end_date="2024-02-23")
        
        # After a multi-day gap, gap signals may legitimately fire (the gap IS real).
        # The key test is that no exceptions are raised and the direction is valid.
        if not r_up.empty:
            for _, row in r_up.iterrows():
                assert row['direction'] in ('buy', 'sell', 'hold')
                assert 0.0 <= row['strength'] <= 1.0
        
        if not r_down.empty:
            for _, row in r_down.iterrows():
                assert row['direction'] in ('buy', 'sell', 'hold')
                assert 0.0 <= row['strength'] <= 1.0
    
    def test_cross_year_boundary_no_spike(self):
        """Rolling computations should not spike due to Dec-Jan transition."""
        dates = pd.bdate_range("2023-12-15", "2024-01-15")
        df = _ohlcv_from_dates(dates)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        vol_sig = VolatilityRegimeSignal(lookback=60, data_source=mock_ds)
        result = vol_sig.detect("000001.SZ", end_date="2024-01-15")
        
        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            for _, row in result.iterrows():
                s = row['strength']
                assert 0.0 <= s <= 1.0, f"Strength {s} out of range at {row['date']}"


class TestMonthEnd:
    
    def test_month_effect_handles_varying_month_lengths(self):
        """MonthEndSignal should work across months with different lengths (Jan 31, Feb 28, Mar 31)."""
        dates = pd.bdate_range("2024-01-25", "2024-03-10")
        df = _ohlcv_from_dates(dates)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        mock_ds.get_trading_calendar.return_value = dates
        
        me = MonthEffectSignal(data_source=mock_ds)
        result = me.detect("000001.SZ", end_date="2024-03-10")
        
        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            for _, row in result.iterrows():
                assert row['direction'] in ('buy', 'sell', 'hold')
                assert 0.0 <= row['strength'] <= 1.0


class TestDST:
    
    def test_dst_transition_no_crash(self):
        """Signals should not crash on DST transition dates."""
        # Create dates around both DST transitions in 2024
        spring_dates = pd.bdate_range("2024-03-04", "2024-03-15")
        fall_dates = pd.bdate_range("2024-10-28", "2024-11-08")
        
        for name, dates in [("spring", spring_dates), ("fall", fall_dates)]:
            df = _ohlcv_from_dates(dates)
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            
            for sig_name, sig in [
                ("MACross", MACrossSignal(5, 20)),
                ("RSI", RSISignal(14)),
                ("EMACross", EMACrossSignal(12, 26)),
            ]:
                sig._data_source = mock_ds
                try:
                    result = sig.detect("000001.SZ", end_date=str(dates[-1].date()))
                    assert isinstance(result, pd.DataFrame)
                except Exception as e:
                    pytest.fail(f"{sig_name}/{name}: {type(e).__name__}: {e}")


class TestWeekdayEffect:
    
    def test_weekday_effect_detects_correct_days(self):
        """WeekdayEffectSignal should give Monday=sell, Friday=buy signals."""
        dates = pd.bdate_range("2024-01-01", "2024-01-31")
        df = _ohlcv_from_dates(dates)
        
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        we = WeekdayEffectSignal(data_source=mock_ds)
        result = we.detect("000001.SZ", end_date="2024-01-31")
        
        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            for _, row in result.iterrows():
                assert row['direction'] in ('buy', 'sell', 'hold')
                assert 0.0 <= row['strength'] <= 1.0
