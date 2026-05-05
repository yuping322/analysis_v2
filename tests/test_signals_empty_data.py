"""
测试所有信号在空数据场景下的健壮性。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock
import logging

from analysis_v2.signals import (
    SignalBase, SignalDetector,
    # Cross
    MACrossSignal, MACDSignal, RSISignal, EMACrossSignal, VMACDCrossSignal,
    # Breakthrough
    BreakoutSignal, BollingerBreakoutSignal, VolumeBreakoutSignal, HighLowSignal,
    # Divergence
    RSIDivergenceSignal, MACDDivergenceSignal,
    # Extreme
    BIASExtremeSignal, KDJSignal, WRSignal, CCISignal,
    # RSRS
    RSSRSSignal, RSSRSIndexSignal,
    # Patterns
    GoldenCrossSignal, DeathCrossSignal, GapUpSignal, GapDownSignal,
    ThreeRisingCandlesSignal, ThreeFallingCandlesSignal, BullishCandleSignal,
    # Regime
    RegimeVolatilitySignal, RegimeTrendSignal,
    # Candlestick
    DojiSignal, HammerSignal, HangingManSignal, ShootingStarSignal,
    InvertedHammerSignal, EngulfingSignal, HaramiSignal,
    MorningStarSignal, EveningStarSignal, PiercingLineSignal,
    DarkCloudCoverSignal, ThreeWhiteBlackSignal,
    # Trend
    ADXTrendSignal, DMICrossSignal, SARReversalSignal, TRIXSignal,
    AroonSignal, SuperTrendSignal, IchimokuSignal, DonchianChannelSignal,
    # Volume
    OBVDivergenceSignal, MFIExtremeSignal, CMFSignal,
    VolumePriceTrendSignal, AccumDistSignal, VolumeClimaxSignal,
    VolumeRatioSignal, TurnoverAnomalySignal,
    # S/R
    SupportBounceSignal, ResistanceBreakSignal,
    PivotPointSignal, FibonacciRetraceSignal, RoundNumberSignal,
    # Multi-timeframe
    MTFCrossSignal, MTFRSISignal, MTFMACDSignal, MTFBollingerSignal,
    # Fundamental
    PEGSignal, PERatioSignal, PBRatioSignal, ROEExtremeSignal,
    EarningsSurpriseSignal, CashFlowQualitySignal, FinancialHealthSignal,
    # Events
    EarningsCalendarSignal, DividendExDateSignal, RestrictedUnlockSignal,
    ShareRepurchaseSignal, EquityPledgeSignal, CorpActionSignal,
    # Cross-sectional
    IndustryMomentumSignal, SectorRelativeSignal, LimitUpDownSignal,
    NorthFlowSignal, InstitutionalFlowSignal,
    # Smart Money
    DragonTigerSignal, BlockDealSignal, MarginBalanceSignal,
    NorthFlowStockSignal, InstitutionalHoldingSignal, InsiderTradeSignal,
    # Market Breadth
    AdvanceDeclineSignal, McClellanOscSignal, StocksAboveMASignal,
    NewHighLowRatioSignal, MarketBreadthThrust, TRINSignal,
    # Volatility
    VolatilityRegimeSignal, VIXStyleSignal, VolatilityTermSignal,
    RVOLSignal, VolatilityBreakoutSignal, TailRiskSignal,
    # Calendar
    MonthEffectSignal, WeekdayEffectSignal, PreHolidaySignal,
    ExpirationDaySignal, SeasonalPatternSignal,
    # Hedging
    PairsCointegrationSignal, SpreadMeanReversionSignal, RatioSpreadSignal,
    SectorHedgeSignal, BetaHedgeSignal,
    # Composite
    MultiSignalConfirmSignal, FactorScoreSignal, RegimeConditionalSignal,
    RiskBudgetSignal, EnsembleSignal,
)

logger = logging.getLogger(__name__)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _make_mock_ds(return_empty=True, return_none=False):
    """Create a mock data source that returns empty DataFrames or None for all methods."""
    ds = MagicMock()
    empty_df = pd.DataFrame()
    
    def empty_return(*args, **kwargs):
        return empty_df
    
    # Market data
    ds.get_stock_daily.side_effect = empty_return
    ds.get_index_daily.side_effect = empty_return
    ds.get_stock_minute.side_effect = empty_return
    
    # Fundamental data
    ds.get_valuation.side_effect = empty_return
    ds.get_index_valuation.side_effect = empty_return
    ds.get_financial.side_effect = empty_return
    ds.get_finance_indicators.side_effect = empty_return
    ds.get_analyst_forecast.side_effect = empty_return
    
    # Market data
    ds.get_market_spot.side_effect = empty_return
    ds.get_bond_yield.side_effect = empty_return
    ds.get_dividend.side_effect = empty_return
    ds.get_restricted_release.side_effect = empty_return
    ds.get_repurchase_data.side_effect = empty_return
    ds.get_equity_pledge.side_effect = empty_return
    ds.get_stock_info.side_effect = empty_return
    ds.get_st_stocks.side_effect = empty_return
    ds.get_industry_list.side_effect = empty_return
    ds.get_industry_daily.side_effect = empty_return
    ds.get_index_components.side_effect = empty_return
    ds.get_margin_trading.side_effect = empty_return
    ds.get_north_money.side_effect = empty_return
    ds.get_north_money_holdings.side_effect = empty_return
    ds.get_dragon_tiger_list.side_effect = empty_return
    ds.get_block_deal.side_effect = empty_return
    ds.get_block_deal_summary.side_effect = empty_return
    ds.get_institution_holdings.side_effect = empty_return
    ds.get_shareholder_changes.side_effect = empty_return
    ds.get_institutional_research.side_effect = empty_return
    ds.get_limit_up_pool.side_effect = empty_return
    ds.get_limit_down_pool.side_effect = empty_return
    ds.get_limit_list.side_effect = empty_return
    ds.get_trading_calendar.side_effect = empty_return
    ds.get_industry_classification.side_effect = empty_return
    
    return ds


# Build a list of (signal_name, signal_instance) tuples
ALL_SIGNALS = [
    # Cross
    ("MACrossSignal", MACrossSignal(fast=5, slow=20)),
    ("MACDSignal", MACDSignal(fast=12, slow=26, signal_period=9)),
    ("RSISignal", RSISignal(window=14)),
    ("EMACrossSignal", EMACrossSignal(fast=12, slow=26)),
    ("VMACDCrossSignal", VMACDCrossSignal(fast=12, slow=26)),
    # Breakthrough
    ("BreakoutSignal", BreakoutSignal(window=20)),
    ("BollingerBreakoutSignal", BollingerBreakoutSignal(window=20)),
    ("VolumeBreakoutSignal", VolumeBreakoutSignal(window=20)),
    ("HighLowSignal", HighLowSignal(window=20)),
    # Divergence
    ("RSIDivergenceSignal", RSIDivergenceSignal()),
    ("MACDDivergenceSignal", MACDDivergenceSignal()),
    # Extreme
    ("BIASExtremeSignal", BIASExtremeSignal()),
    ("KDJSignal", KDJSignal()),
    ("WRSignal", WRSignal()),
    ("CCISignal", CCISignal()),
    # RSRS
    ("RSSRSSignal", RSSRSSignal()),
    ("RSSRSIndexSignal", RSSRSIndexSignal()),
    # Patterns
    ("GoldenCrossSignal", GoldenCrossSignal()),
    ("DeathCrossSignal", DeathCrossSignal()),
    ("GapUpSignal", GapUpSignal()),
    ("GapDownSignal", GapDownSignal()),
    ("ThreeRisingCandlesSignal", ThreeRisingCandlesSignal()),
    ("ThreeFallingCandlesSignal", ThreeFallingCandlesSignal()),
    ("BullishCandleSignal", BullishCandleSignal()),
    # Regime
    ("RegimeVolatilitySignal", RegimeVolatilitySignal()),
    ("RegimeTrendSignal", RegimeTrendSignal()),
    # Candlestick
    ("DojiSignal", DojiSignal()),
    ("HammerSignal", HammerSignal()),
    ("HangingManSignal", HangingManSignal()),
    ("ShootingStarSignal", ShootingStarSignal()),
    ("InvertedHammerSignal", InvertedHammerSignal()),
    ("EngulfingSignal", EngulfingSignal()),
    ("HaramiSignal", HaramiSignal()),
    ("MorningStarSignal", MorningStarSignal()),
    ("EveningStarSignal", EveningStarSignal()),
    ("PiercingLineSignal", PiercingLineSignal()),
    ("DarkCloudCoverSignal", DarkCloudCoverSignal()),
    ("ThreeWhiteBlackSignal", ThreeWhiteBlackSignal()),
    # Trend
    ("ADXTrendSignal", ADXTrendSignal()),
    ("DMICrossSignal", DMICrossSignal()),
    ("SARReversalSignal", SARReversalSignal()),
    ("TRIXSignal", TRIXSignal()),
    ("AroonSignal", AroonSignal()),
    ("SuperTrendSignal", SuperTrendSignal()),
    ("IchimokuSignal", IchimokuSignal()),
    ("DonchianChannelSignal", DonchianChannelSignal()),
    # Volume
    ("OBVDivergenceSignal", OBVDivergenceSignal()),
    ("MFIExtremeSignal", MFIExtremeSignal()),
    ("CMFSignal", CMFSignal()),
    ("VolumePriceTrendSignal", VolumePriceTrendSignal()),
    ("AccumDistSignal", AccumDistSignal()),
    ("VolumeClimaxSignal", VolumeClimaxSignal()),
    ("VolumeRatioSignal", VolumeRatioSignal()),
    ("TurnoverAnomalySignal", TurnoverAnomalySignal()),
    # S/R
    ("SupportBounceSignal", SupportBounceSignal()),
    ("ResistanceBreakSignal", ResistanceBreakSignal()),
    ("PivotPointSignal", PivotPointSignal()),
    ("FibonacciRetraceSignal", FibonacciRetraceSignal()),
    ("RoundNumberSignal", RoundNumberSignal()),
    # Multi-timeframe
    ("MTFCrossSignal", MTFCrossSignal()),
    ("MTFRSISignal", MTFRSISignal()),
    ("MTFMACDSignal", MTFMACDSignal()),
    ("MTFBollingerSignal", MTFBollingerSignal()),
    # Fundamental
    ("PEGSignal", PEGSignal()),
    ("PERatioSignal", PERatioSignal()),
    ("PBRatioSignal", PBRatioSignal()),
    ("ROEExtremeSignal", ROEExtremeSignal()),
    ("EarningsSurpriseSignal", EarningsSurpriseSignal()),
    ("CashFlowQualitySignal", CashFlowQualitySignal()),
    ("FinancialHealthSignal", FinancialHealthSignal()),
    # Events
    ("EarningsCalendarSignal", EarningsCalendarSignal()),
    ("DividendExDateSignal", DividendExDateSignal()),
    ("RestrictedUnlockSignal", RestrictedUnlockSignal()),
    ("ShareRepurchaseSignal", ShareRepurchaseSignal()),
    ("EquityPledgeSignal", EquityPledgeSignal()),
    ("CorpActionSignal", CorpActionSignal()),
    # Cross-sectional
    ("IndustryMomentumSignal", IndustryMomentumSignal()),
    ("SectorRelativeSignal", SectorRelativeSignal()),
    ("LimitUpDownSignal", LimitUpDownSignal()),
    ("NorthFlowSignal", NorthFlowSignal()),
    ("InstitutionalFlowSignal", InstitutionalFlowSignal()),
    # Smart Money
    ("DragonTigerSignal", DragonTigerSignal()),
    ("BlockDealSignal", BlockDealSignal()),
    ("MarginBalanceSignal", MarginBalanceSignal()),
    ("NorthFlowStockSignal", NorthFlowStockSignal()),
    ("InstitutionalHoldingSignal", InstitutionalHoldingSignal()),
    ("InsiderTradeSignal", InsiderTradeSignal()),
]


def pytest_generate_tests(metafunc):
    """Parametrize tests with all signal instances."""
    if "signal_name" in metafunc.fixturenames and "signal_instance" in metafunc.fixturenames:
        metafunc.parametrize(
            "signal_name,signal_instance",
            ALL_SIGNALS,
            ids=[name for name, _ in ALL_SIGNALS]
        )


class TestSignalsEmptyData:
    """Test all signals with empty data source responses."""
    
    def test_empty_dataframe_returns_empty_signal(self, signal_name, signal_instance):
        """Given: data_source returns empty DataFrame for all get_* methods.
        When: signal.detect() is called with any symbol/date.
        Then: it should return a DataFrame with the correct columns, not raise any exception."""
        
        # Use a try/except to handle signals that import heavy modules internally
        try:
            mock_ds = _make_mock_ds()
            signal_instance._data_source = mock_ds
            
            result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
            
            # Must be a DataFrame
            assert isinstance(result, pd.DataFrame), f"{signal_name}: expected DataFrame, got {type(result)}"
            
            # Must have the correct columns (or be empty)
            if not result.empty:
                for col in EXPECTED_COLS:
                    assert col in result.columns, f"{signal_name}: missing column '{col}' in {list(result.columns)}"
            
            # If empty, must have the standard columns
            if result.empty:
                for col in EXPECTED_COLS:
                    assert col in result.columns, f"{signal_name}: empty DataFrame missing column '{col}'"
            
            logger.info(f"{signal_name}: OK (rows={len(result)})")
            
        except Exception as e:
            pytest.fail(f"{signal_name} raised unexpected exception: {type(e).__name__}: {e}")
    
    def test_detect_does_not_return_none(self, signal_name, signal_instance):
        """Signal detect() must never return None."""
        try:
            mock_ds = _make_mock_ds()
            signal_instance._data_source = mock_ds
            result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
            assert result is not None, f"{signal_name}: detect() returned None"
        except Exception as e:
            pytest.fail(f"{signal_name} raised exception: {type(e).__name__}: {e}")
