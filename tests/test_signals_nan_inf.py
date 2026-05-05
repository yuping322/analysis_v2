"""
测试所有信号在包含NaN/Inf数据时的健壮性。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock
import logging

from analysis_v2.signals import (
    MACrossSignal, MACDSignal, RSISignal, EMACrossSignal, VMACDCrossSignal,
    BreakoutSignal, BollingerBreakoutSignal, VolumeBreakoutSignal, HighLowSignal,
    RSIDivergenceSignal, MACDDivergenceSignal,
    BIASExtremeSignal, KDJSignal, WRSignal, CCISignal,
    RSSRSSignal, RSSRSIndexSignal,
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
    MTFCrossSignal, MTFRSISignal, MTFMACDSignal, MTFBollingerSignal,
    PEGSignal, PERatioSignal, PBRatioSignal, ROEExtremeSignal,
    EarningsSurpriseSignal, CashFlowQualitySignal, FinancialHealthSignal,
    EarningsCalendarSignal, DividendExDateSignal, RestrictedUnlockSignal,
    ShareRepurchaseSignal, EquityPledgeSignal, CorpActionSignal,
    IndustryMomentumSignal, SectorRelativeSignal, LimitUpDownSignal,
    NorthFlowSignal, InstitutionalFlowSignal,
    DragonTigerSignal, BlockDealSignal, MarginBalanceSignal,
    NorthFlowStockSignal, InstitutionalHoldingSignal, InsiderTradeSignal,
    AdvanceDeclineSignal, McClellanOscSignal, StocksAboveMASignal,
    NewHighLowRatioSignal, MarketBreadthThrust, TRINSignal,
    VolatilityRegimeSignal, VIXStyleSignal, VolatilityTermSignal,
    RVOLSignal, VolatilityBreakoutSignal, TailRiskSignal,
    MonthEffectSignal, WeekdayEffectSignal, PreHolidaySignal,
    ExpirationDaySignal, SeasonalPatternSignal,
    PairsCointegrationSignal, SpreadMeanReversionSignal, RatioSpreadSignal,
    SectorHedgeSignal, BetaHedgeSignal,
    MultiSignalConfirmSignal, FactorScoreSignal, RegimeConditionalSignal,
    RiskBudgetSignal, EnsembleSignal,
)

logger = logging.getLogger(__name__)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _make_ohlcv(n=100, seed=42, nan_positions=None, inf_positions=None, all_nan=False):
    """Create OHLCV DataFrame with configurable NaN/Inf injection."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)

    df = pd.DataFrame({
        'open': open_p.astype(float),
        'high': high.astype(float),
        'low': low.astype(float),
        'close': close.astype(float),
        'volume': volume.astype(float),
    }, index=dates)

    if all_nan:
        df.loc[:] = np.nan
        return df

    if nan_positions:
        for pos in nan_positions:
            if pos < n:
                df.iloc[pos] = np.nan

    if inf_positions:
        for pos in inf_positions:
            if pos < n:
                for col in ['open', 'high', 'low', 'close', 'volume']:
                    r = rng.choice([np.inf, -np.inf])
                    df.loc[df.index[pos], col] = r

    return df


ALL_SIGNALS = [
    ("MACrossSignal", MACrossSignal(fast=5, slow=20)),
    ("MACDSignal", MACDSignal(fast=12, slow=26, signal_period=9)),
    ("RSISignal", RSISignal(window=14)),
    ("EMACrossSignal", EMACrossSignal(fast=12, slow=26)),
    ("VMACDCrossSignal", VMACDCrossSignal(fast=12, slow=26)),
    ("BreakoutSignal", BreakoutSignal(window=20)),
    ("BollingerBreakoutSignal", BollingerBreakoutSignal(window=20)),
    ("VolumeBreakoutSignal", VolumeBreakoutSignal(window=20)),
    ("HighLowSignal", HighLowSignal(window=20)),
    ("RSIDivergenceSignal", RSIDivergenceSignal()),
    ("MACDDivergenceSignal", MACDDivergenceSignal()),
    ("BIASExtremeSignal", BIASExtremeSignal()),
    ("KDJSignal", KDJSignal()),
    ("WRSignal", WRSignal()),
    ("CCISignal", CCISignal()),
    ("GoldenCrossSignal", GoldenCrossSignal()),
    ("DeathCrossSignal", DeathCrossSignal()),
    ("GapUpSignal", GapUpSignal()),
    ("GapDownSignal", GapDownSignal()),
    ("ThreeRisingCandlesSignal", ThreeRisingCandlesSignal()),
    ("ThreeFallingCandlesSignal", ThreeFallingCandlesSignal()),
    ("BullishCandleSignal", BullishCandleSignal()),
    ("RegimeVolatilitySignal", RegimeVolatilitySignal()),
    ("RegimeTrendSignal", RegimeTrendSignal()),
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
    ("ADXTrendSignal", ADXTrendSignal()),
    ("DMICrossSignal", DMICrossSignal()),
    ("SARReversalSignal", SARReversalSignal()),
    ("TRIXSignal", TRIXSignal()),
    ("AroonSignal", AroonSignal()),
    ("SuperTrendSignal", SuperTrendSignal()),
    ("IchimokuSignal", IchimokuSignal()),
    ("DonchianChannelSignal", DonchianChannelSignal()),
    ("OBVDivergenceSignal", OBVDivergenceSignal()),
    ("MFIExtremeSignal", MFIExtremeSignal()),
    ("CMFSignal", CMFSignal()),
    ("VolumePriceTrendSignal", VolumePriceTrendSignal()),
    ("AccumDistSignal", AccumDistSignal()),
    ("VolumeClimaxSignal", VolumeClimaxSignal()),
    ("VolumeRatioSignal", VolumeRatioSignal()),
    ("TurnoverAnomalySignal", TurnoverAnomalySignal()),
    ("SupportBounceSignal", SupportBounceSignal()),
    ("ResistanceBreakSignal", ResistanceBreakSignal()),
    ("PivotPointSignal", PivotPointSignal()),
    ("FibonacciRetraceSignal", FibonacciRetraceSignal()),
    ("RoundNumberSignal", RoundNumberSignal()),
    ("MTFCrossSignal", MTFCrossSignal()),
    ("MTFRSISignal", MTFRSISignal()),
    ("MTFMACDSignal", MTFMACDSignal()),
    ("MTFBollingerSignal", MTFBollingerSignal()),
    ("VolatilityRegimeSignal", VolatilityRegimeSignal()),
    ("VIXStyleSignal", VIXStyleSignal()),
    ("VolatilityTermSignal", VolatilityTermSignal()),
    ("RVOLSignal", RVOLSignal()),
    ("VolatilityBreakoutSignal", VolatilityBreakoutSignal()),
    ("TailRiskSignal", TailRiskSignal()),
]


def pytest_generate_tests(metafunc):
    if "signal_name" in metafunc.fixturenames and "signal_instance" in metafunc.fixturenames:
        metafunc.parametrize(
            "signal_name,signal_instance",
            ALL_SIGNALS,
            ids=[name for name, _ in ALL_SIGNALS]
        )


class TestSignalsNaNInf:

    @pytest.mark.parametrize("scenario_name,df_builder", [
        ("mid_row_nan", lambda: _make_ohlcv(n=100, nan_positions=[50])),
        ("last_row_nan", lambda: _make_ohlcv(n=100, nan_positions=[-1])),
        ("first_rows_nan", lambda: _make_ohlcv(n=100, nan_positions=[0, 1, 2])),
        ("inf_values", lambda: _make_ohlcv(n=100, inf_positions=[10, 30, 60])),
        ("neg_inf_values", lambda: _make_ohlcv(n=100, inf_positions=[20, 40, 80])),
        ("all_nan", lambda: _make_ohlcv(n=10, all_nan=True)),
        ("interleaved_nan", lambda: _make_ohlcv(n=100, nan_positions=list(range(0, 100, 3)))),
    ], ids=["mid_nan", "last_nan", "first_nan", "inf", "neg_inf", "all_nan", "every_3rd_nan"])

    def test_nan_inf_handling(self, signal_name, signal_instance, scenario_name, df_builder):
        """Signal detect() must handle NaN/Inf without exceptions."""
        try:
            df = df_builder()
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            signal_instance._data_source = mock_ds

            result = signal_instance.detect("000001.SZ", end_date="2024-06-15")

            assert result is not None, f"{signal_name}/{scenario_name}: returned None"
            assert isinstance(result, pd.DataFrame), f"{signal_name}/{scenario_name}: not DataFrame"

            if not result.empty:
                for col in EXPECTED_COLS:
                    assert col in result.columns, f"{signal_name}/{scenario_name}: missing '{col}'"

                # strength must be in [0, 1] and not NaN
                for _, row in result.iterrows():
                    s = row['strength']
                    assert not (isinstance(s, float) and np.isnan(s)), \
                        f"{signal_name}/{scenario_name}: strength is NaN at {row['date']}"
                    assert 0.0 <= s <= 1.0, \
                        f"{signal_name}/{scenario_name}: strength={s} out of [0,1] at {row['date']}"

                    # metadata must be dict
                    assert isinstance(row['metadata'], dict), \
                        f"{signal_name}/{scenario_name}: metadata not dict"

                    # direction must be valid
                    assert row['direction'] in ('buy', 'sell', 'hold'), \
                        f"{signal_name}/{scenario_name}: invalid direction '{row['direction']}'"

        except Exception as e:
            pytest.fail(f"{signal_name}/{scenario_name} raised: {type(e).__name__}: {e}")
