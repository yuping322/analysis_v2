"""
测试信号类属性完整性审计。
"""
import pytest
import inspect
from analysis_v2.signals import (
    SignalBase, __all__ as all_symbols,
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
    # Sentiment
    CrowdingRatioSignal, GISISignal, FedModelSignal, GrahamIndexSignal,
    BelowNetRatioSignal, NewHighRatioSignal,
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
    # Support / Resistance
    SupportBounceSignal, ResistanceBreakSignal, PivotPointSignal,
    FibonacciRetraceSignal, RoundNumberSignal,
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


ALL_SIGNAL_CLASSES = [
    (n, cls) for n, cls in globals().items()
    if isinstance(cls, type) and issubclass(cls, SignalBase) and cls is not SignalBase
]


class TestSignalAttributes:

    def test_all_have_name(self):
        for name, cls in ALL_SIGNAL_CLASSES:
            assert hasattr(cls, 'name'), f"{name}: missing 'name' attribute"
            assert isinstance(cls.name, str), f"{name}: name is not str"
            assert len(cls.name) > 0, f"{name}: name is empty"

    def test_all_have_signal_type(self):
        for name, cls in ALL_SIGNAL_CLASSES:
            assert hasattr(cls, 'signal_type'), f"{name}: missing 'signal_type'"
            assert isinstance(cls.signal_type, str), f"{name}: signal_type is not str"
            assert len(cls.signal_type) > 0, f"{name}: signal_type is empty"

    def test_all_have_description(self):
        for name, cls in ALL_SIGNAL_CLASSES:
            assert hasattr(cls, 'description'), f"{name}: missing 'description'"
            assert isinstance(cls.description, str), f"{name}: description is not str"
            assert len(cls.description) > 0, f"{name}: description is empty"

    def test_description_is_chinese(self):
        for name, cls in ALL_SIGNAL_CLASSES:
            desc = cls.description
            has_chinese = any('\u4e00' <= c <= '\u9fff' for c in desc)
            if not has_chinese:
                has_chinese = any('\u3400' <= c <= '\u4dbf' for c in desc)
            if not has_chinese:
                pytest.fail(f"{name}: description '{desc}' has no Chinese characters")

    def test_name_is_snake_case(self):
        for name, cls in ALL_SIGNAL_CLASSES:
            n = cls.name
            assert n.islower(), f"{name}: name '{n}' is not lowercase"
            assert all(c.islower() or c.isdigit() or c == '_' for c in n), \
                f"{name}: name '{n}' has invalid characters"

    def test_name_uniqueness(self):
        names = [cls.name for _, cls in ALL_SIGNAL_CLASSES]
        duplicates = set(n for n in names if names.count(n) > 1)
        assert len(duplicates) == 0, f"Duplicate signal names: {duplicates}"

    def test_inherits_from_signal_base(self):
        for name, cls in ALL_SIGNAL_CLASSES:
            assert issubclass(cls, SignalBase), f"{name}: not a SignalBase subclass"

    def test_implements_detect(self):
        for name, cls in ALL_SIGNAL_CLASSES:
            assert hasattr(cls, 'detect'), f"{name}: missing detect() method"
            assert callable(cls.detect), f"{name}: detect is not callable"
            # Must not be abstract
            if getattr(cls.detect, '__isabstractmethod__', False):
                pytest.fail(f"{name}: detect() is still abstract")

    @pytest.mark.parametrize("category,expected_types", [
        ("cross", ["cross"]),
        ("breakthrough", ["breakthrough"]),
        ("divergence", ["divergence"]),
        ("extreme", ["extreme"]),
        ("pattern", ["pattern", "cross"]),
        ("regime", ["regime"]),
        ("timing", ["timing"]),  # RSRS
        ("sentiment", ["sentiment"]),
    ])
    def test_signal_type_categories(self, category, expected_types):
        mismatched = []
        for name, cls in ALL_SIGNAL_CLASSES:
            if cls.signal_type in expected_types:
                mismatched.append(name)
        assert len(mismatched) > 0, f"No signals found for category {category}"
