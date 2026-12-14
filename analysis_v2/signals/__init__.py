"""
Signals 模块 - 信号检测

信号是择时用的离散值，如金叉、死叉、突破、背离等。
"""

from __future__ import annotations

from .base import SignalBase, SignalDetector, SignalRegistry
from .breakthrough import (
    BollingerBreakoutSignal,
    BreakoutSignal,
    HighLowSignal,
    VolumeBreakoutSignal,
)
from .calendar import (
    ExpirationDaySignal,
    MonthEffectSignal,
    PreHolidaySignal,
    SeasonalPatternSignal,
    WeekdayEffectSignal,
)
from .candlestick import (
    DarkCloudCoverSignal,
    DojiSignal,
    EngulfingSignal,
    EveningStarSignal,
    HammerSignal,
    HangingManSignal,
    HaramiSignal,
    InvertedHammerSignal,
    MorningStarSignal,
    PiercingLineSignal,
    ShootingStarSignal,
    ThreeWhiteBlackSignal,
)
from .composite import (
    EnsembleSignal,
    FactorScoreSignal,
    MultiSignalConfirmSignal,
    RegimeConditionalSignal,
    RiskBudgetSignal,
)
from .cross import (
    EMACrossSignal,
    MACDSignal,
    MACrossSignal,
    RSISignal,
    VMACDCrossSignal,
)
from .cross_sectional import (
    ConceptRotationSignal,
    IndustryMomentumSignal,
    InstitutionalFlowSignal,
    LimitUpDownSignal,
    NorthFlowSignal,
    SectorRelativeSignal,
)

# 事件驱动决策规则 (v3 — 规则 = SignalBase 子类)
from .decision_rules import (
    ALL_RULE_SIGNAL_NAMES,
    RuleR01ConsensusPositiveSentiment,
    RuleR02NewsburstLlmDoubleConfirm,
    RuleR03PolicyPlusIndustry,
    RuleR04NewsIntensitySurge,
    RuleR05EarningsAnalystDoubleConfirm,
    RuleR06UnlockHighPB,
    RuleR07PledgeBlacklist,
    RuleR08LlmStrongNegative,
    RuleR09NewsDroughtWeak,
    RuleR10EventDensityAttack,
)
from .divergence import MACDDivergenceSignal, RSIDivergenceSignal
from .dragon_tiger_timing import DragonTigerTimingSignal
from .events import (
    CorpActionSignal,
    DividendExDateSignal,
    DividendPlanHighRatioSignal,
    EarningsCalendarSignal,
    EquityPledgeSignal,
    ManagementHoldingsChangeSignal,
    MarketAnomalySignal,
    PerformanceExpressSurpriseSignal,
    RestrictedUnlockSignal,
    ShareholderConcentrationChangeSignal,
    ShareRepurchaseSignal,
)
from .extreme import BIASExtremeSignal, CCISignal, KDJSignal, WRSignal
from .fake_weak_high_open import FakeWeakHighOpenSignal
from .first_board_low_open import FirstBoardLowOpenSignal
from .fundamental import (
    AnalystUpgradeClusterSignal,
    AuditOpinionWarningSignal,
    CashFlowQualitySignal,
    EarningsSurpriseSignal,
    FinancialHealthSignal,
    PBRatioSignal,
    PEGSignal,
    PERatioSignal,
    PerformanceForecastSurpriseSignal,
    RevenueCompositionChangeSignal,
    ROEExtremeSignal,
)
from .hedging import (
    BetaHedgeSignal,
    PairsCointegrationSignal,
    RatioSpreadSignal,
    SectorHedgeSignal,
    SpreadMeanReversionSignal,
)

# 分钟/日内信号
from .intraday_signals import (
    IntradayAmihudLiquiditySignal,
    IntradayBreakoutSignal,
    IntradayMomentumSignal,
    IntradayMTFSignal,
    IntradayOpeningGapSignal,
    IntradayPullbackSignal,
    IntradayTimePatternSignal,
    IntradayVolumeSpikeSignal,
    IntradayVWAPSignal,
    VolumeProfileSignal,
)
from .market_breadth import (
    AdvanceDeclineSignal,
    IndustryNewHighLowSignal,
    MarketBreadthThrust,
    McClellanOscSignal,
    NewHighLowRatioSignal,
    StocksAboveMASignal,
    TRINSignal,
)
from .market_event_density import MarketEventDensitySignal
from .minute_signals import (
    MinuteBollingerBreakoutSignal,
    MinuteMACDSignal,
    MinuteMACrossSignal,
    MinuteRSISignal,
    MinuteVolumeBreakoutSignal,
)
from .multi_timeframe import (
    MTFBollingerSignal,
    MTFCrossSignal,
    MTFMACDSignal,
    MTFRSISignal,
)
from .news_signals import (
    AnalystCoverInitSignal,
    AnalystDowngradeSignal,
    AnalystUpgradeSignal,
    AnnouncementBurstSignal,
    HotStockEntrySignal,
    HotStockExitSignal,
    InsiderClusterBuySignal,
    InsiderLargeSellSignal,
    MajorContractSignal,
    NewsBurstSignal,
    NewsDroughtSignal,
    PerformanceWarningSignal,
    PolicyBenefitSignal,
    PolicyRiskSignal,
    RealtimeNewsSpikeSignal,
    SentimentCrashSignal,
    SentimentReversalSignal,
    SentimentSurgeSignal,
)
from .patterns import (
    BullishCandleSignal,
    DeathCrossSignal,
    GapDownSignal,
    GapUpSignal,
    GoldenCrossSignal,
    HeadShouldersBottomSignal,
    HeadShouldersTopSignal,
    IslandReversalSignal,
    ThreeFallingCandlesSignal,
    ThreeRisingCandlesSignal,
    TriangleBreakoutSignal,
)
from .realtime_news_signals import (
    MarketNewsIntensitySignal,
    NewsConsensusSignal,
    NewsFlashRateSignal,
    NewsFlashSentimentSignal,
    RealtimeHotRankSignal,
    SourceAnomalySignal,
    StockNewsBurstSignal,
)
from .regime import RegimeTrendSignal, RegimeVolatilitySignal
from .rsrs import RSRSIndexSignal, RSRSSignal, compute_rsrs_slopes

# 打板/短线信号 (来自 testlixingren)
from .second_board import SecondBoardSignal
from .sector_top_bottom import SectorTopBottomSignal
from .sentiment import (
    BelowNetRatioSignal,
    CrowdingRatioSignal,
    DragonTigerSentimentSignal,
    FedModelSignal,
    GISISignal,
    GrahamIndexSignal,
    NewHighRatioSignal,
    PremiumTimingSignal,
    SealQualitySignal,
    compute_below_net_ratio,
    compute_crowding_ratio,
    compute_fed_model,
    compute_gisi,
    compute_graham_index,
    compute_new_high_ratio,
    get_all_sentiment_indicators,
)

# 情绪周期信号（基于真实涨停池数据）
from .sentiment_cycle_akshare import (
    PremiumTimingRealSignal,
    SealQualityRealSignal,
)
from .sentiment_cycle_tushare import (
    TusharePremiumTimingSignal,
    TushareSealQualitySignal,
)
from .smart_money import (
    BlockDealSignal,
    DragonTigerSignal,
    InsiderTradeSignal,
    InstitutionalHoldingSignal,
    MarginBalanceSignal,
    NorthFlowStockSignal,
)
from .support_resistance import (
    FibonacciRetraceSignal,
    PivotPointSignal,
    ResistanceBreakSignal,
    RoundNumberSignal,
    SupportBounceSignal,
)
from .synergy import ThemeResonanceSignal
from .trend_signals import (
    ADXTrendSignal,
    AroonSignal,
    DMICrossSignal,
    DonchianChannelSignal,
    IchimokuSignal,
    SARReversalSignal,
    SuperTrendSignal,
    TRIXSignal,
)
from .volatility_signals import (
    RVOLSignal,
    TailRiskSignal,
    VIXStyleSignal,
    VolatilityBreakoutSignal,
    VolatilityRegimeSignal,
    VolatilityTermSignal,
)
from .volume_signals import (
    AccumDistSignal,
    CMFSignal,
    MFIExtremeSignal,
    OBVDivergenceSignal,
    TurnoverAnomalySignal,
    VolumeClimaxSignal,
    VolumePriceTrendSignal,
    VolumeRatioSignal,
)
from .w_pattern import WPatternSignal

__all__ = [
    "SignalBase",
    "SignalDetector",
    "SignalRegistry",
    # Cross 信号
    "MACrossSignal",
    "MACDSignal",
    "RSISignal",
    "EMACrossSignal",
    "VMACDCrossSignal",
    # Breakthrough 信号
    "BreakoutSignal",
    "BollingerBreakoutSignal",
    "VolumeBreakoutSignal",
    "HighLowSignal",
    # Divergence 信号
    "RSIDivergenceSignal",
    "MACDDivergenceSignal",
    # Extreme 信号
    "BIASExtremeSignal",
    "KDJSignal",
    "WRSignal",
    "CCISignal",
    # RSRS 信号
    "RSRSSignal",
    "RSRSIndexSignal",
    "compute_rsrs_slopes",
    # 市场情绪信号
    "CrowdingRatioSignal",
    "GISISignal",
    "PremiumTimingSignal",
    "SealQualitySignal",
    "DragonTigerSentimentSignal",
    "FedModelSignal",
    "GrahamIndexSignal",
    "BelowNetRatioSignal",
    "NewHighRatioSignal",
    "compute_crowding_ratio",
    "compute_gisi",
    "compute_fed_model",
    "compute_graham_index",
    "compute_below_net_ratio",
    "compute_new_high_ratio",
    "get_all_sentiment_indicators",
    # K线形态信号 (基础)
    "GoldenCrossSignal",
    "DeathCrossSignal",
    "GapUpSignal",
    "GapDownSignal",
    "ThreeRisingCandlesSignal",
    "ThreeFallingCandlesSignal",
    "BullishCandleSignal",
    "HeadShouldersTopSignal",
    "HeadShouldersBottomSignal",
    "TriangleBreakoutSignal",
    "IslandReversalSignal",
    "WPatternSignal",
    "MarketEventDensitySignal",
    # Regime 信号
    "RegimeVolatilitySignal",
    "RegimeTrendSignal",
    # K线形态信号 (高级)
    "DojiSignal",
    "HammerSignal",
    "HangingManSignal",
    "ShootingStarSignal",
    "InvertedHammerSignal",
    "EngulfingSignal",
    "HaramiSignal",
    "MorningStarSignal",
    "EveningStarSignal",
    "PiercingLineSignal",
    "DarkCloudCoverSignal",
    "ThreeWhiteBlackSignal",
    # 趋势信号
    "ADXTrendSignal",
    "DMICrossSignal",
    "SARReversalSignal",
    "TRIXSignal",
    "AroonSignal",
    "SuperTrendSignal",
    "IchimokuSignal",
    "DonchianChannelSignal",
    # 成交量/资金流信号
    "OBVDivergenceSignal",
    "MFIExtremeSignal",
    "CMFSignal",
    "VolumePriceTrendSignal",
    "AccumDistSignal",
    "VolumeClimaxSignal",
    "VolumeRatioSignal",
    "TurnoverAnomalySignal",
    # 支撑阻力信号
    "SupportBounceSignal",
    "ResistanceBreakSignal",
    "PivotPointSignal",
    "FibonacciRetraceSignal",
    "RoundNumberSignal",
    # 多周期信号
    "MTFCrossSignal",
    "MTFRSISignal",
    "MTFMACDSignal",
    "MTFBollingerSignal",
    # 基本面信号
    "PEGSignal",
    "PERatioSignal",
    "PBRatioSignal",
    "ROEExtremeSignal",
    "RevenueCompositionChangeSignal",
    "EarningsSurpriseSignal",
    "CashFlowQualitySignal",
    "FinancialHealthSignal",
    "PerformanceForecastSurpriseSignal",
    "AnalystUpgradeClusterSignal",
    "AuditOpinionWarningSignal",
    # 事件信号
    "EarningsCalendarSignal",
    "DividendExDateSignal",
    "DividendPlanHighRatioSignal",
    "RestrictedUnlockSignal",
    "ShareRepurchaseSignal",
    "EquityPledgeSignal",
    "CorpActionSignal",
    "ManagementHoldingsChangeSignal",
    "MarketAnomalySignal",
    "PerformanceExpressSurpriseSignal",
    "ShareholderConcentrationChangeSignal",
    # 新闻/事件信号
    "AnalystCoverInitSignal",
    "AnalystDowngradeSignal",
    "AnalystUpgradeSignal",
    "AnnouncementBurstSignal",
    "HotStockEntrySignal",
    "HotStockExitSignal",
    "InsiderClusterBuySignal",
    "InsiderLargeSellSignal",
    "MajorContractSignal",
    "NewsBurstSignal",
    "NewsDroughtSignal",
    "PerformanceWarningSignal",
    "PolicyBenefitSignal",
    "PolicyRiskSignal",
    "RealtimeNewsSpikeSignal",
    "SentimentCrashSignal",
    "SentimentReversalSignal",
    "SentimentSurgeSignal",
    # 截面信号
    "ConceptRotationSignal",
    "IndustryMomentumSignal",
    "SectorRelativeSignal",
    "LimitUpDownSignal",
    "NorthFlowSignal",
    "InstitutionalFlowSignal",
    # 聪明钱信号
    "DragonTigerSignal",
    "BlockDealSignal",
    "MarginBalanceSignal",
    "NorthFlowStockSignal",
    "InstitutionalHoldingSignal",
    "InsiderTradeSignal",
    # 市场广度信号
    "AdvanceDeclineSignal",
    "IndustryNewHighLowSignal",
    "McClellanOscSignal",
    "StocksAboveMASignal",
    "NewHighLowRatioSignal",
    "MarketBreadthThrust",
    "TRINSignal",
    # 波动率信号
    "VolatilityRegimeSignal",
    "VIXStyleSignal",
    "VolatilityTermSignal",
    "RVOLSignal",
    "VolatilityBreakoutSignal",
    "TailRiskSignal",
    # 日历信号
    "MonthEffectSignal",
    "WeekdayEffectSignal",
    "PreHolidaySignal",
    "ExpirationDaySignal",
    "SeasonalPatternSignal",
    # 对冲/配对信号
    "PairsCointegrationSignal",
    "SpreadMeanReversionSignal",
    "RatioSpreadSignal",
    "SectorHedgeSignal",
    "BetaHedgeSignal",
    # 复合/集成信号
    "MultiSignalConfirmSignal",
    "FactorScoreSignal",
    "RegimeConditionalSignal",
    "RiskBudgetSignal",
    "EnsembleSignal",
    # 分钟/日内信号
    "IntradayVWAPSignal",
    "IntradayMomentumSignal",
    "VolumeProfileSignal",
    "IntradayBreakoutSignal",
    "IntradayMTFSignal",
    "IntradayOpeningGapSignal",
    "IntradayVolumeSpikeSignal",
    "IntradayTimePatternSignal",
    "IntradayPullbackSignal",
    "IntradayAmihudLiquiditySignal",
    "MinuteMACrossSignal",
    "MinuteRSISignal",
    "MinuteMACDSignal",
    "MinuteBollingerBreakoutSignal",
    "MinuteVolumeBreakoutSignal",
    # 情绪周期信号（基于真实涨停池数据）
    "SealQualityRealSignal",
    "PremiumTimingRealSignal",
    "TushareSealQualitySignal",
    "TusharePremiumTimingSignal",
    "ThemeResonanceSignal",
    # 打板/短线信号 (来自 testlixingren)
    "SecondBoardSignal",
    "FirstBoardLowOpenSignal",
    "FakeWeakHighOpenSignal",
    "SectorTopBottomSignal",
    "DragonTigerTimingSignal",
    # 实时新闻信号（绝对阈值，不依赖历史基线）
    "NewsFlashRateSignal",
    "SourceAnomalySignal",
    "NewsConsensusSignal",
    "RealtimeHotRankSignal",
    "StockNewsBurstSignal",
    "MarketNewsIntensitySignal",
    # 事件驱动决策规则 (v3)
    "RuleR01ConsensusPositiveSentiment",
    "RuleR02NewsburstLlmDoubleConfirm",
    "RuleR03PolicyPlusIndustry",
    "RuleR04NewsIntensitySurge",
    "RuleR05EarningsAnalystDoubleConfirm",
    "RuleR06UnlockHighPB",
    "RuleR07PledgeBlacklist",
    "RuleR08LlmStrongNegative",
    "RuleR09NewsDroughtWeak",
    "RuleR10EventDensityAttack",
    "ALL_RULE_SIGNAL_NAMES",
]


# 信号 → 截面因子的桥接注册。`signal_factors` 模块在 import 时把 signal_* 因子
# 注册进 FactorRegistry（signals L2 → factors L1，合法下行）。
#
# 2026-08-15 之前这条链是反过来触发的：`factors/__init__.py` 的懒加载表里有一条
# `"signal_factors": ".signal_factors"`，指向 `factors/signal_factors.py` 这个
# `import *` 存根，由存根把本模块拉起来——那让 factors 静态依赖了 signals。
# 现在改由本包自己触发，谁 import signals 谁就拿到这批因子。
from . import signal_factors as _signal_factors

# 正交 Alpha、非传统量价桥接与实盘分钟级执行/结构信号 (P0-P3)
from .intraday_execution import (
    IntradayORBSignal,
    IntradayVWAPExecutor,
    IntradayVWAPReversionSignal,
)
from .intraday_t0_optimizer import (
    AShareBuyExecutionPolicy,
    T0IntradayBacktester,
)
from .non_price_bridges import (
    ConsensusRevisionBridgeSignal,
    InstitutionalAbsorptionSignal,
    RelativeStrengthBreakoutSignal,
)
from .orthogonal_alpha import (
    CapitalGainOverhangSignal,
    GapDriftPEADSignal,
    SmartMoneyAccumulationSignal,
)
