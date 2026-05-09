"""
新增因子注册入口

在此文件中注册所有新增因子到 FactorRegistry。
通过此 __init__.py 的 import 触发注册。
"""
import logging

logger = logging.getLogger(__name__)

def register_all():
    """注册所有新增因子"""
    from analysis_v2.core.utils import safe_divide
    from analysis_v2.factors.base import FactorRegistry

    # ─── 1. MAC 比值因子 ──────────────────────────
    from .mac_ratio import (
        compute_MAC5,
        compute_MAC10,
        compute_MAC20,
        compute_MAC60,
        compute_MAC120,
    )

    FactorRegistry.register(
        "MAC5", compute_MAC5,
        inputs=["close"],
        category="technical",
        description="SMA(close,5)/close"
    )
    FactorRegistry.register(
        "MAC10", compute_MAC10,
        inputs=["close"],
        category="technical",
        description="SMA(close,10)/close"
    )
    FactorRegistry.register(
        "MAC20", compute_MAC20,
        inputs=["close"],
        category="technical",
        description="SMA(close,20)/close"
    )
    FactorRegistry.register(
        "MAC60", compute_MAC60,
        inputs=["close"],
        category="technical",
        description="SMA(close,60)/close"
    )
    FactorRegistry.register(
        "MAC120", compute_MAC120,
        inputs=["close"],
        category="technical",
        description="SMA(close,120)/close"
    )

    # ─── 2. ATR 原始值因子 ─────────────────────────
    from .atr_raw import compute_ATR6_raw, compute_ATR14_raw

    FactorRegistry.register(
        "ATR6_raw", compute_ATR6_raw,
        inputs=["high", "low", "close"],
        category="technical",
        description="ATR原始值(6日): EMA(TR,6)"
    )
    FactorRegistry.register(
        "ATR14_raw", compute_ATR14_raw,
        inputs=["high", "low", "close"],
        category="technical",
        description="ATR原始值(14日): EMA(TR,14)"
    )

    # ─── 3. 财报比率因子 ───────────────────────────
    # ─── 7. 分析师预测因子 (predicted_earnings_*, long_term_predicted_*) ──
    from .analyst_forecast_factors import (
        LongTermPredictedEarningsGrowthFactor,
        PredictedEarningsToPriceFactor,
        ShortTermPredictedEarningsGrowthFactor,
    )
    from .financial_ratios import (
        AverageShareTurnoverQuarterlyFactor,
        NetProfitToTotalOperateRevenueTTMFactor,
        NonCurrentAssetRatioFactor,
        OperatingCostToOperatingRevenueRatioFactor,
        OperatingProfitGrowthRateFactor,
        OperatingProfitToOperatingRevenueFactor,
        OperatingProfitToTotalProfitFactor,
        SaleExpenseToOperatingRevenueFactor,
        SalesGrowthFactor,
        SalesToPriceRatioFactor,
        TotalAssetGrowthRateFactor,
        TotalOperatingCostTTMFactor,
        TotalOperatingRevenuePerShareFactor,
        TotalOperatingRevenuePerShareTTMFactor,
        TotalProfitToCostRatioFactor,
    )

    # ─── 6. 长期财务比率因子 (DEGM_8y, roe_ttm_8y, roa_ttm_8y, margin_stability) ──
    from .financial_ratios_3 import (
        DEGM8YFactor,
        DEGMFactor,
        MarginStabilityFactor,
        RoaTTM8YFactor,
        RoeTTM8YFactor,
    )

    # ─── 4. 财报比率因子 ──────────────────────────
    from .financial_ratios_extra import (
        AssetTurnoverTTMFactor,
        CashEarningsToPriceRatioFactor,
        CurrentRatioFactor,
        InventoryTurnoverRateFactor,
        LongDebtToAssetRatioFactor,
        LongDebtToWorkingCapitalRatioFactor,
        NetOperateCashFlowToNetDebtFactor,
        NetOperateCashFlowToTotalCurrentLiabilityFactor,
        NetOperateCashFlowToTotalLiabilityFactor,
        NetOperatingCashFlowCoverageFactor,
        QuickRatioFactor,
        RoaTTMFactor,
        RoeTTMFactor,
        RoicTTMFactor,
        SuperQuickRatioFactor,
    )

    # ─── 5. 风险/动量补充因子 ─────────────────────
    from .risk_extra import (
        MaximumMarginFactor,
        RawBetaFactor,
        RelativeStrengthFactor,
    )

    logger.info("All new factors registered successfully")


# 在 import 时自动注册
register_all()
