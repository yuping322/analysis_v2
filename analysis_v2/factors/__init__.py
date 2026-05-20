"""
Factors 模块 - 因子计算

因子是选股用的连续值指标，如 PE、PB、动量、波动率等。

统一对外 API:
    from analysis_v2.factors import FactorAPI, FactorResult

    api = FactorAPI()

    # 链式查询
    result = (
        api.query()
        .securities("000001.XSHE", "000002.XSHE")
        .factors("pe_ratio", "rsi_14")
        .date_range("2024-01-01", "2024-02-28")
        .winsorize()
        .standardize()
        .run()
    )

    # 多种输出格式
    df_wide = result.to_wide()
    df_long = result.to_long()
    df_panel = result.to_panel()

    # 直接查询
    result = api.get_factors(
        securities=["000001.XSHE"],
        factors=["pe_ratio", "rsi_14"],
        start_date="2024-01-01",
        end_date="2024-02-28",
        winsorize=True,
        standardize=True,
    )

Lazy loading:
    Factor submodules are NOT imported at startup. Instead, they are
    registered as lazy entries in _lazy_loader and only imported when
    FactorRegistry.get() or list_factors() is called. This avoids
    979+ register calls on CLI cold start.

    Direct submodule imports still work:
        from analysis_v2.factors.financials import _normalize_balance
    but will only load that one submodule, not all 30+.
"""

from __future__ import annotations

from ._lazy_loader import register_lazy, register_post_hook

# ── Core factor modules (Group 0: no ordering constraints) ──
_CORE_MODULES = [
    "analysis_v2.factors.barra",
    "analysis_v2.factors.candlestick",
    "analysis_v2.factors.custom",
    "analysis_v2.factors.financials",
    "analysis_v2.factors.momentum",
    "analysis_v2.factors.money_flow",
    "analysis_v2.factors.northbound",
    "analysis_v2.factors.price_position",
    "analysis_v2.factors.risk",
    "analysis_v2.factors.sentiment",
    "analysis_v2.factors.style_growth",
    "analysis_v2.factors.style_quality",
    "analysis_v2.factors.style_value",
    "analysis_v2.factors.technical",
    "analysis_v2.factors.technical_talib",
    "analysis_v2.factors.volatility_extended",
    "analysis_v2.factors.volume",
    "analysis_v2.factors.volume_extended",
]
for _mod in _CORE_MODULES:
    register_lazy(_mod, order=0)

# qlib_alpha is heavy (292 factors) but core
register_lazy("analysis_v2.factors.qlib_alpha", order=0)

# trend_efficiency: optional (numba dependency)
register_lazy("analysis_v2.factors.trend_efficiency", order=0, optional=True)

# ── Extended modules (Group 1) ──
_EXTENDED_MODULES = [
    "analysis_v2.factors.ai_gen_factors",
    "analysis_v2.factors.analyst",
    "analysis_v2.factors.champion_factors",
    "analysis_v2.factors.commercial_bridge",
    "analysis_v2.factors.compound",
    "analysis_v2.factors.events",
    "analysis_v2.factors.gs_quant_factors",
    "analysis_v2.factors.industry",
    "analysis_v2.factors.intraday",
    "analysis_v2.factors.intraday_autocorr",
    "analysis_v2.factors.intraday_distribution",
    "analysis_v2.factors.intraday_pattern",
    "analysis_v2.factors.intraday_price_volume",
    "analysis_v2.factors.intraday_volatility",
    "analysis_v2.factors.macro",
    "analysis_v2.factors.macro_base",
    "analysis_v2.factors.macro_beta",
    "analysis_v2.factors.news_factors",
    "analysis_v2.factors.news_sentiment_factor",
    "analysis_v2.factors.qlib_factors",
    "analysis_v2.factors.return_derived",
    "analysis_v2.signals.signal_factors",
]
for _mod in _EXTENDED_MODULES:
    register_lazy(_mod, order=1)

# commercial: order 1 import + post_hook runs register_all()
register_lazy(
    "analysis_v2.factors.commercial",
    order=1,
    post_hook=lambda: __import__(
        "analysis_v2.factors.commercial", fromlist=["register_all"]
    ).register_all(),
)

# ── Group 2: guosheng (must come after commercial.register_all) ──
register_lazy("analysis_v2.factors.guosheng", order=2)

# ── Group 3: Bridge registrations (after all static factors) ──


def _run_bridges() -> None:
    from .legacy_factor_delegate import register_legacy_factor_delegates
    from .ohlcv_batch_bridge import (
        register_bridged_vector_factors,
        register_synthetic_vector_output_factors,
    )

    register_synthetic_vector_output_factors()
    register_bridged_vector_factors()
    register_legacy_factor_delegates()


register_post_hook(_run_bridges, order=3, name="_bridges")

# ── Group 4: Signal factor bridge (signals → factors) ──


def _register_signal_bridge() -> None:
    from analysis_v2.signals.signal_factors import _registered_count  # noqa: F401, PLC0415


register_post_hook(_register_signal_bridge, order=4, name="_signal_bridge")



# ── Public API (always available, no factor submodule imports needed) ──
from .api import CachedFactorAPI, CachedQueryBuilder, FactorAPI, FactorResult
from .base import Factor, FactorBase, FactorRegistry
from .context import DataContext
from .factory import IndicatorFactor, create_factor, register_all_talib
from .interface import ExpressionPanelFactor, FactorEngine, PanelFactor
from .macro_base import MacroFactorBase
from .pipeline import FactorPipeline, PostProcessStep
from .preprocess import Preprocessor

__all__ = [
    "CachedFactorAPI",
    "CachedQueryBuilder",
    "DataContext",
    "ExpressionPanelFactor",
    "Factor",
    "FactorAPI",
    "FactorBase",
    "FactorEngine",
    "FactorPipeline",
    "FactorRegistry",
    "FactorResult",
    "IndicatorFactor",
    "MacroFactorBase",
    "PanelFactor",
    "PostProcessStep",
    "Preprocessor",
    "create_factor",
    "register_all_talib",
]