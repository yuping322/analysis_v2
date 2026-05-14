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
"""

from __future__ import annotations

# 内部导入：触发因子注册，但不对外暴露
from . import (
    barra,
    candlestick,
    custom,
    financials,
    momentum,
    money_flow,
    northbound,
    price_position,
    qlib_alpha,
    risk,
    sentiment,
    style_growth,
    style_quality,
    style_value,
    technical,
    technical_talib,
    volatility_extended,
    volume,
    volume_extended,
)

# 统一对外 API
from .api import CachedFactorAPI, CachedQueryBuilder, FactorAPI, FactorResult

try:
    from . import trend_efficiency
except ModuleNotFoundError:
    import logging

    logging.getLogger(__name__).debug(
        "numba not installed, trend_efficiency factors disabled"
    )
# 商业源因子桥接（商业源命名 -> 现有因子映射）
# 商业源对齐新增因子（财报比率、风险因子等走 individual 路径）
# 信号强度因子（桥接 signals → factors）
# AI-Gen 插件因子（从 CSV 读取预计算值）
# 复合表达式因子（支持引用其他因子）
# 冠军因子桥接（GA 挖掘因子自动注册到 FactorRegistry）
from . import (
    ai_gen_factors,
    analyst,
    champion_factors,
    commercial,
    commercial_bridge,
    compound,
    events,
    gs_quant_factors,
    industry,
    intraday,
    intraday_autocorr,
    intraday_distribution,
    intraday_pattern,
    intraday_price_volume,
    intraday_volatility,
    macro,
    macro_base,
    macro_beta,
    news_factors,
    news_sentiment_factor,
    qlib_factors,
    return_derived,
    signal_factors,
)

commercial.register_all()

# 国盛因子库（必须在 register_all() 之后导入，确保 guosheng_* 分类不被覆盖）
from . import guosheng

# 基类（对外暴露）
from .base import FactorBase, FactorRegistry

# 工厂模块（对外暴露）
from .factory import (
    IndicatorFactor,
    create_factor,
    register_all_talib,
)
from .macro_base import MacroFactorBase

# 管道（对外暴露）
from .pipeline import FactorPipeline, PostProcessStep

# 预处理模块（对外暴露）
from .preprocess import Preprocessor

__all__ = [
    "CachedFactorAPI",
    "CachedQueryBuilder",
    "FactorAPI",
    "FactorBase",
    "FactorPipeline",
    "FactorRegistry",
    "FactorResult",
    "IndicatorFactor",
    "PostProcessStep",
    "Preprocessor",
    "create_factor",
    "register_all_talib",
]
