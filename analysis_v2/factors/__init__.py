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


# 统一对外 API
from .api import FactorAPI, FactorResult, CachedFactorAPI, CachedQueryBuilder

# 内部导入：触发因子注册，但不对外暴露
from . import technical
from . import style_value
from . import style_growth
from . import style_quality
from . import financials
from . import northbound
from . import custom
from . import sentiment
from . import momentum
from . import barra
from . import qlib_alpha
from . import risk
from . import volume
from . import technical_talib
from . import candlestick
from . import volatility_extended
from . import money_flow
from . import price_position
from . import volume_extended
try:
    from . import trend_efficiency
except ModuleNotFoundError:
    import logging
    logging.getLogger(__name__).debug("numba not installed, trend_efficiency factors disabled")
from . import return_derived
from . import gs_quant_factors
from . import qlib_factors
from . import analyst
from . import events
from . import macro
from . import industry

from . import news_sentiment_factor
from . import intraday
from . import intraday_volatility
from . import intraday_distribution
from . import intraday_autocorr
from . import intraday_pattern
from . import intraday_price_volume
# 信号强度因子（桥接 signals → factors）
from . import signal_factors
# AI-Gen 插件因子（从 CSV 读取预计算值）
from . import ai_gen_factors
# 复合表达式因子（支持引用其他因子）
from . import compound
# 冠军因子桥接（GA 挖掘因子自动注册到 FactorRegistry）
from . import champion_factors
# 商业源因子桥接（商业源命名 -> 现有因子映射）
from . import commercial_bridge
# 商业源对齐新增因子（财报比率、风险因子等走 individual 路径）
from . import commercial
# 工厂模块（对外暴露）
from .factory import (
    IndicatorFactor,
    create_factor,
    register_all_talib,
)
# 预处理模块（对外暴露）
from .preprocess import Preprocessor
# 基类（对外暴露）
from .base import FactorBase, FactorRegistry
# 管道（对外暴露）
from .pipeline import FactorPipeline, PostProcessStep

__all__ = [
    "FactorAPI",
    "FactorResult",
    "CachedFactorAPI",
    "CachedQueryBuilder",
    "IndicatorFactor",
    "create_factor",
    "register_all_talib",
    "Preprocessor",
    "FactorBase",
    "FactorRegistry",
    "FactorPipeline",
    "PostProcessStep",
]
