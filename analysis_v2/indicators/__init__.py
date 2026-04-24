"""
技术指标计算包

纯技术指标计算模块，设计原则:
1. 所有函数只接收 DataFrame/Series，不负责数据获取
2. 返回计算结果，不负责数据存储
3. 无外部依赖，可独立测试

所有指标函数都是纯函数，给定相同输入必定返回相同输出。
"""

from .indicators import (
    ma,
    ema,
    sma,
    wma,
    macd,
    boll,
    sar,
    rsi,
    kdj,
    wr,
    cci,
    atr,
    volatility,
    obv,
    vwma,
    mfi,
    cross_up,
    cross_down,
    highest,
    lowest,
    hhv,
    llv,
    bias,
    roc,
    momentum,
    adx,
    dmi,
)

__all__ = [
    # 移动平均
    "ma",
    "ema",
    "sma",
    "wma",
    # 趋势
    "macd",
    "boll",
    "sar",
    # 动量
    "rsi",
    "kdj",
    "wr",
    "cci",
    # 波动率
    "atr",
    "volatility",
    # 成交量
    "obv",
    "vwma",
    "mfi",
    # 形态/信号
    "cross_up",
    "cross_down",
    "highest",
    "lowest",
    "hhv",
    "llv",
    # 其他指标
    "bias",
    "roc",
    "momentum",
    "adx",
    "dmi",
]
