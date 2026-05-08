"""
技术指标计算包

纯技术指标计算模块，设计原则:
1. 所有函数只接收 DataFrame/Series，不负责数据获取
2. 返回计算结果，不负责数据存储
3. 无外部依赖，可独立测试

所有指标函数都是纯函数，给定相同输入必定返回相同输出。
"""
from __future__ import annotations


from .indicators import (
    ma,
    ema,
    sma,
    wma,
    macd,
    boll,
    boll_width,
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

# TA-Lib 封装器 - 所有函数以 talib_ 前缀导出
from . import talib_wrapper as _talib_wrapper

# 将 talib 函数注入当前命名空间
for _name in _talib_wrapper.__all__:
    globals()[_name] = getattr(_talib_wrapper, _name)

# GS-Quant 风格因子
from . import gs_quant as _gs_quant

# Qlib Alpha 因子提取器
from . import qlib as _qlib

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

# 动态添加 talib 函数到 __all__
__all__.extend(_talib_wrapper.__all__)

del _talib_wrapper
try:
    del _name
except NameError:
    pass
