"""
类型定义模块
"""
from typing import TypedDict, Literal, Optional, Any, Dict
from datetime import datetime
import pandas as pd


class OHLCV(TypedDict):
    """标准OHLCV数据结构

    注意：volume 和 amount 是独立的字段
    - volume: 成交量，单位为股
    - amount: 成交额，单位为元

    新浪API提供完整的 volume 和 amount
    腾讯API只有 amount（万元），volume 通过 amount/close 推算
    """
    date: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float  # 成交量（股数）
    amount: float  # 成交额（元）


class IndicatorResult(TypedDict):
    """指标计算结果"""
    value: float
    status: Literal["success", "insufficient_data", "error"]
    message: Optional[str]


class Signal(TypedDict):
    """信号结构"""
    date: datetime
    signal_type: str
    direction: Literal["buy", "sell", "hold"]
    strength: float
    metadata: Dict[str, Any]


class FactorValue(TypedDict):
    """因子值"""
    date: datetime
    factor_name: str
    value: float


class VolatilityResult(TypedDict):
    """波动率结果"""
    volatility: float
    atr: float
    atr_ratio: float


class DrawdownResult(TypedDict):
    """回撤结果"""
    max_drawdown: float
    max_drawdown_date: datetime
    current_drawdown: float
    in_drawdown: bool
    recovery_days: int