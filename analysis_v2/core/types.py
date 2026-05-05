"""类型定义模块"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional, TypedDict, Literal


class OHLCV(TypedDict):
    """标准OHLCV数据结构"""
    date: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    amount: float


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


@dataclass
class VolatilityResult:
    """波动率结果"""
    volatility: float
    atr: float
    atr_ratio: float

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


@dataclass
class DrawdownResult:
    """最大回撤结果"""
    max_drawdown: float
    start_date: Any
    end_date: Any
    recovery_days: int

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)
