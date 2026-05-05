"""Real-time data event types.

Defines dataclasses for tick, bar, and quote events
used by the realtime data pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Tuple


@dataclass
class TickEvent:
    """逐笔成交事件

    Attributes:
        symbol: 股票代码
        price: 成交价格
        volume: 成交量（股）
        amount: 成交额（元）
        timestamp: 成交时间
        direction: 成交方向，"buy"=主动买, "sell"=主动卖, "neutral"=中性
    """
    symbol: str
    price: float
    volume: int
    amount: float
    timestamp: datetime
    direction: str = "neutral"


@dataclass
class BarEvent:
    """K线事件

    由 BarBuilder 在完成一根新 K 线时触发。

    Attributes:
        symbol: 股票代码
        freq: K线频率，"1min" | "5min"
        open: 开盘价
        high: 最高价
        low: 最低价
        close: 收盘价
        volume: 总成交量（股）
        amount: 总成交额（元）
        timestamp: K线的起始时间
        completed: 是否已完结（新窗口已开始或收盘强制 flush）
    """
    symbol: str
    freq: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    amount: float
    timestamp: datetime
    completed: bool = True


@dataclass
class QuoteEvent:
    """实时快照事件（5档盘口）

    Attributes:
        symbol: 股票代码
        price: 最新价
        open: 开盘价
        high: 最高价
        low: 最低价
        last_close: 昨收价
        volume: 成交量（股）
        amount: 成交额（元）
        bid: 买盘 [(价格, 数量), ...]，5档
        ask: 卖盘 [(价格, 数量), ...]，5档
        timestamp: 快照时间
    """
    symbol: str
    price: float
    open: float
    high: float
    low: float
    last_close: float
    volume: float
    amount: float
    bid: List[Tuple[float, float]] = field(default_factory=list)
    ask: List[Tuple[float, float]] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
