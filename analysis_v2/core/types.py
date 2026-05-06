"""
Centralized type definitions for the entire framework.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, TypedDict


# =====================================================================
# Standard data types (preserved from original)
# =====================================================================

class OHLCV(TypedDict):
    date: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    amount: float


@dataclass
class IndicatorResult:
    value: float
    status: str
    message: Optional[str] = None


@dataclass
class Signal:
    date: datetime
    signal_type: str
    direction: str
    strength: float
    metadata: Dict[str, Any]


@dataclass
class FactorValue:
    date: datetime
    factor_name: str
    value: float


@dataclass
class VolatilityResult:
    volatility: float
    atr: float
    atr_ratio: float

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


@dataclass
class DrawdownResult:
    max_drawdown: float
    start_date: Any
    end_date: Any
    recovery_days: int

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


# =====================================================================
# Enums
# =====================================================================

class EventType(str, Enum):
    PRE_MARKET = "pre_market"
    INTRADAY = "intraday"
    BAR = "bar"
    AFTER_HOURS = "after_hours"
    SCAN_ONCE = "scan_once"


# =====================================================================
# Real-time / Data Pipeline Types
# =====================================================================

@dataclass
class TickEvent:
    symbol: str
    price: float
    volume: int
    amount: float
    timestamp: datetime
    direction: str = "neutral"


@dataclass
class BarEvent:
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


# =====================================================================
# Timing Engine Types
# =====================================================================

@dataclass
class SignalResult:
    symbol: str
    signal_name: str
    signal_type: str
    direction: str
    strength: float
    date: Any
    metadata: Dict[str, Any] = field(default_factory=dict)

    def invert(self) -> SignalResult:
        if self.direction == "buy":
            new_dir = "sell"
        elif self.direction == "sell":
            new_dir = "buy"
        else:
            new_dir = self.direction
        return SignalResult(
            symbol=self.symbol,
            signal_name=self.signal_name,
            signal_type=self.signal_type,
            direction=new_dir,
            strength=self.strength,
            date=self.date,
            metadata=self.metadata,
        )


@dataclass
class VoteSummary:
    symbol: str
    total_signals: int
    buy_count: int
    sell_count: int
    hold_count: int
    buy_weighted_score: float
    sell_weighted_score: float
    buy_signals: List[Dict[str, Any]] = field(default_factory=list)
    sell_signals: List[Dict[str, Any]] = field(default_factory=list)
    hold_signals: List[Dict[str, Any]] = field(default_factory=list)
    signal_breakdown: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def empty(cls, symbol: str) -> VoteSummary:
        return cls(
            symbol=symbol,
            total_signals=0,
            buy_count=0,
            sell_count=0,
            hold_count=0,
            buy_weighted_score=0,
            sell_weighted_score=0,
        )


@dataclass
class TradingDecision:
    direction: str
    confidence: float
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    top_buy: List[Dict[str, Any]] = field(default_factory=list)
    top_sell: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ScanResult:
    symbol: str
    timestamp: str
    minute_signals: List[SignalResult] = field(default_factory=list)
    minute_summary: Optional[VoteSummary] = None
    minute_decision: Optional[TradingDecision] = None
    daily_signals: List[SignalResult] = field(default_factory=list)
    daily_summary: Optional[VoteSummary] = None
    daily_decision: Optional[TradingDecision] = None
    position_updates: List[PositionUpdate] = field(default_factory=list)
    direction: str = "neutral"
    confidence: float = 0.0

    def calc_direction(self) -> None:
        minute_dir = self.minute_decision.direction if self.minute_decision else "neutral"
        daily_dir = self.daily_decision.direction if self.daily_decision else "neutral"
        dir_score = {"bullish": 1, "bearish": -1, "neutral": 0}
        total = dir_score.get(minute_dir, 0) + dir_score.get(daily_dir, 0)
        if total > 0:
            self.direction = "bullish"
        elif total < 0:
            self.direction = "bearish"
        else:
            self.direction = "neutral"
        conf_values = []
        if self.minute_decision and self.minute_decision.direction != "neutral":
            conf_values.append(self.minute_decision.confidence)
        if self.daily_decision and self.daily_decision.direction != "neutral":
            conf_values.append(self.daily_decision.confidence)
        self.confidence = sum(conf_values) / len(conf_values) if conf_values else 0.0


@dataclass
class ResonanceResult:
    pair_name: str
    signal_a: str
    signal_b: str
    direction: str
    confidence: float
    description: str = ""
    detail_a: Dict[str, Any] = field(default_factory=dict)
    detail_b: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Position:
    symbol: str
    entry_price: float = 0.0
    entry_date: str = ""
    quantity: float = 0.0
    current_price: float = 0.0


@dataclass
class PositionUpdate:
    symbol: str
    action: str
    reason: str = ""
    confidence: float = 0.0
    triggered_signals: List[Dict[str, Any]] = field(default_factory=list)
    current_state: str = "normal"


@dataclass
class VoteThresholds:
    bullish_multiplier: float = 2.0
    bearish_multiplier: float = 2.0
    min_buy_signals: int = 3
    min_sell_signals: int = 3
    strength_threshold: float = 0.3


@dataclass
class PositionRule:
    signal_name: str
    from_direction: Optional[str]
    to_direction: Optional[str]
    action: str
    reason: str
