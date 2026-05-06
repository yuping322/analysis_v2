"""
Centralized type definitions for the entire framework.

Includes integration types (formerly in types_integration.py):
BacktestResult, MiningResult, GenerationResult, CompilationResult,
ABC interfaces, and Protocol interfaces.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Tuple, TypedDict

import pandas as pd

if TYPE_CHECKING:
    import numpy as np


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
# Signal Layer Types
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


# =====================================================================
# Voting / Decision Types
# =====================================================================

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


# =====================================================================
# Position Types
# =====================================================================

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


# =====================================================================
# Scan Result (moved from timing_engine/engine.py)
# =====================================================================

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


# =====================================================================
# Integration Types (formerly in types_integration.py)
# =====================================================================

# ── Result Dataclasses ─────────────────────────────────────────────────

@dataclass
class BacktestResult:
    total_return: float
    annual_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    equity_curve: list[float]
    trades: int = 0
    calmar_ratio: float = 0.0
    volatility: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)

    # Benchmark comparison
    benchmark_returns: list[float] = field(default_factory=list)
    alpha: float = 0.0
    beta: float = 0.0
    information_ratio: float = 0.0
    tracking_error: float = 0.0
    up_capture: float = 0.0
    down_capture: float = 0.0
    treynor_ratio: float = 0.0
    relative_drawdown: float = 0.0

    # Period breakdown
    monthly_returns: dict[str, float] = field(default_factory=dict)
    yearly_returns: dict[str, float] = field(default_factory=dict)
    monthly_win_rate: float = 0.0
    best_month: tuple[str, float] = ("", 0.0)
    worst_month: tuple[str, float] = ("", 0.0)

    # Rolling metrics
    rolling_sharpe: list[float] = field(default_factory=list)
    rolling_volatility: list[float] = field(default_factory=list)
    rolling_drawdown: list[float] = field(default_factory=list)
    rolling_win_rate: list[float] = field(default_factory=list)
    rolling_dates: list[str] = field(default_factory=list)

    # Trade analysis
    trade_analysis: dict[str, Any] = field(default_factory=dict)

    # Monitoring alerts
    monitoring_alerts: list[dict[str, Any]] = field(default_factory=list)

    # Statistical tests
    sharpe_ci_lower: float = 0.0
    sharpe_ci_upper: float = 0.0
    annual_return_ci_lower: float = 0.0
    annual_return_ci_upper: float = 0.0
    return_t_stat: float = 0.0
    return_p_value: float = 0.0

    # Metadata
    backtest_id: str = ""
    timestamp: str = ""
    run_config: dict[str, Any] = field(default_factory=dict)
    equity_dates: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BacktestResult:
        return cls(**data)

    def save(self, path: str | Path, fmt: str = "json") -> None:
        import json
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "json":
            path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BacktestResult:
        import json
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def report(self) -> str:
        """Generate a markdown report. Requires analysis_v2.reporting."""
        from analysis_v2.visualization.markdown_report import MarkdownReportGenerator
        return MarkdownReportGenerator(self).generate()


@dataclass
class MiningResult:
    best_factors: list[dict[str, Any]]
    fitness_history: list[list[float]]
    generation_stats: dict[str, Any] = field(default_factory=dict)
    pareto_front: list[Any] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    diversity_history: list[float] = field(default_factory=list)
    early_stopped: bool = False
    stagnation_count: int = 0


@dataclass
class GenerationResult:
    expressions: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)
    total_generated: int = 0


@dataclass
class CompilationResult:
    ast: Any = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    is_valid: bool = True


# ── ABC Interfaces ─────────────────────────────────────────────────────

class BacktestEngine(ABC):
    @abstractmethod
    def run(self, data: pd.DataFrame, factor: pd.Series | pd.DataFrame, **kwargs) -> BacktestResult:
        ...

    @abstractmethod
    def get_metrics(self, result: BacktestResult) -> dict[str, float]:
        ...

    @abstractmethod
    def get_equity_curve(self, result: BacktestResult) -> pd.Series:
        ...


class FactorMiner(ABC):
    @abstractmethod
    def mine(self, base_factors: list[str], data: pd.DataFrame, **kwargs) -> MiningResult:
        ...

    @abstractmethod
    def get_population(self) -> list[Any]:
        ...

    @abstractmethod
    def get_pareto_front(self) -> list[Any]:
        ...


class FactorGenerator(ABC):
    @abstractmethod
    def generate(self, base_factors: list[str], **kwargs) -> GenerationResult:
        ...

    @abstractmethod
    def get_expressions(self) -> list[str]:
        ...


class FormulaCompiler(ABC):
    @abstractmethod
    def compile(self, expression: str) -> CompilationResult:
        ...

    @abstractmethod
    def validate(self, expression: str) -> tuple[bool, list[str], list[str]]:
        ...


# ── Protocol Interfaces (structural subtyping) ─────────────────────────

class StrategyProtocol(Protocol):
    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series: ...
    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series: ...


class DataSourceProtocol(Protocol):
    def get_ohlcv(self, symbols: list[str], start: str, end: str) -> pd.DataFrame: ...
    def get_factor(self, factor_name: str, symbols: list[str], start: str, end: str) -> pd.Series: ...
