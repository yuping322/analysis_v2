"""Public API for the timing_engine module.

Unified timing engine + real-time data pipeline (merged from realtime/).
"""

from __future__ import annotations

from ..core.types import BarEvent, QuoteEvent, TickEvent
from .accumulating_data_source import AccumulatingDataSource
from .bar_builder import BarBuilder
from .config import (
    DEFAULT_WATCHLIST,
    INTRADAY_SIGNALS,
    MINUTE_RESONANCE_PAIRS,
    MINUTE_SIGNAL_WEIGHTS,
    MINUTE_SIGNALS,
    PRE_MARKET_SIGNALS,
    RESONANCE_PAIRS,
    SIGNAL_WEIGHTS,
    LiveConfig,
    ScheduleConfig,
    VoteThresholds,
    schedule,
    vote_thresholds,
)
from .cross_validator import CrossValidator, ResonanceResult
from .engine import ScanResult, TimingEngine
from .formatter import OutputFormatter
from .orchestrator import SignalOrchestrator, SignalResult
from .output import JSONHandler, OutputBus, OutputEvent, PrintHandler, SQLiteHandler
from .pipeline import ScanPipeline
from .position_monitor import Position, PositionMonitor, PositionUpdate
from .replay_verifier import ComparisonReport, ReplayVerifier
from .runner import BarTrigger, EngineRunner, ReplayTrigger, TimerTrigger, TriggerEvent
from .signal_accumulator import SignalAccumulator
from .signal_runner import HybridDataSource, RealtimeSignalRunner
from .state_router import RouterState, StateRouter
from .stock_filter import StockFilter
from .tick_buffer import TickBuffer
from .voting import TradingDecision, VoteSummary, VotingAggregator

__all__ = [
    "TimingEngine",
    "ScanResult",
    "SignalOrchestrator",
    "SignalResult",
    "VotingAggregator",
    "VoteSummary",
    "TradingDecision",
    "CrossValidator",
    "ResonanceResult",
    "PositionMonitor",
    "Position",
    "PositionUpdate",
    "SignalAccumulator",
    "OutputFormatter",
    "OutputBus",
    "OutputEvent",
    "PrintHandler",
    "JSONHandler",
    "EngineRunner",
    "TimerTrigger",
    "BarTrigger",
    "ReplayTrigger",
    "TriggerEvent",
    "ScanPipeline",
    "LiveConfig",
    "ScheduleConfig",
    "VoteThresholds",
    "schedule",
    "vote_thresholds",
    "DEFAULT_WATCHLIST",
    "PRE_MARKET_SIGNALS",
    "INTRADAY_SIGNALS",
    "MINUTE_SIGNALS",
    "MINUTE_SIGNAL_WEIGHTS",
    "MINUTE_RESONANCE_PAIRS",
    "SIGNAL_WEIGHTS",
    "RESONANCE_PAIRS",
    # From realtime/ merge
    "TickEvent",
    "BarEvent",
    "QuoteEvent",
    "TickBuffer",
    "BarBuilder",
    "RealtimeSignalRunner",
    "HybridDataSource",
    "AccumulatingDataSource",
    "ReplayVerifier",
    "ComparisonReport",
    "StockFilter",
    "SQLiteHandler",
    # State router
    "RouterState",
    "StateRouter",
]
