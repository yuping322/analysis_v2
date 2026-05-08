"""Public API for the timing_engine module.

Unified timing engine + real-time data pipeline (merged from realtime/).
"""
from __future__ import annotations


from ..core.types import TickEvent, BarEvent, QuoteEvent

from .engine import TimingEngine, ScanResult
from .orchestrator import SignalOrchestrator, SignalResult
from .voting import VotingAggregator, VoteSummary, TradingDecision
from .cross_validator import CrossValidator, ResonanceResult
from .position_monitor import PositionMonitor, Position, PositionUpdate
from .signal_accumulator import SignalAccumulator
from .formatter import OutputFormatter
from .output import OutputBus, OutputEvent, PrintHandler, JSONHandler
from .runner import EngineRunner, TimerTrigger, BarTrigger, ReplayTrigger, TriggerEvent
from .pipeline import ScanPipeline

from .tick_buffer import TickBuffer
from .bar_builder import BarBuilder
from .signal_runner import RealtimeSignalRunner, HybridDataSource
from .accumulating_data_source import AccumulatingDataSource
from .output import SQLiteHandler
from .replay_verifier import ReplayVerifier, ComparisonReport
from .stock_filter import StockFilter
from .config import (
    LiveConfig,
    ScheduleConfig,
    VoteThresholds,
    schedule,
    vote_thresholds,
    DEFAULT_WATCHLIST,
    PRE_MARKET_SIGNALS,
    INTRADAY_SIGNALS,
    MINUTE_SIGNALS,
    MINUTE_SIGNAL_WEIGHTS,
    MINUTE_RESONANCE_PAIRS,
    SIGNAL_WEIGHTS,
    RESONANCE_PAIRS,
)

__all__ = [
    "TimingEngine", "ScanResult",
    "SignalOrchestrator", "SignalResult",
    "VotingAggregator", "VoteSummary", "TradingDecision",
    "CrossValidator", "ResonanceResult",
    "PositionMonitor", "Position", "PositionUpdate",
    "SignalAccumulator",
    "OutputFormatter",
    "OutputBus", "OutputEvent", "PrintHandler", "JSONHandler",
    "EngineRunner", "TimerTrigger", "BarTrigger", "ReplayTrigger", "TriggerEvent",
    "ScanPipeline",
    "LiveConfig", "ScheduleConfig", "VoteThresholds",
    "schedule", "vote_thresholds",
    "DEFAULT_WATCHLIST", "PRE_MARKET_SIGNALS", "INTRADAY_SIGNALS",
    "MINUTE_SIGNALS", "MINUTE_SIGNAL_WEIGHTS", "MINUTE_RESONANCE_PAIRS",
    "SIGNAL_WEIGHTS", "RESONANCE_PAIRS",
    # From realtime/ merge
    "TickEvent", "BarEvent", "QuoteEvent",
    "TickBuffer", "BarBuilder",
    "RealtimeSignalRunner", "HybridDataSource",
    "AccumulatingDataSource",
    "ReplayVerifier", "ComparisonReport",
    "StockFilter",
    "SQLiteHandler",
]
