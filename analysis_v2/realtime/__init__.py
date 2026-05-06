"""DEPRECATED: realtime has been merged into timing_engine.

All exports available from:
    from analysis_v2.timing_engine import TickEvent, BarBuilder, ...
"""
import warnings
warnings.warn(
    "realtime package is deprecated, use analysis_v2.timing_engine instead.",
    DeprecationWarning, stacklevel=2,
)
from analysis_v2.timing_engine import (
    TickEvent, BarEvent, QuoteEvent,
    TickBuffer, BarBuilder,
    RealtimeSignalRunner, HybridDataSource,
    AccumulatingDataSource,
    ReplayVerifier, ComparisonReport,
)
__all__ = [
    "TickEvent", "BarEvent", "QuoteEvent",
    "TickBuffer", "BarBuilder",
    "RealtimeSignalRunner", "HybridDataSource",
    "AccumulatingDataSource",
    "ReplayVerifier", "ComparisonReport",
]
