"""Re-exports from core.types for backward compatibility,
plus local type definitions for timing_engine-specific modules.
"""

from __future__ import annotations

from ..core.types import BarEvent, TickEvent
from .market_drawback import DrawbackResult
from .sentiment_gate import SentimentGateResult

__all__ = [
    "BarEvent",
    "DrawbackResult",
    "SentimentGateResult",
    "TickEvent",
]
