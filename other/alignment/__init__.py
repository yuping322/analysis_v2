"""
Multi-frequency Alignment Layer

Aligns alternative data from different frequencies (daily, weekly, monthly)
to a common daily frequency for factor computation.
"""

from .frequency import (
    TradingCalendar,
    FrequencyAligner,
    ForwardFillAligner,
    VWAPAligner,
    LastValueAligner,
    FrequencyAlignmentPipeline,
    DEFAULT_ALIGNMENT_CONFIGS
)

__all__ = [
    "TradingCalendar",
    "FrequencyAligner",
    "ForwardFillAligner",
    "VWAPAligner",
    "LastValueAligner",
    "FrequencyAlignmentPipeline",
    "DEFAULT_ALIGNMENT_CONFIGS",
]