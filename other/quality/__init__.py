"""
Quality Gate Layer

Validates factor quality through statistical testing, IC analysis,
and multiple testing correction.
"""

from .gate import (
    QualityGate,
    QualityGateResult,
    QualityMetrics,
    FactorStatus
)

__all__ = [
    "QualityGate",
    "QualityGateResult",
    "QualityMetrics",
    "FactorStatus",
]