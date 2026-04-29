"""
Factor Neutralization Layer

Removes market, industry, and style factor exposures to isolate
pure alternative alpha signals.
"""

from .neutralizer import (
    FactorNeutralizer,
    NeutralizationResult,
    StyleFactorLibrary
)

__all__ = [
    "FactorNeutralizer",
    "NeutralizationResult",
    "StyleFactorLibrary",
]