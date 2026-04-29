"""
Backtesting Validation Layer

Implements walk-forward backtesting with transaction costs
to validate factor performance in realistic conditions.
"""

from .validation import (
    WalkForwardBacktester,
    BacktestValidationPipeline,
    TransactionCostModel,
    BacktestResult
)

__all__ = [
    "WalkForwardBacktester",
    "BacktestValidationPipeline",
    "TransactionCostModel",
    "BacktestResult",
]