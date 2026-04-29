"""
Point-in-Time Correction Layer

Ensures backtests use only historically available data by correcting
for publication lags and data availability timing.
"""

from .corrector import PITCorrector, PITConfig, DEFAULT_PIT_CONFIGS

__all__ = [
    "PITCorrector",
    "PITConfig",
    "DEFAULT_PIT_CONFIGS",
]