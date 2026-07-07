"""Strategy A — legacy strategy (stub)."""
from __future__ import annotations

from analysis_v2.backtesting.strategies.base import BaseStrategy


class StrategyA_Base(BaseStrategy):
    """Strategy A base stub for compatibility."""
    name = "StrategyA_Base"
    version = "0.1.0"

    def generate_signals(self, factor, **kwargs):
        import pandas as pd
        return pd.Series(0.0, index=factor.index)

    def get_weights(self, signals, **kwargs):
        return signals * 0.0

    def to_config(self):
        return {"name": self.name, "version": self.version}


STRATEGY_A_CLASSES: dict[str, type[BaseStrategy]] = {}
STRATEGY_A_CONFIGS: dict = {}
