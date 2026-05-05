"""Strategy base class."""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseStrategy(ABC):
    """Abstract base class for trading strategies."""

    @abstractmethod
    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Generate entry/exit signals from factor values.

        Args:
            factor: Factor values indexed by stock/symbol

        Returns:
            Series with 1 for selected, 0 for not selected
        """
        ...

    @abstractmethod
    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Allocate weights based on signals.

        Args:
            signals: Signal series (1 = selected, 0 = not)

        Returns:
            Weight series summing to 1.0
        """
        ...
