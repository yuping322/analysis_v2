"""Pre-built strategy templates."""
from __future__ import annotations

import pandas as pd

from analysis_v2.strategies.base import BaseStrategy


class EqualWeightStrategy(BaseStrategy):
    """Equal-weight all selected stocks."""

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Select all stocks with positive factor value."""
        threshold = kwargs.get("threshold", 0.0)
        return (factor > threshold).astype(int)

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal weights among selected stocks."""
        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)
        w = 1.0 / len(selected)
        weights = pd.Series(0.0, index=signals.index)
        weights[selected.index] = w
        return weights


class MarketCapWeightStrategy(BaseStrategy):
    """Weight by market capitalization."""

    def __init__(self, market_caps: pd.Series | None = None):
        self.market_caps = market_caps

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Select all stocks with positive factor value."""
        threshold = kwargs.get("threshold", 0.0)
        return (factor > threshold).astype(int)

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Market cap weights among selected stocks."""
        caps = kwargs.get("market_caps", self.market_caps)
        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)
        if caps is not None:
            common = selected.index.intersection(caps.index)
            if not common.empty:
                selected_caps = caps[common].abs()
                total = selected_caps.sum()
                if total > 0:
                    weights = pd.Series(0.0, index=signals.index)
                    weights[common] = selected_caps / total
                    return weights
        # Fallback to equal weight
        w = 1.0 / len(selected)
        weights = pd.Series(0.0, index=signals.index)
        weights[selected.index] = w
        return weights


class MomentumStrategy(BaseStrategy):
    """Select top-N stocks by momentum factor."""

    def __init__(self, top_n: int = 5):
        self.top_n = top_n

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Select top N stocks by factor value."""
        top_n = kwargs.get("top_n", self.top_n)
        sorted_idx = factor.sort_values(ascending=False).index
        selected = set(sorted_idx[:top_n])
        return pd.Series({idx: 1 if idx in selected else 0 for idx in factor.index})

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal weights among selected stocks."""
        return EqualWeightStrategy().get_weights(signals, **kwargs)


class MeanReversionStrategy(BaseStrategy):
    """Select bottom-N stocks by deviation factor (mean reversion)."""

    def __init__(self, bottom_n: int = 5):
        self.bottom_n = bottom_n

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Select bottom N stocks by factor value."""
        bottom_n = kwargs.get("bottom_n", self.bottom_n)
        sorted_idx = factor.sort_values(ascending=True).index
        selected = set(sorted_idx[:bottom_n])
        return pd.Series({idx: 1 if idx in selected else 0 for idx in factor.index})

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal weights among selected stocks."""
        return EqualWeightStrategy().get_weights(signals, **kwargs)
