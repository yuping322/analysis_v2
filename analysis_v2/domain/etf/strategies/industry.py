"""Industry ETF rotation strategy."""

from __future__ import annotations

from typing import Any

from ..adapters.signals import TopKSelector, WeightedFeatureRanker
from .momentum import MomentumRotationStrategy


class IndustryRotationStrategy(MomentumRotationStrategy):
    """R² momentum rotation with one representative per industry category."""

    name = "etf_industry_rotation"
    version = "1.0.0"
    family = "industry_rotation"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._ranker = WeightedFeatureRanker(
            {"etf_r2_momentum": 0.7, "volatility_20": 0.3},
            group_by="category",
        )
        self._selector = TopKSelector(
            top_k=self.top_k,
            max_per_category=1,
            max_per_exposure=1,
        )


__all__ = ["IndustryRotationStrategy"]
