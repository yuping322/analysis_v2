"""fscore_quality.py — F-Score + Quality 策略类

基于 5 因子（f_score, accrual, grossprofit, debt_to_equity_ratio, current_ratio）
等权 z-score 合成的 long-only 排名策略。

OOS (2024-01 ~ 2025-12, A-share ~5500, 30-hold, 5d rebalance):
    Sharpe=1.060, AnnRet=30.05%, MaxDD=-30.10%

[DEPRECATED] P0-c1: migrated to declarative form.
See ``docs/refactor/audit_fscore_quality_equivalence.md`` for the equivalence
audit. The algorithm is now expressed via ``StrategyMeta(directional_weights=...)``
and compiled through ``WeightedCompositeStrategy._generate_via_compose``.
The class remains as a compatibility shim; new code should use the declarative
form via ``build_strategy()``.
"""

from __future__ import annotations

import warnings

from analysis_v2.strategies.base import BaseStrategy


class FScoreQualityStrategy(BaseStrategy):
    """[SHIM] Deprecated — use declarative StrategyMeta form.

    This class wraps the declarative composite strategy. It is kept for
    compatibility with existing import paths. New code should construct
    a ``StrategyMeta`` with ``directional_weights`` and compile through
    ``build_strategy()``.
    """

    name = "fscore_quality"
    version = "1.0.0"
    description = "F-Score + Quality 等权 z-score 合成选股 (SHIM)"
    tags = ["quality", "value", "fundamental", "long-only", "deprecated"]

    def __new__(cls, *args, **kwargs):
        warnings.warn(
            "FScoreQualityStrategy is deprecated. Use StrategyMeta with "
            "directional_weights and build_strategy() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        instance = super().__new__(cls)
        return instance

    def __init__(self) -> None:
        self._wrapped = None

    def on_init(self, config: dict) -> None:
        from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec
        from analysis_v2.strategies.protocol import WeightedCompositeStrategy

        factor_names = config.get(
            "factor_names",
            ["f_score", "accrual", "grossprofit", "debt_to_equity_ratio", "current_ratio"],
        )
        reversed_set = {"accrual", "debt_to_equity_ratio"}
        meta = StrategyMeta(
            name="fscore_quality",
            directional_weights={f: (-1.0 if f in reversed_set else 1.0) for f in factor_names},
            standardize="zscore",
            top_k=config.get("top_n", 30),
            rebalance_days=config.get("rebalance_days", 5),
            min_factors_required=2,
            weight_compose=WeightComposeSpec(op="equal"),
        )
        self._wrapped = WeightedCompositeStrategy(meta=meta)
        self._top_n = meta.top_k
        self._rebalance_days = meta.rebalance_days

    def on_start(self, data) -> None:
        pass

    def on_data(self, data, date: str) -> None:
        # SHIM: This method is kept for interface compatibility.
        # Actual position generation is handled through the declarative path.
        pass

    def to_config(self) -> dict:
        return {
            "class": self.__class__.__name__,
            "name": self.name,
            "version": self.version,
            "top_n": self._top_n,
            "rebalance_days": self._rebalance_days,
            "deprecated": True,
        }


__all__ = ["FScoreQualityStrategy"]
