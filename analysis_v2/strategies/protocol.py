"""Unified Strategy Protocol.

This protocol defines a single ``Strategy`` Interface that the three
existing engines (BaseStrategy / CombinedStrategy / C7) can adapt to.
New strategies should implement this protocol directly rather than
extending any of the above legacy base classes.

Adapters live in ``analysis_v2.strategies.adapters``.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import pandas as pd


# ═════════════════════════════════════════════════════════════════════════
#  Strategy Protocol
# ═════════════════════════════════════════════════════════════════════════


@runtime_checkable
class Strategy(Protocol):
    """Unified strategy protocol.

    All strategy engines (BaseStrategy / CombinedStrategy / C7 / legacy)
    expose this interface.

    Core contract:
      - ``generate()`` is the single entry point.
      - Input: full panels (date x symbol), not single cross-sections.
      - Output: date x symbol weight matrix; each row sums to ~1.
      - State: callers manage persistence (strategy instances should be deterministic).
    """

    @property
    def name(self) -> str: ...

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Generate weight matrix (date x symbol); each row weight sum ~ 1.

        Args:
            factor_panels: ``{factor_name: DataFrame(date x symbol)}``.
            close_panel: Close prices DataFrame(date x symbol).

        Returns:
            DataFrame(date x symbol), weights in [0, 1], each row sum ~ 1.
            Empty DataFrame denotes a flat / no-position day.
        """
        ...


# ═════════════════════════════════════════════════════════════════════════
#  Helpers
# ═════════════════════════════════════════════════════════════════════════


def _row_topk_equal_weights(
    composite: pd.DataFrame,
    top_k: int,
) -> pd.DataFrame:
    """Convert a composite score panel into a top-K equal-weight weight matrix.

    For each row (date), pick the top-``top_k`` symbols by score and assign
    weight ``1/top_k``; ties broken by lex order. NaN scores get weight 0.
    Rows with fewer than ``top_k`` valid scores scale weights to sum to 1.
    """
    if composite.empty:
        return pd.DataFrame()

    aligned = composite.copy()
    k = max(1, int(top_k))

    def _row_weights(row: pd.Series) -> pd.Series:
        out = pd.Series(0.0, index=row.index)
        valid = row.dropna()
        if valid.empty:
            return out
        n = min(k, len(valid))
        # nlargest keeps original index order for ties -> deterministic
        top = valid.nlargest(n)
        out.loc[top.index] = 1.0 / n
        return out

    weights = aligned.apply(_row_weights, axis=1)
    return weights.astype(float)


# ═════════════════════════════════════════════════════════════════════════
#  WeightedCompositeStrategy -- most common
# ═════════════════════════════════════════════════════════════════════════


class WeightedCompositeStrategy:
    """Weighted composite strategy -- built directly from a weights dict.

    Equivalent to the legacy CombinedStrategy ``score_composite()`` path
    (without ML).  Logic:

      1. ``composite = sum(weights[f] * rank_pct(factor_panels[f]) for f in weights)``
      2. for each date, take top-``top_k`` stocks, equal weight ``1/top_k``
    """

    def __init__(
        self,
        name: str,
        weights: dict[str, float],
        top_k: int = 30,
    ):
        self._name = name
        self._weights = dict(weights)
        self._top_k = top_k

    @property
    def name(self) -> str:
        return self._name

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if not self._weights:
            return pd.DataFrame()

        composite: pd.DataFrame | None = None
        for fname, w in self._weights.items():
            panel = factor_panels.get(fname)
            if panel is None or panel.empty:
                continue
            # Per-row percentile rank (cross-sectional, 0..1)
            ranked = panel.rank(axis=1, pct=True, method="average")
            contribution = ranked * float(w)
            if composite is None:
                composite = contribution.copy()
            else:
                # Align on common index/columns
                composite, contribution = composite.align(contribution, join="outer")
                composite = composite.fillna(0.0) + contribution.fillna(0.0)

        if composite is None or composite.empty:
            return pd.DataFrame()

        # Honor top_k override via kwargs
        top_k = int(kwargs.pop("top_k", self._top_k))
        weights_df = _row_topk_equal_weights(composite, top_k)

        # Align to close_panel where possible
        if not close_panel.empty:
            weights_df = weights_df.reindex(
                index=close_panel.index, columns=close_panel.columns
            ).fillna(0.0)
        return weights_df.astype(float)


__all__ = [
    "Strategy",
    "WeightedCompositeStrategy",
]
