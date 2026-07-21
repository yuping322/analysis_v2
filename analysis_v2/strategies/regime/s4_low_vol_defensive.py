"""S4_LowVolDefensive — low-volatility / reversal / momentum defensive strategy.

Migrated from the repo-root ``strategies/s4_low_vol_defensive.py`` (ADR-0004).
Equal-weight z-score composite over defensive factors, with a regime-driven
cash allocation: 50% cash in high-vol regimes, 40% in bear markets, fully
invested in bull/sideways.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.strategies.regime.common import (
    build_topk_weights,
    compute_market_regime,
    rebalance_mask,
)

DEFENSIVE_FACTORS = [
    "residual_volatility",
    "beta",
    "reversal_1y",
    "reversal_2y",
    "momentum",
    "beta_raw",
    "mom_1y",
    "reverse_1m",
]

_INVERTED_FACTORS = (
    "residual_volatility",
    "beta",
    "beta_raw",
    "reversal_1y",
    "reversal_2y",
    "reverse_1m",
)

_REGIME_CASH = {"bear": 0.50, "high_vol": 0.40, "sideways": 0.0, "bull": 0.0}


class LowVolDefensiveStrategy:
    """Low-vol / reversal / momentum defensive composite (S4)."""

    def __init__(self, top_k: int = 30, rebalance_days: int = 5):
        self.top_k = top_k
        self.rebalance_days = rebalance_days

    @property
    def name(self) -> str:
        return "S4_LowVolDefensive"

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        usable = [f for f in DEFENSIVE_FACTORS if f in factor_panels]
        if not usable or close_panel.empty:
            return pd.DataFrame()

        dates = close_panel.index
        regime_labels = (
            compute_market_regime(close_panel).reindex(dates).ffill().fillna("sideways")
        )

        is_rebalance = rebalance_mask(dates, self.rebalance_days)
        scores_by_date: dict = {}
        cash_by_date: dict = {}
        for d in dates[is_rebalance]:
            cash_by_date[d] = _REGIME_CASH.get(regime_labels.loc[d], 0.0)
            scores = []
            for fname in usable:
                fp = factor_panels[fname]
                if d not in fp.index:
                    continue
                fv = fp.loc[d].dropna()
                if len(fv) < 10:
                    continue
                if fname in _INVERTED_FACTORS:
                    fv = -fv
                z = (fv - fv.mean()) / (fv.std() + 1e-10)
                scores.append(z)
            if scores:
                scores_by_date[d] = pd.concat(scores, axis=1).mean(axis=1)

        return build_topk_weights(
            scores_by_date, close_panel.columns, dates, self.top_k, cash_by_date
        )


__all__ = ["DEFENSIVE_FACTORS", "LowVolDefensiveStrategy"]
