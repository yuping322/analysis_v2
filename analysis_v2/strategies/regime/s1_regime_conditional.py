"""S1_RegimeConditional — regime-dependent factor selection strategy.

Migrated from the repo-root ``strategies/s1_regime_conditional.py`` (ADR-0004).
Core logic unchanged: each market regime (bull/bear/sideways/high_vol) uses a
different factor combination, factors are z-scored and equally combined, and
a defensive cash allocation kicks in outside bull markets. Hysteresis keeps
the regime from flip-flopping day to day.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.strategies.regime.common import (
    build_topk_weights,
    compute_market_regime,
    hysteresis_smooth,
    rebalance_mask,
)

REGIME_FACTORS: dict[str, list[str]] = {
    "bull": ["momentum", "rank_1m", "grossprofit", "yoy_or", "eps"],
    "bear": [
        "f_score",
        "residual_volatility",
        "accrual",
        "defense_quality_raw",
        "profitability",
    ],
    "sideways": [
        "reversal_1y",
        "sp",
        "liquidity_amihud",
        "mom_1y",
        "reverse_1m",
        "book_to_price",
    ],
    "high_vol": [
        "beta",
        "residual_volatility",
        "liquidity_amihud",
        "m_score",
        "beta_raw",
    ],
}

REGIME_CASH: dict[str, float] = {
    "bull": 0.0,
    "bear": 0.40,
    "sideways": 0.10,
    "high_vol": 0.50,
}


class RegimeConditionalStrategy:
    """Regime-conditional factor selection (S1)."""

    def __init__(
        self, top_k: int = 30, rebalance_days: int = 20, min_cash_days: int = 3
    ):
        self.top_k = top_k
        self.rebalance_days = rebalance_days
        self.min_cash_days = min_cash_days

    @property
    def name(self) -> str:
        return "S1_RegimeConditional"

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if close_panel.empty:
            return pd.DataFrame()

        regime_labels = compute_market_regime(close_panel)
        dates = close_panel.index.intersection(regime_labels.index)
        regime_aligned = regime_labels.reindex(dates).ffill().fillna("sideways")
        state = hysteresis_smooth(regime_aligned, self.min_cash_days)

        is_rebalance = rebalance_mask(dates, self.rebalance_days)
        scores_by_date: dict = {}
        cash_by_date: dict = {}
        for d in dates[is_rebalance]:
            reg = state.loc[d]
            factors = REGIME_FACTORS.get(reg, ["momentum"])
            cash_by_date[d] = REGIME_CASH.get(reg, 0.0)

            active_scores = []
            for fname in factors:
                fp = factor_panels.get(fname)
                if fp is None or d not in fp.index:
                    continue
                fv = fp.loc[d].dropna()
                if len(fv) < 5:
                    continue
                z = (fv - fv.mean()) / (fv.std() + 1e-10)
                active_scores.append(z)
            if active_scores:
                scores_by_date[d] = pd.concat(active_scores, axis=1).mean(axis=1)

        return build_topk_weights(
            scores_by_date, close_panel.columns, dates, self.top_k, cash_by_date
        )


__all__ = ["REGIME_CASH", "REGIME_FACTORS", "RegimeConditionalStrategy"]
