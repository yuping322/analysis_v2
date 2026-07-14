"""S3_FscoreQuality — F-Score / quality / value composite strategy.

Migrated from the repo-root ``strategies/s3_fscore_quality.py`` (ADR-0004).
Equal-weight z-score composite over the F-Score family of quality and value
factors (``accrual`` and ``debt_to_equity_ratio`` are inverted — lower is
better for both).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.strategies.regime.common import build_topk_weights, rebalance_mask

FSCORE_FACTORS = [
    "f_score",
    "roa_q",
    "roa_ttm",
    "accrual",
    "gross_profitability",
    "grossprofitability",
    "grossprofit",
    "book_to_price",
    "debt_to_equity_ratio",
    "current_ratio",
    "roe",
    "roic",
    "earnings_yield",
]

_INVERTED_FACTORS = ("accrual", "debt_to_equity_ratio")


class FscoreQualityStrategy:
    """F-Score + quality + value composite (S3)."""

    def __init__(self, top_k: int = 30, rebalance_days: int = 5):
        self.top_k = top_k
        self.rebalance_days = rebalance_days

    @property
    def name(self) -> str:
        return "S3_FscoreQuality"

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        usable = [f for f in FSCORE_FACTORS if f in factor_panels]
        if not usable or close_panel.empty:
            return pd.DataFrame()

        dates = close_panel.index
        is_rebalance = rebalance_mask(dates, self.rebalance_days)
        scores_by_date: dict = {}
        for d in dates[is_rebalance]:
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
            scores_by_date, close_panel.columns, dates, self.top_k
        )


__all__ = ["FSCORE_FACTORS", "FscoreQualityStrategy"]
