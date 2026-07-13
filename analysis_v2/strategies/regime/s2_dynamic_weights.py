"""S2_DynamicWeights — rolling-IR factor weighting (AlphaForge-style).

Migrated from the repo-root ``strategies/s2_dynamic_weights.py`` (ADR-0004).
Each factor's daily weight is proportional to its trailing 60-day
information ratio (IC mean / IC std), so factors currently working well get
more weight (and a poorly-performing factor can even flip sign).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics import FactorEval
from analysis_v2.factors.cross_section_ops import cross_zscore, negate
from analysis_v2.strategies.regime.common import build_topk_weights, rebalance_mask

DYNAMIC_WEIGHT_FACTORS = [
    "residual_volatility",
    "momentum",
    "grossprofitability",
    "liquidity_amihud",
    "f_score",
]

_INVERTED_FACTORS = ("residual_volatility", "liquidity_amihud")

IC_WINDOW = 60
MIN_IC_DAYS = 30


class DynamicWeightsStrategy:
    """Rolling-IR dynamic factor weighting (S2)."""

    def __init__(self, top_k: int = 30, rebalance_days: int = 5):
        self.top_k = top_k
        self.rebalance_days = rebalance_days

    @property
    def name(self) -> str:
        return "S2_DynamicWeights"

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        usable = [f for f in DYNAMIC_WEIGHT_FACTORS if f in factor_panels]
        if not usable or close_panel.empty:
            return pd.DataFrame()

        dates = close_panel.index
        for fname in usable:
            dates = dates.intersection(factor_panels[fname].index)
        if len(dates) == 0:
            return pd.DataFrame()

        forward_returns = close_panel.pct_change(fill_method=None).shift(-1)

        zscore_panels: dict[str, pd.DataFrame] = {}
        ir_by_factor: dict[str, pd.Series] = {}
        evalu = FactorEval()
        for fname in usable:
            fp = factor_panels[fname].reindex(dates)
            if fname in _INVERTED_FACTORS:
                fp = negate(fp)
            zscore_panels[fname] = cross_zscore(fp)
            ic = evalu.ic(
                fp, forward_returns.reindex(dates), method="rank", min_stocks=30
            )
            ic_mean = ic.rolling(IC_WINDOW, min_periods=MIN_IC_DAYS).mean()
            ic_std = ic.rolling(IC_WINDOW, min_periods=MIN_IC_DAYS).std()
            ir_by_factor[fname] = (ic_mean / ic_std.replace(0, np.nan)).fillna(0.0)

        is_rebalance = rebalance_mask(dates, self.rebalance_days)
        scores_by_date: dict = {}
        for d in dates[is_rebalance]:
            irs = [ir_by_factor[f].get(d, 0.0) for f in usable]
            abs_sum = sum(abs(x) for x in irs)
            if abs_sum < 1e-6:
                continue
            weights = [x / abs_sum for x in irs]
            composite = pd.Series(0.0, index=close_panel.columns)
            for w, fname in zip(weights, usable, strict=False):
                z = zscore_panels[fname]
                if d not in z.index:
                    continue
                row = z.loc[d]
                composite = composite.add(
                    w * row.reindex(close_panel.columns).fillna(0.0), fill_value=0.0
                )
            scores_by_date[d] = composite

        return build_topk_weights(
            scores_by_date, close_panel.columns, dates, self.top_k
        )


__all__ = ["DYNAMIC_WEIGHT_FACTORS", "DynamicWeightsStrategy"]
