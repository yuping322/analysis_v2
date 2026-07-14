"""F-Score + Quality composite factor — equally-weighted z-score of 5 robust signals.

Registers ``composite_fscore_quality`` into FactorRegistry.

The composite is built from 5 fundamental factors:
  - f_score (Piotroski F-Score)
  - accrual (reversed: higher accrual → lower quality)
  - grossprofit (gross profitability, Novy-Marx)
  - debt_to_equity_ratio (reversed: lower leverage → higher quality)
  - current_ratio (liquidity buffer)

All factors are cross-sectional z-scored and equally weighted.
Empty panels are gracefully skipped.

Usage:
    from analysis_v2.core import FactorCache
    cache = FactorCache()
    panel = cache.get("composite_fscore_quality", "2024-01-01", "2025-12-31")

OOS (2024-01 ~ 2025-12, A-share ~5500, 30-hold long-only):
    Sharpe=1.060, AnnRet=30.05%, MaxDD=-30.10%
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.factors.base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

_NAME = "composite_fscore_quality"
_SOURCE_FACTORS = [
    "f_score",
    "accrual",
    "grossprofit",
    "debt_to_equity_ratio",
    "current_ratio",
]
_REVERSED = {"accrual", "debt_to_equity_ratio"}  # lower is better


def _zscore_cross_section(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score per date."""
    mean = panel.mean(axis=1)
    std = panel.std(axis=1).replace(0, np.nan)
    return panel.sub(mean, axis=0).div(std, axis=0)


class CompositeFScoreQuality(FactorBase):
    """F-Score + Quality composite (equally-weighted z-score of 5 factors)."""

    name = _NAME
    aliases = ["FSCORE_QUALITY", "fscore_quality_composite"]
    category = "composite"
    description = (
        "Piotroski F-Score + quality factors equally-weighted z-score composite"
    )
    cross_sectional = True
    depends_on = list(_SOURCE_FACTORS)
    params = {
        "source_factors": _SOURCE_FACTORS,
        "reversed": list(_REVERSED),
        "oos_sharpe_2y": 1.060,
        "oos_annual_return_2y": 0.3005,
        "oos_max_drawdown_2y": -0.3010,
    }

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """Single-symbol fallback — returns cross-sectional z-score for one symbol.

        For batch computation, prefer ``compute_batch``.
        """
        panel = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if panel.empty:
            return pd.Series(dtype=float)
        return panel.iloc[:, 0] if panel.shape[1] > 0 else pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        if end_date is None or start_date is None:
            logger.warning("Composite %s needs start_date and end_date", _NAME)
            return pd.DataFrame()
        cache = FactorCache()
        names = self.params["source_factors"]
        panels, _ = cache.with_returns(names, start_date, end_date)

        if not panels:
            logger.warning("No source factors available for %s", _NAME)
            return pd.DataFrame()

        common_idx: pd.Index | None = None
        scores: list[pd.DataFrame] = []
        for fname in names:
            fp = panels.get(fname)
            if fp is None or fp.empty:
                logger.debug("Skipping empty factor panel: %s", fname)
                continue
            fv = fp.copy()
            if fname in _REVERSED:
                fv = -fv
            fv = _zscore_cross_section(fv)
            scores.append(fv)
            if common_idx is None:
                common_idx = fv.index
            else:
                common_idx = common_idx.intersection(fp.index)

        if len(scores) < 2:
            logger.warning("Not enough source panels (got %d, need >=2)", len(scores))
            return pd.DataFrame()

        aligned = [s.reindex(common_idx) for s in scores]
        # Stack and average across factors (axis=0 of stacked frame), then unstack
        stacked = pd.concat([s.stack() for s in aligned], axis=1)
        composite = stacked.mean(axis=1).unstack()
        # final re-zscore
        composite = _zscore_cross_section(composite)
        return composite.reindex(columns=symbols)


# Register into FactorRegistry so FactorCache can discover it
FactorRegistry.register(_NAME, CompositeFScoreQuality())
logger.info("Registered composite factor: %s (OOS Sharpe=%.3f)", _NAME, 1.060)
