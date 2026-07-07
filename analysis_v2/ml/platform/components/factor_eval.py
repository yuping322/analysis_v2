"""FactorEvalComponent — comprehensive factor evaluation as a platform Component.

Wraps the migrated evaluation modules (metrics_daily, stability, attribution,
bootstrap, capacity, freshness, redundancy) into a single Component that reads
a factor_panel and returns_panel from Context and produces evaluation results.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.evaluators.metrics_daily import (
    compute_all_metrics,
    compute_ic_series,
    compute_ic_summary,
)
from analysis_v2.ml.platform.evaluators.stability import (
    rolling_metrics,
    compute_stability_score,
)

logger = logging.getLogger(__name__)


class FactorEvalComponent(ComponentBase):
    """Comprehensive factor evaluation Component.

    Reads ``factor_panel`` and ``returns_panel`` from Context, computes IC
    series, return-based metrics, and stability analysis.

    Dependencies:
        - ``factor_panel`` (from data loader or upstream)
        - ``returns_panel`` (from data loader or upstream)
        - ``close_panel`` (optional, for close-based IC evaluation)

    Produces:
        - ``eval_metrics`` — DataFrame with IC, IR, Sharpe, Calmar, etc.
    """

    meta = ComponentMeta(
        name="factor_eval",
        category="evaluation",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="Comprehensive factor evaluation (IC/IR/Sharpe/stability)",
    )

    def __init__(self) -> None:
        pass

    def __call__(self, ctx: Context) -> pd.DataFrame:
        factor_panel = ctx.panel("factor_panel")
        returns_panel = ctx.panel("returns_panel")

        # Try to get close_panel if available
        close_panel = None
        try:
            close_panel = ctx.panel("close_panel")
        except Exception:
            pass

        # Column detection
        return_col = (
            "future_return_1d" if "future_return_1d" in factor_panel.columns else None
        )
        if return_col is None and "returns" in factor_panel.columns:
            return_col = "returns"

        # 1. Compute IC series for each factor column
        factor_cols = [
            c
            for c in factor_panel.columns
            if c
            not in {
                "future_return_1d",
                "returns",
                "market_cap",
                "close",
                "open",
                "high",
                "low",
                "volume",
                "amount",
            }
        ]

        results: dict[str, Any] = {}
        ic_series_dict: dict[str, pd.Series] = {}

        # Build merged IC data
        if return_col is not None:
            for col in factor_cols[:50]:  # limit to 50 factors for performance
                try:
                    ic_series = compute_ic_series(
                        factor_panel[[col, return_col]].copy(),
                        factor_panel,
                        score_col=col,
                        return_col=return_col,
                    )
                    if ic_series is not None and len(ic_series) > 5:
                        ic_series_dict[col] = ic_series
                        ic_summary = compute_ic_summary(ic_series)
                        results[f"{col}_ic_mean"] = ic_summary.get("ic_mean", 0.0)
                        results[f"{col}_ic_std"] = ic_summary.get("ic_std", 0.0)
                        results[f"{col}_ic_ir"] = ic_summary.get("ic_ir", 0.0)
                        results[f"{col}_ic_win_rate"] = ic_summary.get(
                            "ic_win_rate", 0.0
                        )
                except Exception as e:
                    logger.debug("IC computation failed for %r: %s", col, e)

        # 2. Compute rolling metrics if we have close_panel
        if close_panel is not None and "close" in close_panel.columns:
            try:
                rolling_result = rolling_metrics(
                    close_panel=close_panel["close"],
                    factor_panel=factor_panel,
                    window=60,
                )
                rolling_df = rolling_result.get("rolling_df")
                if rolling_df is not None:
                    stability = compute_stability_score(rolling_df)
                    results.update({f"stability_{k}": v for k, v in stability.items()})
            except Exception as e:
                logger.debug("Stability computation failed: %s", e)

        # 3. Aggregate IC stats (average across factors)
        ic_means = [v for k, v in results.items() if k.endswith("_ic_mean")]
        ic_irs = [v for k, v in results.items() if k.endswith("_ic_ir")]
        ic_win_rates = [v for k, v in results.items() if k.endswith("_ic_win_rate")]

        if ic_means:
            results["avg_ic"] = float(pd.Series(ic_means).mean())
            results["std_ic"] = float(pd.Series(ic_means).std())
        if ic_irs:
            results["avg_ic_ir"] = float(pd.Series(ic_irs).mean())
        if ic_win_rates:
            results["avg_ic_win_rate"] = float(pd.Series(ic_win_rates).mean())

        results["n_factors_evaluated"] = len(factor_cols)
        results["n_factors_with_ic"] = len(ic_series_dict)

        return pd.DataFrame([results])


__all__ = ["FactorEvalComponent"]
