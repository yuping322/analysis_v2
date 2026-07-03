"""Rolling backtest Component — fold-based walk-forward backtesting.

Absorbed from v3/pipelines/rolling_backtest.py.

Key abstractions:
- ``RollingBacktestComponent``: Component for PipelineBuilder.
- ``generate_folds``: pure fold generation (monthly/quarterly).
- ``compute_cross_sectional_ic``: per-date IC computation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.components.backtest.daily_engine import (
    run_daily_backtest,
)
from analysis_v2.ml.platform.evaluators.metrics_daily import compute_all_metrics
from analysis_v2.ml.platform.primitives.expression import safe_eval_factor

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fold generation
# ---------------------------------------------------------------------------


@dataclass
class Fold:
    """A single train/test fold in a rolling backtest."""

    index: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    label_horizon: int = 1


def generate_folds(
    all_dates: list[datetime],
    train_window_days: int = 504,  # ~24 months
    gap_days: int = 21,  # ~1 month
    retrain_freq_days: int = 21,  # monthly retrain
) -> list[Fold]:
    """Generate train/test folds for rolling backtest.

    Each fold:
        train: [train_start, train_end]
        gap: (train_end, test_start)   — embargo period
        test: [test_start, test_end]

    Args:
        all_dates: Sorted list of all available trading dates.
        train_window_days: Number of trading days in training window.
        gap_days: Number of trading days for gap/embargo.
        retrain_freq_days: Number of trading days between retraining points.

    Returns:
        List of Fold dataclass instances.
    """
    if len(all_dates) < train_window_days + gap_days + 1:
        raise ValueError(
            f"Not enough dates ({len(all_dates)}) for train_window={train_window_days} "
            f"+ gap={gap_days}"
        )

    folds: list[Fold] = []
    i = 0
    fold_idx = 0

    while True:
        train_end_idx = train_window_days - 1 + i
        if train_end_idx >= len(all_dates):
            break

        test_start_idx = train_end_idx + gap_days + 1
        if test_start_idx >= len(all_dates):
            break

        test_end_idx = min(test_start_idx + retrain_freq_days - 1, len(all_dates) - 1)

        folds.append(
            Fold(
                index=fold_idx,
                train_start=all_dates[i],
                train_end=all_dates[train_end_idx],
                test_start=all_dates[test_start_idx],
                test_end=all_dates[test_end_idx],
            )
        )

        i += retrain_freq_days
        fold_idx += 1

    return folds


# ---------------------------------------------------------------------------
# IC computation
# ---------------------------------------------------------------------------


def compute_cross_sectional_ic(
    score_wide: pd.DataFrame,
    return_wide: pd.DataFrame,
    score_col: str = "score",
) -> pd.Series:
    """Compute per-date cross-sectional rank IC between scores and returns.

    Args:
        score_wide: Wide DataFrame with dates as index, instruments as columns.
        return_wide: Wide DataFrame with matching shape.
        score_col: Name for the resulting IC Series.

    Returns:
        Series of per-date IC values.
    """
    common_dates = score_wide.index.intersection(return_wide.index)
    common_cols = score_wide.columns.intersection(return_wide.columns)

    if len(common_dates) == 0 or len(common_cols) == 0:
        return pd.Series(dtype=float)

    s = score_wide.loc[common_dates, common_cols]
    r = return_wide.loc[common_dates, common_cols]

    ic_values = {}
    for dt in common_dates:
        s_cs = s.loc[dt].dropna()
        r_cs = r.loc[dt].dropna()
        common = s_cs.index.intersection(r_cs.index)
        if len(common) < 10:
            continue
        try:
            ic = s_cs[common].rank().corr(r_cs[common].rank())
            ic_values[dt] = ic
        except Exception:
            continue

    return pd.Series(ic_values, name=score_col)


# ---------------------------------------------------------------------------
# RollingBacktestComponent
# ---------------------------------------------------------------------------


@dataclass
class RollingFoldResult:
    """Per-fold results."""

    fold: Fold
    ic_series: pd.Series
    weights: pd.DataFrame | None = None
    n_factors: int = 0
    error: str | None = None


class RollingBacktestComponent(ComponentBase):
    """Fold-based rolling backtest Component.

    Generates train/test folds, computes per-fold IC and portfolio weights,
    then runs daily backtest on the concatenated weights.

    Required context panels:
        - ``factor_panel``: MultiIndex (date, instrument) factor values.
        - ``returns_panel``: MultiIndex (date, instrument) with future_return_1d.

    Optional context panels:
        - ``score_fn``: A callable (Context, Fold) -> pd.Series of scores.
          If not provided, uses a simple mean across available factors.

    Produces panels:
        - ``rolling_weights``: Concatenated fold weights.
        - ``rolling_performance``: Daily backtest performance.
        - ``rolling_ic_series``: Concatenated per-date IC values.
        - ``rolling_fold_metrics``: Per-fold summary metrics.
    """

    meta = ComponentMeta(
        name="rolling_backtest",
        category="backtesting",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="Fold-based rolling walk-forward backtest",
    )

    def __init__(
        self,
        train_window_days: int = 504,
        gap_days: int = 21,
        retrain_freq_days: int = 21,
        top_k: int = 50,
        transaction_cost_bps: float = 3.0,
        execution_lag_days: int = 1,
        score_fn: Callable | None = None,
    ):
        self.train_window_days = train_window_days
        self.gap_days = gap_days
        self.retrain_freq_days = retrain_freq_days
        self.top_k = top_k
        self.transaction_cost_bps = transaction_cost_bps
        self.execution_lag_days = execution_lag_days
        self.score_fn = score_fn

    def _default_score(
        self, factor_panel: pd.DataFrame, fold: Fold
    ) -> pd.Series:
        """Default scoring: simple mean across available factors."""
        train_mask = (
            factor_panel.index.get_level_values(0) >= fold.train_start
        ) & (factor_panel.index.get_level_values(0) <= fold.train_end)
        train_fp = factor_panel.loc[train_mask]

        numeric_cols = train_fp.select_dtypes(include=[np.number]).columns
        exclude = {"future_return_1d", "close", "volume", "market_cap", "is_suspended"}
        factor_cols = [c for c in numeric_cols if c not in exclude]

        if not factor_cols:
            raise ValueError("No numeric factor columns found")

        returns_col = "future_return_1d"
        if returns_col not in train_fp.columns:
            raise ValueError(f"Panel missing {returns_col!r} column")

        train_rp = train_fp[returns_col]
        best_col = factor_cols[0]
        best_ic = -999.0

        for col in factor_cols:
            common = train_fp.index.intersection(train_rp.index)
            if len(common) < 20:
                continue
            f = train_fp.loc[common, col]
            r = train_rp.loc[common]
            ic = f.groupby(level=0).corr(r.groupby(level=0))
            ic_mean = ic.mean()
            if ic_mean > best_ic:
                best_ic = ic_mean
                best_col = col

        test_mask = (
            factor_panel.index.get_level_values(0) >= fold.test_start
        ) & (factor_panel.index.get_level_values(0) <= fold.test_end)
        test_fp = factor_panel.loc[test_mask]

        return test_fp.groupby(level=0)[best_col].rank(pct=True)

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel("factor_panel")
        rp = ctx.panel("returns_panel")

        all_dates = sorted(fp.index.get_level_values(0).unique())
        folds = generate_folds(
            all_dates,
            train_window_days=self.train_window_days,
            gap_days=self.gap_days,
            retrain_freq_days=self.retrain_freq_days,
        )

        if not folds:
            logger.warning("No folds generated — skipping rolling backtest")
            return pd.DataFrame()

        logger.info("Rolling backtest: %d folds generated", len(folds))

        score_fn = self.score_fn or (lambda ctx, fold: self._default_score(fp, fold))

        all_weights: list[pd.DataFrame] = []
        all_ic_series: list[pd.Series] = []
        fold_results: list[dict[str, Any]] = []

        for fold in folds:
            try:
                scores = score_fn(ctx, fold)
                if scores is None or len(scores) == 0:
                    continue

                # Simple long-only: top_k equally weighted
                top_stocks = scores.groupby(level=0).nlargest(self.top_k)
                top_stocks = top_stocks.reset_index(level=0, drop=True)

                weights = (
                    top_stocks.groupby(level=0)
                    .apply(lambda g: pd.Series(1.0 / len(g), index=g.index))
                    .to_frame(name="weight")
                    .reset_index()
                )
                weights.columns = ["instrument", "trade_date", "weight"]
                weights = weights[["trade_date", "instrument", "weight"]]
                all_weights.append(weights)

                # IC
                score_wide = scores.unstack(level=1)
                return_wide = rp["future_return_1d"].unstack(level=1)
                ic_series = compute_cross_sectional_ic(score_wide, return_wide)
                all_ic_series.append(ic_series)

                fold_results.append(
                    {
                        "fold": fold.index,
                        "test_start": str(fold.test_start.date()),
                        "test_end": str(fold.test_end.date()),
                        "n_test_days": len(ic_series),
                        "ic_mean": float(
                            ic_series.mean() if len(ic_series) > 0 else 0
                        ),
                        "ic_ir": float(
                            ic_series.mean() / ic_series.std()
                            if ic_series.std() > 0 and len(ic_series) > 0
                            else 0
                        ),
                    }
                )
            except Exception as e:
                logger.warning("Fold %d failed: %s", fold.index, e)
                continue

        if not all_weights:
            logger.warning("No valid folds — returning empty")
            return pd.DataFrame()

        weights = pd.concat(all_weights, ignore_index=True)
        all_ic = pd.concat(all_ic_series) if all_ic_series else pd.Series(dtype=float)

        performance = run_daily_backtest(
            weights=weights,
            market=rp.reset_index(),
            transaction_cost_bps=self.transaction_cost_bps,
            execution_lag_days=self.execution_lag_days,
        )

        # Store results in ctx panels
        metrics = {}
        if len(performance) > 0 and "net_return" in performance.columns:
            returns_series = performance.set_index("trade_date")["net_return"]
            metrics = compute_all_metrics(returns_series)

        # Build result DataFrame
        result = pd.DataFrame(
            {
                "n_folds": len(fold_results),
                "n_valid_folds": len(all_weights),
                "overall_ic_mean": float(all_ic.mean() if len(all_ic) > 0 else 0),
                "overall_ic_ir": float(
                    all_ic.mean() / all_ic.std()
                    if all_ic.std() > 0 and len(all_ic) > 0
                    else 0
                ),
                "ann_return": metrics.get("ann_return", 0),
                "sharpe": metrics.get("sharpe", 0),
                "max_drawdown": metrics.get("max_drawdown", 0),
                "avg_turnover": float(
                    performance["turnover"].mean()
                    if "turnover" in performance.columns
                    else 0
                ),
            },
            index=[0],
        )
        result.attrs["weights"] = weights
        result.attrs["performance"] = performance
        result.attrs["ic_series"] = all_ic
        result.attrs["fold_results"] = fold_results

        return result

    def run_with_context(
        self, ctx: Context
    ) -> tuple[Context, pd.DataFrame]:
        """Convenience: run and store panels back into Context."""
        result = self(ctx)
        new_ctx = ctx
        new_ctx = new_ctx.with_panel("rolling_weights", result.attrs.pop("weights", pd.DataFrame()))
        new_ctx = new_ctx.with_panel(
            "rolling_performance", result.attrs.pop("performance", pd.DataFrame())
        )
        new_ctx = new_ctx.with_panel(
            "rolling_ic_series", result.attrs.pop("ic_series", pd.Series(dtype=float))
        )
        return new_ctx, result


__all__ = [
    "Fold",
    "RollingBacktestComponent",
    "RollingFoldResult",
    "compute_cross_sectional_ic",
    "generate_folds",
]
