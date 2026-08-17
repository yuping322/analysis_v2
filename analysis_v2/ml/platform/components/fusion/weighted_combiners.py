"""Point-in-time IC/IR weighted factor combiners.

These components are retained for legacy platform pipelines.  Weight
estimation is deliberately causal: returns observed on date ``t`` can only
affect weights used on dates strictly after ``t``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.core.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)
from analysis_v2.evaluation.statistics import FactorEval

logger = logging.getLogger(__name__)


def _compute_ic_series_per_factor(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    method: str = "rank",
) -> pd.DataFrame:
    """Return daily cross-sectional IC as ``date × factor``."""
    evaluator = FactorEval()
    if isinstance(factor_panel.index, pd.MultiIndex):
        series: dict[str, pd.Series] = {}
        for col in factor_panel.columns:
            wide = factor_panel[col].unstack(level=1)
            series[col] = evaluator.ic(
                wide, returns_panel, method=method, min_stocks=10
            )
        return pd.DataFrame(series).sort_index()

    # A wide date×symbol panel represents one factor.  Keep its name so this
    # helper remains compatible with old callers.
    name = str(factor_panel.columns.name or "factor")
    return evaluator.ic(
        factor_panel, returns_panel, method=method, min_stocks=10
    ).to_frame(name)


def _causal_weights(
    ic_df: pd.DataFrame,
    date: object,
    *,
    window: int | None = None,
    min_periods: int = 1,
    use_ir: bool = False,
) -> pd.Series:
    """Estimate weights using only IC observations strictly before ``date``."""
    history = ic_df.loc[ic_df.index < date]
    if window is not None:
        history = history.tail(window)
    if len(history) < min_periods:
        return pd.Series(dtype=float)

    values = history.mean(axis=0, skipna=True)
    if use_ir:
        values = values / history.std(axis=0, skipna=True).replace(0, np.nan)
    values = values.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    values = values.clip(-5.0 if use_ir else -1.0, 5.0 if use_ir else 1.0)
    total_abs = float(values.abs().sum())
    if total_abs == 0:
        return pd.Series(1.0 / len(values), index=values.index)
    return values / total_abs


def _compose_by_date(
    factor_panel: pd.DataFrame,
    factor_cols: list[str],
    ic_df: pd.DataFrame,
    *,
    window: int | None = None,
    min_periods: int = 1,
    use_ir: bool = False,
    output_name: str = "alpha",
) -> pd.DataFrame:
    """Compose a factor panel with point-in-time weights."""
    if isinstance(factor_panel.index, pd.MultiIndex):
        values = pd.Series(0.0, index=factor_panel.index, name=output_name)
        dates = factor_panel.index.get_level_values(0).unique()
        for date in dates:
            weights = _causal_weights(
                ic_df,
                date,
                window=window,
                min_periods=min_periods,
                use_ir=use_ir,
            )
            if weights.empty:
                continue
            row = factor_panel.loc[date, factor_cols]
            values.loc[date] = row.mul(weights.reindex(factor_cols), axis=1).sum(
                axis=1, skipna=True
            )
        return values.to_frame()

    values = pd.Series(0.0, index=factor_panel.index, name=output_name)
    for date in factor_panel.index:
        weights = _causal_weights(
            ic_df,
            date,
            window=window,
            min_periods=min_periods,
            use_ir=use_ir,
        )
        if weights.empty:
            continue
        row = factor_panel.loc[date, factor_cols]
        values.loc[date] = row.mul(weights.reindex(factor_cols), fill_value=0.0).sum()
    return values.to_frame()


def _factor_cols(frame: pd.DataFrame, requested: list[str] | None) -> list[str]:
    if requested:
        return requested
    return [
        str(col)
        for col in frame.columns
        if col not in {"date", "symbol", "stock_id", "trade_date"}
    ]


def _returns_from_context(ctx: Context) -> pd.DataFrame:
    try:
        return ctx.panel("returns_panel")
    except KeyError:
        close = ctx.panel("close_panel")
        return close.shift(-1) / close - 1


class ICWeightedCombiner(ComponentBase):
    """Expanding IC weighted combination with causal information boundaries."""

    meta = ComponentMeta(
        name="ic_weighted_combiner",
        category="fusion.combine",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="因果 expanding IC 加权因子组合",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        output_name: str = "alpha",
        clip_ic: float = 0.05,
    ):
        self.factor_cols = factor_cols
        self.output_name = output_name
        self.clip_ic = clip_ic

    def __call__(self, ctx: Context) -> pd.DataFrame:
        factor_panel = ctx.panel("factor_panel")
        factor_cols = _factor_cols(factor_panel, self.factor_cols)
        ic_df = _compute_ic_series_per_factor(
            factor_panel[factor_cols], _returns_from_context(ctx)
        )
        if ic_df.empty:
            logger.warning("ICWeightedCombiner: IC computation returned empty")
            return pd.DataFrame(
                0.0, index=factor_panel.index, columns=[self.output_name]
            )
        return _compose_by_date(
            factor_panel, factor_cols, ic_df, output_name=self.output_name
        )


class IRWeightedCombiner(ComponentBase):
    """Causal expanding IC/IC-standard-deviation weighted combination."""

    meta = ComponentMeta(
        name="ir_weighted_combiner",
        category="fusion.combine",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="因果 expanding IC/IC 标准差加权因子组合",
    )

    def __init__(
        self, factor_cols: list[str] | None = None, output_name: str = "alpha"
    ):
        self.factor_cols = factor_cols
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        factor_panel = ctx.panel("factor_panel")
        factor_cols = _factor_cols(factor_panel, self.factor_cols)
        ic_df = _compute_ic_series_per_factor(
            factor_panel[factor_cols], _returns_from_context(ctx)
        )
        if ic_df.empty:
            return pd.DataFrame(
                0.0, index=factor_panel.index, columns=[self.output_name]
            )
        return _compose_by_date(
            factor_panel,
            factor_cols,
            ic_df,
            use_ir=True,
            output_name=self.output_name,
        )


class RollingICWeightedCombiner(ComponentBase):
    """Trailing-window IC weighted combination, excluding the current date."""

    meta = ComponentMeta(
        name="rolling_ic_weighted_combiner",
        category="fusion.combine",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="因果 trailing IC 加权因子组合",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        output_name: str = "alpha",
        window: int = 60,
        min_periods: int = 20,
    ):
        self.factor_cols = factor_cols
        self.output_name = output_name
        self.window = window
        self.min_periods = min_periods

    def __call__(self, ctx: Context) -> pd.DataFrame:
        factor_panel = ctx.panel("factor_panel")
        factor_cols = _factor_cols(factor_panel, self.factor_cols)
        ic_df = _compute_ic_series_per_factor(
            factor_panel[factor_cols], _returns_from_context(ctx)
        )
        if ic_df.empty:
            return pd.DataFrame(
                0.0, index=factor_panel.index, columns=[self.output_name]
            )
        return _compose_by_date(
            factor_panel,
            factor_cols,
            ic_df,
            window=self.window,
            min_periods=self.min_periods,
            output_name=self.output_name,
        )


__all__ = ["ICWeightedCombiner", "IRWeightedCombiner", "RollingICWeightedCombiner"]
