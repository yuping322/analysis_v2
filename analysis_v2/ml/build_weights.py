"""ScorePanel → Weights pipeline（ADR-0009 分数工厂最后一公里）。

把休眠的 rules/portfolio Component 串成一条真管线：

    ScorePanel → tradability gate → stop-loss exclusion
               → TopNEqualWeight optimizer → rebalance loop
               → validated Weights panel → export_weights

ml 侧建仓合法（ADR-0005 规则 4），但收益/成本/指标数学必须委托
``backtesting.strategy_runner.execute_weights``。本模块只产出目标权重，
不计算 PnL。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from analysis_v2.core.contracts import validate_score_panel, validate_weights
from analysis_v2.ml.contract import export_weights

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class BuildWeightsConfig:
    """Configuration for the ScorePanel → Weights pipeline."""

    n_stocks: int = 30
    max_single_weight: float = 0.05
    max_turnover: float = 0.30
    rebalance_freq: int = 5
    stop_loss_threshold: float | None = None
    name: str | None = None


@dataclass
class BuildWeightsResult:
    """Output of the build_weights pipeline."""

    weights: pd.DataFrame
    path: Path | None = None
    n_rebalance_dates: int = 0
    n_symbols: int = 0
    stats: dict[str, float] = field(default_factory=dict)


def _collect_symbols(
    score_panel: pd.DataFrame,
    tradable_mask: pd.DataFrame | None,
    close_panel: pd.DataFrame | None,
) -> pd.Index:
    symbols = score_panel.columns
    if tradable_mask is not None:
        symbols = symbols.union(tradable_mask.columns)
    if close_panel is not None:
        symbols = symbols.union(close_panel.columns)
    return symbols


def _get_tradable(
    date: pd.Timestamp,
    scores: pd.Series,
    all_symbols: pd.Index,
    tradable_mask: pd.DataFrame | None,
) -> pd.Series:
    if tradable_mask is not None and date in tradable_mask.index:
        return (
            tradable_mask.loc[date]
            .reindex(all_symbols, fill_value=0)
            .fillna(0)
            .astype(bool)
        )
    return scores.notna()


def _apply_stop_loss(  # noqa: PLR0913
    tradable: pd.Series,
    date: pd.Timestamp,
    all_symbols: pd.Index,
    close_panel: pd.DataFrame,
    entry_prices: dict[str, float],
    threshold: float,
) -> pd.Series:
    from analysis_v2.ml.platform.components.rules.stop_loss_rules import (  # noqa: PLC0415
        individual_stop_loss_mask,
    )

    current_prices = close_panel.loc[date].reindex(all_symbols)
    stopped = individual_stop_loss_mask(entry_prices, current_prices, threshold)
    n_stopped = stopped.sum()
    if n_stopped > 0:
        logger.info(
            "build_weights [%s]: %d stocks stopped out",
            date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else date,
            n_stopped,
        )
    return tradable & ~stopped


def _update_entry_prices(
    weights: pd.Series,
    date: pd.Timestamp,
    all_symbols: pd.Index,
    close_panel: pd.DataFrame,
) -> dict[str, float]:
    current_prices = close_panel.loc[date].reindex(all_symbols)
    held = weights[weights > 1e-8].index
    entries: dict[str, float] = {}
    for sym in held:
        price = current_prices.get(sym)
        if price is not None and not pd.isna(price) and price > 0:
            entries[sym] = float(price)
    return entries


def build_weights(  # noqa: PLR0913
    score_panel: pd.DataFrame,
    *,
    tradable_mask: pd.DataFrame | None = None,
    close_panel: pd.DataFrame | None = None,
    n_stocks: int = 30,
    max_single_weight: float = 0.05,
    max_turnover: float = 0.30,
    rebalance_freq: int = 5,
    stop_loss_threshold: float | None = None,
    name: str | None = None,
) -> BuildWeightsResult:
    """ScorePanel → gated portfolio construction → Weights panel.

    Parameters
    ----------
    score_panel
        date x symbol wide DataFrame of model scores (validated ScorePanel).
    tradable_mask
        date x symbol boolean wide DataFrame. ``True`` = tradable.
        If ``None``, all stocks with non-NaN scores are tradable.
    close_panel
        date x symbol close prices. Required when ``stop_loss_threshold``
        is set — used to detect entry-price drawdowns.
    n_stocks
        Target number of stocks in portfolio.
    max_single_weight
        Per-stock weight cap (default 5%).
    max_turnover
        Maximum one-way turnover per rebalance (default 30%).
    rebalance_freq
        Rebalance every N trading days (default 5 = weekly).
    stop_loss_threshold
        If set (e.g. -0.15), stocks whose price dropped more than this
        fraction from their entry price are excluded from the tradable
        universe on the next rebalance.
    name
        If set, auto-export to ``data_cache/ml_data/weights/<name>.parquet``.

    Returns
    -------
    BuildWeightsResult
        Contains the validated Weights panel and metadata.
    """
    from analysis_v2.ml.platform.components.portfolio.optimizer import (  # noqa: PLC0415
        TopNEqualWeightOptimizer,
    )

    score_panel = validate_score_panel(score_panel)

    if stop_loss_threshold is not None and close_panel is None:
        msg = "close_panel is required when stop_loss_threshold is set."
        raise ValueError(msg)

    optimizer = TopNEqualWeightOptimizer(
        n_stocks=n_stocks,
        max_single_weight=max_single_weight,
        max_turnover=max_turnover,
    )

    rebalance_dates = score_panel.index[::rebalance_freq]
    all_symbols = _collect_symbols(score_panel, tradable_mask, close_panel)

    weights_rows = _run_rebalance_loop(
        score_panel,
        optimizer,
        rebalance_dates,
        all_symbols,
        tradable_mask,
        close_panel,
        stop_loss_threshold,
    )

    weights_panel = _assemble_panel(weights_rows, all_symbols)
    return _finalize(weights_panel, rebalance_dates, all_symbols, rebalance_freq, name)


def _run_rebalance_loop(  # noqa: PLR0913
    score_panel: pd.DataFrame,
    optimizer: object,
    rebalance_dates: pd.DatetimeIndex,
    all_symbols: pd.Index,
    tradable_mask: pd.DataFrame | None,
    close_panel: pd.DataFrame | None,
    stop_loss_threshold: float | None,
) -> list[pd.Series]:
    prev_weights: pd.Series | None = None
    entry_prices: dict[str, float] = {}
    rows: list[pd.Series] = []

    for date in rebalance_dates:
        scores = score_panel.loc[date].reindex(all_symbols)
        tradable = _get_tradable(date, scores, all_symbols, tradable_mask)

        if (
            stop_loss_threshold is not None
            and close_panel is not None
            and date in close_panel.index
            and entry_prices
        ):
            tradable = _apply_stop_loss(
                tradable,
                date,
                all_symbols,
                close_panel,
                entry_prices,
                stop_loss_threshold,
            )

        w = optimizer.optimize(scores.fillna(-np.inf), tradable, prev_weights)
        w.name = date
        rows.append(w)
        prev_weights = w

        if close_panel is not None and date in close_panel.index:
            entry_prices = _update_entry_prices(w, date, all_symbols, close_panel)

    return rows


def _assemble_panel(
    weights_rows: list[pd.Series],
    all_symbols: pd.Index,
) -> pd.DataFrame:
    if not weights_rows:
        return pd.DataFrame(
            index=pd.DatetimeIndex([], name="date"),
            columns=all_symbols,
            dtype=float,
        )
    panel = pd.DataFrame(weights_rows).fillna(0.0)
    panel.index = pd.DatetimeIndex(panel.index)
    return validate_weights(panel)


def _finalize(
    weights_panel: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    all_symbols: pd.Index,
    rebalance_freq: int,
    name: str | None,
) -> BuildWeightsResult:
    avg_held = (
        (weights_panel > 1e-8).sum(axis=1).mean() if not weights_panel.empty else 0
    )
    avg_concentration = (
        weights_panel.max(axis=1).mean() if not weights_panel.empty else 0
    )

    result = BuildWeightsResult(
        weights=weights_panel,
        n_rebalance_dates=len(rebalance_dates),
        n_symbols=len(all_symbols),
        stats={
            "avg_stocks_held": float(avg_held),
            "avg_max_weight": float(avg_concentration),
            "rebalance_freq": rebalance_freq,
        },
    )

    if name:
        result.path = export_weights(weights_panel, name)
        logger.info("build_weights: exported to %s", result.path)

    return result


def build_weights_from_file(  # noqa: PLR0913
    score_name: str,
    *,
    tradable_mask: pd.DataFrame | None = None,
    close_panel: pd.DataFrame | None = None,
    n_stocks: int = 30,
    max_single_weight: float = 0.05,
    max_turnover: float = 0.30,
    rebalance_freq: int = 5,
    stop_loss_threshold: float | None = None,
    out_name: str | None = None,
) -> BuildWeightsResult:
    """Convenience: load a saved ScorePanel by name and build weights."""
    from analysis_v2.ml.contract import load_score_panel  # noqa: PLC0415

    score_panel = load_score_panel(score_name)
    return build_weights(
        score_panel,
        tradable_mask=tradable_mask,
        close_panel=close_panel,
        n_stocks=n_stocks,
        max_single_weight=max_single_weight,
        max_turnover=max_turnover,
        rebalance_freq=rebalance_freq,
        stop_loss_threshold=stop_loss_threshold,
        name=out_name or score_name,
    )


__all__ = [
    "BuildWeightsConfig",
    "BuildWeightsResult",
    "build_weights",
    "build_weights_from_file",
]
