from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from analysis_v2.backtesting.cost_model import DEFAULT_COSTS, TradingCosts
from analysis_v2.backtesting.strategy_runner import run_strategy_backtest
from analysis_v2.core.types import BacktestResult


@dataclass
class FactorStrategyConfig:
    top_k: int = 30
    rebalance: Literal["daily", "weekly", "monthly"] = "weekly"
    direction: Literal["long", "short", "long_short"] = "long"
    initial_capital: float = 1_000_000.0
    commission: float = DEFAULT_COSTS.commission
    slippage: float = DEFAULT_COSTS.slippage
    stamp_tax: float = DEFAULT_COSTS.stamp_tax
    max_single_weight: float = 0.1
    enforce_t_plus_1: bool = True
    min_names: int = 10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FactorStrategyBacktest:
    result: BacktestResult
    weights: pd.DataFrame
    turnover: pd.Series
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "result": self.result.to_dict(),
            "diagnostics": self.diagnostics,
        }


def run_factor_strategy_backtest(
    close_panel: pd.DataFrame,
    factor_panel: pd.DataFrame,
    *,
    config: FactorStrategyConfig | None = None,
    benchmark: pd.Series | None = None,
) -> FactorStrategyBacktest:
    """Build weights from a single factor, then execute via ``run_strategy_backtest``.

    This is a weight-construction convenience layer, not a second execution
    path: the actual return/cost/turnover math is shared with every other
    strategy via ``strategy_runner.run_strategy_backtest`` (ADR-0004).
    """
    cfg = config or FactorStrategyConfig()
    factor, close = _align(factor_panel, close_panel)
    if factor.empty or close.empty:
        return _empty_strategy_result(cfg, "empty input")

    raw_weights = _build_target_weights(factor, cfg)
    if cfg.enforce_t_plus_1:
        raw_weights = raw_weights.shift(1).fillna(0.0)
    weights = _apply_rebalance(raw_weights, cfg.rebalance)
    weights = weights.reindex(index=close.index, columns=close.columns).fillna(0.0)

    costs = TradingCosts(
        commission=cfg.commission,
        slippage=cfg.slippage,
        stamp_tax=cfg.stamp_tax,
        risk_free_rate=DEFAULT_COSTS.risk_free_rate,
    )
    bt = run_strategy_backtest(
        weights,
        close,
        costs=costs,
        initial_capital=cfg.initial_capital,
        enforce_t_plus_1=False,  # already applied above, before rebalancing
        benchmark=benchmark,
    )
    bt.result.run_config = cfg.to_dict()
    diagnostics = {
        **bt.diagnostics,
        "max_single_weight": float(weights.abs().max(axis=1).max())
        if not weights.empty
        else 0.0,
    }
    return FactorStrategyBacktest(
        result=bt.result,
        weights=bt.weights,
        turnover=bt.turnover,
        diagnostics=diagnostics,
    )


def _align(
    factor_panel: pd.DataFrame, close_panel: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    factor = factor_panel.copy()
    close = close_panel.copy()
    factor.index = pd.to_datetime(factor.index)
    close.index = pd.to_datetime(close.index)
    idx = factor.index.intersection(close.index).sort_values()
    cols = factor.columns.intersection(close.columns)
    return factor.loc[idx, cols].sort_index(), close.loc[idx, cols].sort_index()


def _build_target_weights(
    factor: pd.DataFrame, cfg: FactorStrategyConfig
) -> pd.DataFrame:
    weights = pd.DataFrame(0.0, index=factor.index, columns=factor.columns)
    for date, row in factor.iterrows():
        valid = row.dropna()
        if len(valid) < cfg.min_names:
            continue
        k = min(cfg.top_k, len(valid))
        if cfg.direction == "long":
            selected = valid.nlargest(k).index
            weights.loc[date, selected] = min(1.0 / k, cfg.max_single_weight)
        elif cfg.direction == "short":
            selected = valid.nsmallest(k).index
            weights.loc[date, selected] = -min(1.0 / k, cfg.max_single_weight)
        else:
            side_k = max(1, k // 2)
            longs = valid.nlargest(side_k).index
            shorts = valid.nsmallest(side_k).index
            weights.loc[date, longs] = min(0.5 / side_k, cfg.max_single_weight)
            weights.loc[date, shorts] = -min(0.5 / side_k, cfg.max_single_weight)
        gross = weights.loc[date].abs().sum()
        if gross > 1.0:
            weights.loc[date] = weights.loc[date] / gross
    return weights


def _apply_rebalance(weights: pd.DataFrame, rebalance: str) -> pd.DataFrame:
    if rebalance == "daily":
        return weights
    idx = weights.index
    if rebalance == "weekly":
        mask = pd.Series(idx.weekday == 4, index=idx)
        if not mask.any():
            mask = pd.Series(
                idx.to_series()
                .dt.isocalendar()
                .week.ne(idx.to_series().dt.isocalendar().week.shift(-1))
                .to_numpy(),
                index=idx,
            )
    elif rebalance == "monthly":
        mask = pd.Series(
            idx.to_series()
            .dt.to_period("M")
            .ne(idx.to_series().dt.to_period("M").shift(-1))
            .to_numpy(),
            index=idx,
        )
    else:
        mask = pd.Series(data=True, index=idx)
    return weights.where(mask, np.nan).ffill().fillna(0.0)


def _empty_strategy_result(
    cfg: FactorStrategyConfig, reason: str
) -> FactorStrategyBacktest:
    result = BacktestResult(
        total_return=0.0,
        annual_return=0.0,
        sharpe_ratio=0.0,
        max_drawdown=0.0,
        win_rate=0.0,
        equity_curve=[],
        run_config=cfg.to_dict() | {"empty_reason": reason},
    )
    return FactorStrategyBacktest(
        result=result,
        weights=pd.DataFrame(),
        turnover=pd.Series(dtype=float),
        diagnostics={"empty_reason": reason},
    )
