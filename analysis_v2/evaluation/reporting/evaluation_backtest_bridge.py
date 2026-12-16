"""
IC预测收益 vs 回测实际收益 对比分析

核心问题:
- evaluation 说这个因子 IC=0.05, IR=0.8 → 因子"好"
- 回测实际跑出来收益多少？
- IC 的预测能力在实盘中兑现了多少？
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.core.types import BacktestResult

    from ..unified_types import EvaluationResult

logger = logging.getLogger(__name__)


@dataclass
class ICvsBacktestComparison:
    """
    IC预测 vs 回测实现对比

    ic_predicted_return: 基于 IC 预测的年化超额收益
    backtest_realized_return: 回测实际年化超额收益
    realization_rate: 兑现率 = realized / predicted (越小说明 IC 越虚高)
    spread_vs_backtest: 分组收益 vs 实际组合收益对比表
    """

    factor_name: str
    ic_predicted_return: float
    backtest_realized_return: float
    realization_rate: float
    ic_mean: float = 0.0
    ic_ir: float = 0.0
    backtest_sharpe: float = 0.0
    annualized_spread: float = 0.0
    spread_vs_backtest: pd.DataFrame | None = None
    details: dict[str, float] | None = None


def compute_predicted_return_from_ic(
    ic_mean: float,
    ic_std: float,
    annual_scaling: int = 252,
) -> float:
    """
    从 IC 统计量预测年化超额收益。

    使用简化公式: predicted_return = IC_IR * IC_std * sqrt(annual_scaling)
    即: IC_mean * sqrt(annual_scaling)

    这基于: 信息系数(IC)的期望收益 ≈ IC_mean, 年化后乘以 sqrt(annual_scaling)
    """
    if ic_std <= 0 or ic_mean == 0:
        return 0.0
    ic_ir = ic_mean / ic_std
    predicted = ic_ir * ic_std * np.sqrt(annual_scaling)
    return float(predicted)


def compare_ic_vs_backtest(
    evaluation_result: EvaluationResult,
    backtest_result: BacktestResult,
) -> ICvsBacktestComparison:
    """
    对比因子IC预测收益 vs 回测实际收益。

    Args:
        evaluation_result: 因子评估结果 (含 IC、分组收益等)
        backtest_result: 回测结果 (含实现收益、Sharpe 等)

    Returns:
        ICvsBacktestComparison
    """
    factor_name = evaluation_result.factor_name or backtest_result.run_config.get(
        "factor_name", ""
    )

    # 从 evaluation 提取 IC 数据
    if evaluation_result.quality_gate is not None:
        ic = evaluation_result.quality_gate.ic_analysis
        grp = evaluation_result.quality_gate.group_analysis
        ic_mean = ic.ic_mean
        ic_std = ic.ic_std
        ic_ir = ic.ic_ir
        annualized_spread = grp.annualized_spread
    else:
        ic_mean = 0.0
        ic_std = 1.0
        ic_ir = 0.0
        annualized_spread = 0.0

    # IC 预测年化收益
    ic_predicted = compute_predicted_return_from_ic(ic_mean, ic_std)

    # 从回测提取实际收益
    backtest_realized = (
        backtest_result.annual_return - backtest_result.benchmark_returns[-1]
        if backtest_result.benchmark_returns
        else backtest_result.annual_return
    )

    # 如果基准收益序列是累计的，取年化
    if hasattr(backtest_result, "benchmark") and backtest_result.benchmark is not None:
        pass

    backtest_sharpe = backtest_result.sharpe_ratio

    # 兑现率
    eps = 1e-6

    if abs(ic_predicted) > eps:
        realization_rate = backtest_realized / ic_predicted
    else:
        realization_rate = 0.0

    # 分组收益 vs 实际组合收益对比
    spread_vs_backtest = None
    with contextlib.suppress(Exception):
        spread_vs_backtest = pd.DataFrame(
            {
                "metric": [
                    "IC_predicted_return",
                    "Backtest_realized",
                    "IC_IR",
                    "Backtest_Sharpe",
                    "Annualized_spread",
                    "Realization_rate",
                ],
                "value": [
                    round(ic_predicted, 6),
                    round(backtest_realized, 6),
                    round(ic_ir, 4),
                    round(backtest_sharpe, 4),
                    round(annualized_spread, 6),
                    round(realization_rate, 4),
                ],
            }
        )

    return ICvsBacktestComparison(
        factor_name=factor_name,
        ic_predicted_return=round(ic_predicted, 6),
        backtest_realized_return=round(backtest_realized, 6),
        realization_rate=round(realization_rate, 4),
        ic_mean=round(ic_mean, 4),
        ic_ir=round(ic_ir, 4),
        backtest_sharpe=round(backtest_sharpe, 4),
        annualized_spread=round(annualized_spread, 6),
        spread_vs_backtest=spread_vs_backtest,
    )


def batch_compare(
    eval_results: dict[str, EvaluationResult],
    backtest_results: dict[str, BacktestResult],
) -> pd.DataFrame:
    """
    批量对比多个因子的 IC 预测 vs 回测实现。

    Returns:
        pd.DataFrame: 按兑现率排序的对比表
    """
    comparisons = []
    for name in eval_results:
        eval_r = eval_results.get(name)
        bt_r = backtest_results.get(name)
        if eval_r is None or bt_r is None:
            continue
        comp = compare_ic_vs_backtest(eval_r, bt_r)
        comparisons.append(
            {
                "factor_name": comp.factor_name,
                "ic_predicted_return": comp.ic_predicted_return,
                "backtest_realized": comp.backtest_realized_return,
                "realization_rate": comp.realization_rate,
                "ic_mean": comp.ic_mean,
                "ic_ir": comp.ic_ir,
                "backtest_sharpe": comp.backtest_sharpe,
                "annualized_spread": comp.annualized_spread,
            }
        )

    if not comparisons:
        return pd.DataFrame(
            columns=[
                "factor_name",
                "ic_predicted_return",
                "backtest_realized",
                "realization_rate",
                "ic_mean",
                "ic_ir",
                "backtest_sharpe",
                "annualized_spread",
            ]
        )

    df = pd.DataFrame(comparisons)
    df = df.sort_values("realization_rate", ascending=False).reset_index(drop=True)
    df.index = df.index + 1
    df.index.name = "rank"
    return df


def compute_alpha_realization(
    evaluation_result: EvaluationResult,
    backtest_result: BacktestResult,
) -> dict[str, float]:
    """
    Alpha 兑现率分析。

    对比:
    - IC 预测的 alpha (基于信息系数)
    - 回测实现的 alpha (基准调整后的超额收益)
    - 分组收益的 spread (多空)
    - 兑现率 = 实际 alpha / 预测 alpha
    """
    eps = 1e-6

    comp = compare_ic_vs_backtest(evaluation_result, backtest_result)
    alpha_realized = backtest_result.alpha if hasattr(backtest_result, "alpha") else 0.0

    return {
        "alpha_realized": alpha_realized,
        "alpha_predicted_from_ic": comp.ic_predicted_return,
        "alpha_realization_rate": (
            alpha_realized / comp.ic_predicted_return
            if abs(comp.ic_predicted_return) > eps
            else 0.0
        ),
        "ic_realization_rate": comp.realization_rate,
        "ic_mean": comp.ic_mean,
        "ic_ir": comp.ic_ir,
    }


def compare_predictive_vs_portfolio(
    factor_name: str,
    eval_result: object,
    portfolio_summary: pd.DataFrame,
    *,
    long_group: int | None = None,
) -> dict[str, object]:
    """Side-by-side predictive power vs realized portfolio return (factor-evaluation v1.0).

    Follows ``factor-evaluation/docs/migration.md`` §4.1: displays predictive IC/spread
    metrics alongside realized portfolio CAGR/Sharpe/drawdown/cost drag without
    extrapolating expected return from ``IC * sqrt(252)``.
    """
    summary = eval_result.summary  # type: ignore[attr-defined]
    params = eval_result.parameters  # type: ignore[attr-defined]
    target_g = long_group if long_group is not None else int(params.groups)
    row = portfolio_summary.loc[target_g]

    return {
        "factor_name": factor_name,
        "long_group": target_g,
        "predictive": {
            "ic_mean": float(summary.ic_mean),
            "ic_std": float(summary.ic_std),
            "true_ir": float(summary.ic_ir),
            "nw_t": float(summary.nw_t),
            "nw_p": float(summary.nw_p),
            "spread_mean": float(summary.spread_mean),
            "ic_reason": summary.ic_reason,
            "spread_reason": summary.spread_reason,
        },
        "portfolio": {
            "total_return": float(row["total_return"]),
            "cagr": float(row["cagr"]),
            "sharpe": float(row["sharpe"]),
            "max_drawdown": float(row["max_drawdown"]),
            "traded_ratio_sum": float(row["traded_ratio_sum"]),
            "fee_sum": float(row["fee_sum"]),
            "cost_drag": float(row["cost_drag"]),
            "relative_total_return": float(row["relative_total_return"]),
            "information_ratio": float(row["information_ratio"]),
            "path_reason": row["path_reason"],
        },
    }
