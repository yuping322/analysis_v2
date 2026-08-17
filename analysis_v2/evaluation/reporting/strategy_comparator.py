"""
多策略并发比较与统计检验模块

支持多策略同期收益对比、成对 t 检验、综合排名与关联分析
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from analysis_v2.core.types import BacktestResult

logger = logging.getLogger(__name__)


@dataclass
class StrategyResult:
    name: str
    daily_returns: pd.Series
    metrics: dict[str, float]
    equity_curve: pd.Series


@dataclass
class ComparisonResult:
    strategies: list[StrategyResult]
    best_by_metric: dict[str, str]
    pairwise_t_tests: dict[tuple[str, str], dict]
    ranking: list[tuple[str, float]]
    correlation_matrix: pd.DataFrame


def _compute_sortino(returns: pd.Series, rf: float = 0.0) -> float:
    valid = returns.dropna()
    if len(valid) < 2:
        return 0.0
    excess = valid - rf / 252
    downside = excess[excess < 0]
    if len(downside) == 0:
        return 0.0
    ds = downside.std(ddof=0)
    if ds == 0:
        return 0.0
    return float(excess.mean() / ds * np.sqrt(252))


def compare_results(
    results: dict[str, BacktestResult],
    return_series: dict[str, pd.Series],
) -> ComparisonResult:
    strategies: list[StrategyResult] = []

    for name in results:
        bt = results[name]
        ret = return_series.get(name, pd.Series(dtype=float))

        equity_dates = bt.equity_dates or None
        equity = (
            pd.Series(bt.equity_curve, index=equity_dates)
            if bt.equity_curve
            else pd.Series(dtype=float)
        )

        sortino = _compute_sortino(ret)
        metrics = {
            "sharpe": bt.sharpe_ratio,
            "calmar": bt.calmar_ratio,
            "sortino": sortino,
            "max_dd": bt.max_drawdown,
            "win_rate": bt.win_rate,
            "total_return": bt.total_return,
            "volatility": bt.volatility,
        }

        strategies.append(
            StrategyResult(
                name=name,
                daily_returns=ret,
                metrics=metrics,
                equity_curve=equity,
            )
        )

    # Pairwise t-tests
    pairwise_t_tests: dict[tuple[str, str], dict] = {}
    for i in range(len(strategies)):
        for j in range(i + 1, len(strategies)):
            s1, s2 = strategies[i], strategies[j]
            r1 = s1.daily_returns.dropna()
            r2 = s2.daily_returns.dropna()
            common = r1.index.intersection(r2.index)
            r1_c = r1.loc[common]
            r2_c = r2.loc[common]
            if len(common) < 3:
                pairwise_t_tests[(s1.name, s2.name)] = {
                    "t_stat": 0.0,
                    "p_value": 1.0,
                    "mean_diff": 0.0,
                }
                continue
            t_stat, p_value = stats.ttest_ind(r1_c.values, r2_c.values, equal_var=False)
            pairwise_t_tests[(s1.name, s2.name)] = {
                "t_stat": float(t_stat),
                "p_value": float(p_value),
                "mean_diff": float(r1_c.mean() - r2_c.mean()),
            }

    # Ranking
    metrics_keys = ["sharpe", "calmar", "total_return", "win_rate", "max_dd"]
    rank_df = pd.DataFrame(
        {s.name: {k: s.metrics.get(k, 0.0) for k in metrics_keys} for s in strategies},
    ).T

    # For max_dd lower is better (default ascending rank). For others, higher is better.
    rank_df["max_dd_rank"] = rank_df["max_dd"].rank(ascending=True)
    rank_df["sharpe_rank"] = rank_df["sharpe"].rank(ascending=False)
    rank_df["calmar_rank"] = rank_df["calmar"].rank(ascending=False)
    rank_df["total_return_rank"] = rank_df["total_return"].rank(ascending=False)
    rank_df["win_rate_rank"] = rank_df["win_rate"].rank(ascending=False)

    rank_df["composite"] = (
        0.3 * rank_df["sharpe_rank"]
        + 0.2 * rank_df["calmar_rank"]
        + 0.2 * rank_df["total_return_rank"]
        + 0.15 * rank_df["win_rate_rank"]
        + 0.15 * rank_df["max_dd_rank"]
    )

    ranking = rank_df["composite"].sort_values().items()
    ranking_list: list[tuple[str, float]] = [(name, score) for name, score in ranking]

    # Best by metric
    best_by_metric: dict[str, str] = {}
    for metric in [
        "sharpe",
        "calmar",
        "sortino",
        "max_dd",
        "win_rate",
        "total_return",
        "volatility",
    ]:
        if metric == "max_dd" or metric == "volatility":
            best = min(strategies, key=lambda s: s.metrics.get(metric, 0))
        else:
            best = max(strategies, key=lambda s: s.metrics.get(metric, 0))
        best_by_metric[metric] = best.name

    # Correlation matrix
    all_returns = pd.DataFrame({s.name: s.daily_returns for s in strategies})
    correlation_matrix = all_returns.corr(min_periods=1)

    return ComparisonResult(
        strategies=strategies,
        best_by_metric=best_by_metric,
        pairwise_t_tests=pairwise_t_tests,
        ranking=ranking_list,
        correlation_matrix=correlation_matrix,
    )


def run_comparison_report(comparison: ComparisonResult) -> str:
    lines: list[str] = []
    lines.append("# Strategy Comparison Report\n")

    # Performance summary
    lines.append("## Performance Summary\n")
    lines.append(
        "| Strategy | Sharpe | Calmar | Sortino | Max DD | Win Rate | Total Return | Volatility |"
    )
    lines.append(
        "|----------|--------|--------|---------|--------|----------|--------------|------------|"
    )
    for s in comparison.strategies:
        m = s.metrics
        lines.append(
            f"| {s.name} | {m.get('sharpe', 0):.3f} | {m.get('calmar', 0):.3f} | "
            f"{m.get('sortino', 0):.3f} | {m.get('max_dd', 0):.2%} | "
            f"{m.get('win_rate', 0):.2%} | {m.get('total_return', 0):.2%} | "
            f"{m.get('volatility', 0):.2%} |"
        )
    lines.append("")

    # Best by metric
    lines.append("## Best by Metric\n")
    lines.append("| Metric | Best Strategy |")
    lines.append("|--------|---------------|")
    for metric, best in comparison.best_by_metric.items():
        lines.append(f"| {metric} | {best} |")
    lines.append("")

    # Pairwise t-tests
    lines.append("## Pairwise T-Tests (Welch's t-test)\n")
    lines.append("| Pair | T-Stat | P-Value | Mean Diff | Significant (p<0.05) |")
    lines.append("|------|--------|---------|-----------|---------------------|")
    for pair, res in comparison.pairwise_t_tests.items():
        sig = "Yes" if res["p_value"] < 0.05 else "No"
        lines.append(
            f"| {pair[0]} vs {pair[1]} | {res['t_stat']:.4f} | "
            f"{res['p_value']:.4f} | {res['mean_diff']:.6f} | {sig} |"
        )
    lines.append("")

    # Ranking
    lines.append("## Overall Ranking\n")
    lines.append("| Rank | Strategy | Composite Score |")
    lines.append("|------|----------|-----------------|")
    for rank, (name, score) in enumerate(comparison.ranking, 1):
        lines.append(f"| {rank} | {name} | {score:.4f} |")
    lines.append("")

    # Correlation matrix as text heatmap
    lines.append("## Return Correlation Matrix\n")
    corr = comparison.correlation_matrix
    if not corr.empty:
        names = [s.name for s in comparison.strategies if s.name in corr.index]
        header = "| " + " | ".join(["", *names]) + " |"
        sep = "|" + "|".join(["---"] * (len(names) + 1)) + "|"
        lines.append(header)
        lines.append(sep)
        for s1 in names:
            cells = [s1]
            for s2 in names:
                v = corr.loc[s1, s2] if s1 in corr.index and s2 in corr.columns else 0.0
                cells.append(f"{v:.3f}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    return "\n".join(lines)
