"""稳定性验证：按月/季度滚动窗口统计，检验策略稳健性。"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from analysis_v2.ml.platform.evaluators.metrics_daily import (
    compute_annualized_return,
    compute_max_drawdown,
    compute_sharpe,
    compute_sortino,
    compute_win_rate,
)

logger = logging.getLogger(__name__)


def rolling_metrics(
    returns: pd.Series,
    window: str = "QE",  # "ME" = 月, "QE" = 季度, "YE" = 年
    freq: int = 252,
) -> pd.DataFrame:
    """按滚动窗口计算评估指标。

    参数
    ----
    returns : pd.Series
        以 trade_date 为索引的日收益率序列。
    window : str
        滚动窗口频率："ME"（月）、"QE"（季度）、"YE"（年）。
    freq : int
        年化频率，默认 252。

    返回
    ----
    pd.DataFrame
        含 period / ann_return / sharpe / sortino / max_drawdown / win_rate 的滚动指标。
    """
    if not isinstance(returns.index, pd.DatetimeIndex):
        try:
            returns.index = pd.to_datetime(returns.index)
        except Exception:
            logger.warning("rolling_metrics: 无法解析日期索引")
            return pd.DataFrame()

    results = []
    for period, group in returns.resample(window):
        if len(group) < 5:
            continue
        results.append(
            {
                "period": period,
                "n_days": len(group),
                "ann_return": compute_annualized_return(group, freq),
                "sharpe": compute_sharpe(group, freq=freq),
                "sortino": compute_sortino(group, freq=freq),
                "max_drawdown": compute_max_drawdown(group),
                "win_rate": compute_win_rate(group),
                "total_return": float((1 + group).prod() - 1),
            }
        )

    return pd.DataFrame(results)


def compute_stability_score(rolling_df: pd.DataFrame) -> dict[str, Any]:
    """计算稳定性评分（参考 v2 稳定性评分逻辑）。

    评分维度：
    - 正收益期比例（consistency）
    - Sharpe 均值
    - Sharpe 标准差（越小越稳定）
    - 最大回撤均值
    - 最差期表现

    返回
    ----
    dict
        稳定性评分和各维度指标。
    """
    if rolling_df.empty:
        return {"stability_score": 0.0, "error": "无滚动数据"}

    ann_returns = rolling_df["ann_return"].dropna()
    sharpes = rolling_df["sharpe"].dropna()
    max_dds = rolling_df["max_drawdown"].dropna()

    consistency = float((ann_returns > 0).mean())
    mean_sharpe = float(sharpes.mean()) if len(sharpes) > 0 else 0.0
    std_sharpe = float(sharpes.std()) if len(sharpes) > 1 else 0.0
    mean_max_dd = float(max_dds.mean()) if len(max_dds) > 0 else 0.0
    worst_return = float(ann_returns.min()) if len(ann_returns) > 0 else 0.0

    # 综合评分（参考 v2 稳定性评分公式）
    stability_score = (
        consistency * 2.0
        + max(mean_sharpe, 0) * 1.0
        - std_sharpe * 0.5
        + max(mean_max_dd, -1) * 0.5  # max_dd 为负数
    )

    return {
        "stability_score": float(stability_score),
        "consistency": consistency,
        "mean_sharpe": mean_sharpe,
        "std_sharpe": std_sharpe,
        "mean_max_drawdown": mean_max_dd,
        "worst_period_return": worst_return,
        "n_periods": len(rolling_df),
        "n_positive_periods": int((ann_returns > 0).sum()),
    }


def year_by_year_analysis(
    returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    freq: int = 252,
) -> pd.DataFrame:
    """逐年分析：计算每年的评估指标。

    参数
    ----
    returns : pd.Series
        以 trade_date 为索引的日收益率序列。
    benchmark_returns : pd.Series | None
        基准日收益率序列。
    freq : int
        年化频率。

    返回
    ----
    pd.DataFrame
        含 year / ann_return / sharpe / max_drawdown / win_rate 的逐年指标。
    """
    if not isinstance(returns.index, pd.DatetimeIndex):
        try:
            returns.index = pd.to_datetime(returns.index)
        except Exception:
            return pd.DataFrame()

    results = []
    for year, group in returns.groupby(returns.index.year):
        row: dict[str, Any] = {
            "year": year,
            "n_days": len(group),
            "ann_return": compute_annualized_return(group, freq),
            "sharpe": compute_sharpe(group, freq=freq),
            "sortino": compute_sortino(group, freq=freq),
            "max_drawdown": compute_max_drawdown(group),
            "win_rate": compute_win_rate(group),
            "total_return": float((1 + group).prod() - 1),
        }
        if benchmark_returns is not None:
            bench_year = benchmark_returns[benchmark_returns.index.year == year]
            if len(bench_year) > 0:
                row["benchmark_return"] = compute_annualized_return(bench_year, freq)
                row["excess_return"] = row["ann_return"] - row["benchmark_return"]
        results.append(row)

    return pd.DataFrame(results)
