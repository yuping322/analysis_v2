"""天级评估指标：年化收益、Sharpe、Sortino、最大回撤、Calmar、IC 等。

IC 计算委托给 evaluation/ic_core 统一实现。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import (
    cross_sectional_ic_long,
)
from analysis_v2.core.ic_core import (
    ic_summary as _ic_summary,
)

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


def compute_annualized_return(
    returns: pd.Series, freq: int = TRADING_DAYS_PER_YEAR
) -> float:
    """年化收益率。"""
    if len(returns) == 0:
        return 0.0
    cum = (1 + returns).prod()
    n = len(returns)
    return float(cum ** (freq / n) - 1)


def compute_annualized_vol(
    returns: pd.Series, freq: int = TRADING_DAYS_PER_YEAR
) -> float:
    """年化波动率。"""
    if len(returns) < 2:
        return 0.0
    return float(returns.std() * np.sqrt(freq))


def compute_sharpe(
    returns: pd.Series, risk_free: float = 0.0, freq: int = TRADING_DAYS_PER_YEAR
) -> float:
    """Sharpe 比率。"""
    ann_ret = compute_annualized_return(returns, freq)
    ann_vol = compute_annualized_vol(returns, freq)
    if ann_vol == 0:
        return 0.0
    return float((ann_ret - risk_free) / ann_vol)


def compute_sortino(
    returns: pd.Series, risk_free: float = 0.0, freq: int = TRADING_DAYS_PER_YEAR
) -> float:
    """Sortino 比率（仅用下行波动率）。"""
    ann_ret = compute_annualized_return(returns, freq)
    downside = returns[returns < risk_free / freq]
    if len(downside) < 2:
        return 0.0
    downside_vol = float(downside.std() * np.sqrt(freq))
    if downside_vol == 0:
        return 0.0
    return float((ann_ret - risk_free) / downside_vol)


def compute_max_drawdown(returns: pd.Series) -> float:
    """最大回撤（负数）。"""
    if len(returns) == 0:
        return 0.0
    cum = (1 + returns).cumprod()
    running_max = cum.expanding().max()
    drawdown = (cum - running_max) / running_max
    return float(drawdown.min())


def compute_calmar(returns: pd.Series, freq: int = TRADING_DAYS_PER_YEAR) -> float:
    """Calmar 比率 = 年化收益 / |最大回撤|。"""
    ann_ret = compute_annualized_return(returns, freq)
    max_dd = compute_max_drawdown(returns)
    if max_dd == 0:
        return 0.0
    return float(ann_ret / abs(max_dd))


def compute_win_rate(returns: pd.Series) -> float:
    """日胜率。"""
    if len(returns) == 0:
        return 0.0
    return float((returns > 0).mean())


def compute_max_consecutive_loss(returns: pd.Series) -> int:
    """最大连续亏损天数。"""
    if len(returns) == 0:
        return 0
    max_consec = 0
    current = 0
    for r in returns:
        if r < 0:
            current += 1
            max_consec = max(max_consec, current)
        else:
            current = 0
    return max_consec


def compute_ic_series(
    score_df: pd.DataFrame,
    market_df: pd.DataFrame,
    score_col: str = "ml_score",
    return_col: str = "future_return_1d",
) -> pd.Series:
    """计算每日截面 rank IC（Spearman 相关系数）。

    委托给 evaluation/ic_core.cross_sectional_ic_long。

    参数
    ----
    score_df : pd.DataFrame
        含 trade_date / instrument / ml_score 的打分数据。
    market_df : pd.DataFrame
        含 trade_date / instrument / future_return_1d 的市场数据。
    score_col : str
        打分列名。
    return_col : str
        未来收益列名。

    返回
    ----
    pd.Series
        以 trade_date 为索引的日 IC 序列。
    """
    merged = score_df.merge(
        market_df[["trade_date", "instrument", return_col]],
        on=["trade_date", "instrument"],
        how="inner",
    )
    return cross_sectional_ic_long(
        merged,
        factor_col=score_col,
        label_col=return_col,
        date_col="trade_date",
        method="rank",
        min_stocks=10,
    )


def compute_all_metrics(
    returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    freq: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    """计算全套评估指标。

    参数
    ----
    returns : pd.Series
        策略日收益率序列（净收益，已扣除成本）。
    benchmark_returns : pd.Series | None
        基准日收益率序列，None 时不计算超额指标。
    freq : int
        年化频率，默认 252（交易日）。

    返回
    ----
    dict
        包含所有评估指标的字典。
    """
    if len(returns) == 0:
        return {"error": "空收益序列"}

    metrics: dict[str, Any] = {
        "n_days": len(returns),
        "total_return": float((1 + returns).prod() - 1),
        "ann_return": compute_annualized_return(returns, freq),
        "ann_vol": compute_annualized_vol(returns, freq),
        "sharpe": compute_sharpe(returns, freq=freq),
        "sortino": compute_sortino(returns, freq=freq),
        "max_drawdown": compute_max_drawdown(returns),
        "calmar": compute_calmar(returns, freq),
        "win_rate": compute_win_rate(returns),
        "max_consecutive_loss_days": compute_max_consecutive_loss(returns),
        "skewness": float(returns.skew()),
        "kurtosis": float(returns.kurtosis()),
    }

    if benchmark_returns is not None and len(benchmark_returns) > 0:
        # 对齐日期
        aligned = pd.concat([returns, benchmark_returns], axis=1, join="inner")
        aligned.columns = ["strategy", "benchmark"]
        excess = aligned["strategy"] - aligned["benchmark"]
        metrics["benchmark_ann_return"] = compute_annualized_return(
            aligned["benchmark"], freq
        )
        metrics["excess_ann_return"] = (
            metrics["ann_return"] - metrics["benchmark_ann_return"]
        )
        metrics["information_ratio"] = (
            float(excess.mean() / excess.std() * np.sqrt(freq))
            if excess.std() > 0
            else 0.0
        )
        metrics["beta"] = float(
            aligned["strategy"].cov(aligned["benchmark"]) / aligned["benchmark"].var()
            if aligned["benchmark"].var() > 0
            else 1.0
        )
        metrics["alpha"] = float(
            metrics["ann_return"] - metrics["beta"] * metrics["benchmark_ann_return"]
        )

    return metrics


def compute_ic_summary(ic_series: pd.Series) -> dict:
    """计算 IC 全套统计指标（委托给 evaluation/ic_core.ic_summary）。

    方便 ml 模块调用，无需直接导入 evaluation。
    """
    return _ic_summary(ic_series)
