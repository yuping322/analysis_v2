from __future__ import annotations

import logging

import pandas as pd

from analysis_v2.ml.v3.backtest.transaction_cost import apply_transaction_cost


def _compute_turnover(weights: pd.DataFrame) -> pd.Series:
    """计算真实换手率：每日权重变化的绝对值之和 / 2。

    换手率定义：sum(|w_t - w_{t-1}|) / 2，其中 w_{t-1} 为上一交易日持仓权重。
    新进入组合的股票视为从 0 权重变化，退出的股票视为变化到 0。
    """
    dups = weights.duplicated(subset=["trade_date", "instrument"], keep=False)
    if dups.any():
        logger = logging.getLogger(__name__)
        logger.warning(
            "_compute_turnover: %d duplicate (trade_date, instrument) pairs found, using last occurrence",
            dups.sum(),
        )
    dates = sorted(weights["trade_date"].unique())
    turnovers: dict[str, float] = {}

    prev_weights: dict[str, float] = {}
    for date in dates:
        curr = (
            weights[weights["trade_date"] == date]
            .set_index("instrument")["weight"]
            .to_dict()
        )
        all_instruments = set(curr) | set(prev_weights)
        total_change = sum(
            abs(curr.get(ins, 0.0) - prev_weights.get(ins, 0.0))
            for ins in all_instruments
        )
        turnovers[date] = total_change / 2.0
        prev_weights = curr

    return pd.Series(turnovers, name="turnover")


def run_daily_backtest(
    weights: pd.DataFrame,
    market: pd.DataFrame,
    transaction_cost_bps: float,
    execution_lag_days: int = 1,
) -> pd.DataFrame:
    """运行天级回测，支持 T+N 执行延迟。

    Args:
        weights: 权重数据，包含 trade_date, instrument, weight 列
        market: 市场数据，包含 trade_date, instrument, future_return_1d 列
        transaction_cost_bps: 交易成本（基点）
        execution_lag_days: 执行延迟天数，默认 1（T 日决策对应 T+1 日收益）

    Returns:
        回测结果，包含 trade_date, gross_return, turnover, net_return 列
    """
    # 构建日期映射：trade_date → exec_date (trade_date + execution_lag_days)
    all_dates = sorted(market["trade_date"].unique())
    date_to_exec = {
        d: all_dates[i + execution_lag_days]
        for i, d in enumerate(all_dates)
        if i + execution_lag_days < len(all_dates)
    }

    # 将权重的 trade_date 映射为 exec_date
    weights_shifted = weights.copy()
    weights_shifted["decision_date"] = weights_shifted["trade_date"]  # 保留原始决策日期
    weights_shifted["exec_date"] = weights_shifted["trade_date"].map(date_to_exec)
    weights_shifted = weights_shifted.dropna(subset=["exec_date"])

    # 将权重的 exec_date 与市场的 trade_date 对齐
    # 即：T 日决策的权重（exec_date = T+lag）对应 T+lag 日的收益（market.trade_date = T+lag）
    merged = weights_shifted.merge(
        market[["trade_date", "instrument", "future_return_1d"]],
        left_on=["exec_date", "instrument"],
        right_on=["trade_date", "instrument"],
        how="left",
    )

    # 按原始决策日期聚合收益
    gross = (
        merged.assign(contrib=merged["weight"] * merged["future_return_1d"])
        .groupby("decision_date", as_index=False)["contrib"]
        .sum()
        .rename(columns={"decision_date": "trade_date", "contrib": "gross_return"})
    )
    gross = gross.sort_values("trade_date").reset_index(drop=True)

    # 真实换手率计算
    turnover_series = _compute_turnover(weights)
    gross["turnover"] = gross["trade_date"].map(turnover_series).fillna(0.0)

    return apply_transaction_cost(gross, turnover_bps=transaction_cost_bps)
