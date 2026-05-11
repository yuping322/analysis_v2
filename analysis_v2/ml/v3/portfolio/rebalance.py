"""日频调仓计划：生成调仓指令，支持换手上限和最小持有期约束。"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def generate_rebalance_plan(
    target_weights: pd.DataFrame,
    current_weights: pd.DataFrame | None,
    turnover_cap: float = 0.2,
    min_weight_change: float = 0.005,
) -> pd.DataFrame:
    """生成调仓计划：目标权重 vs 当前权重，输出实际执行权重。

    参数
    ----
    target_weights : pd.DataFrame
        含 trade_date / instrument / weight 的目标权重。
    current_weights : pd.DataFrame | None
        含 instrument / weight 的当前持仓权重。None 表示首次建仓。
    turnover_cap : float
        单日换手上限（双边），默认 0.2（20%）。
    min_weight_change : float
        最小权重变化阈值，低于此值不交易，默认 0.005（0.5%）。

    返回
    ----
    pd.DataFrame
        含 trade_date / instrument / target_weight / current_weight /
        weight_change / execute_weight / action 的调仓计划。
    """
    if current_weights is None or current_weights.empty:
        # 首次建仓：直接执行目标权重
        plan = target_weights.copy()
        plan["current_weight"] = 0.0
        plan["weight_change"] = plan["weight"]
        plan["execute_weight"] = plan["weight"]
        plan["action"] = "buy"
        plan = plan.rename(columns={"weight": "target_weight"})
        return plan[
            [
                "trade_date",
                "instrument",
                "target_weight",
                "current_weight",
                "weight_change",
                "execute_weight",
                "action",
            ]
        ]

    # 合并目标与当前权重
    plan = target_weights.rename(columns={"weight": "target_weight"}).merge(
        current_weights.rename(columns={"weight": "current_weight"})[
            ["instrument", "current_weight"]
        ],
        on="instrument",
        how="outer",
    )
    plan["target_weight"] = plan["target_weight"].fillna(0.0)
    plan["current_weight"] = plan["current_weight"].fillna(0.0)

    # 填充 trade_date（outer join 可能产生 NaN）
    if "trade_date" in target_weights.columns:
        trade_date = target_weights["trade_date"].iloc[0]
        plan["trade_date"] = plan["trade_date"].fillna(trade_date)

    plan["weight_change"] = plan["target_weight"] - plan["current_weight"]

    # 过滤微小变化
    plan.loc[plan["weight_change"].abs() < min_weight_change, "weight_change"] = 0.0

    # 换手上限约束
    total_turnover = plan["weight_change"].abs().sum() / 2
    if total_turnover > turnover_cap:
        scale = turnover_cap / total_turnover
        plan["weight_change"] = plan["weight_change"] * scale
        logger.info(
            "换手上限约束：原始换手=%.1f%%，上限=%.1f%%，缩放=%.2f",
            total_turnover * 100,
            turnover_cap * 100,
            scale,
        )

    plan["execute_weight"] = (plan["current_weight"] + plan["weight_change"]).clip(
        lower=0.0
    )

    # 重新归一化
    total_w = plan["execute_weight"].sum()
    if total_w > 0:
        plan["execute_weight"] = plan["execute_weight"] / total_w

    # 生成操作标签
    plan["action"] = "hold"
    plan.loc[plan["weight_change"] > min_weight_change, "action"] = "buy"
    plan.loc[plan["weight_change"] < -min_weight_change, "action"] = "sell"
    plan.loc[(plan["current_weight"] > 0) & (plan["execute_weight"] == 0), "action"] = (
        "close"
    )

    logger.info(
        "调仓计划：买入=%d，卖出=%d，持有=%d，平仓=%d",
        (plan["action"] == "buy").sum(),
        (plan["action"] == "sell").sum(),
        (plan["action"] == "hold").sum(),
        (plan["action"] == "close").sum(),
    )
    return plan[
        [
            "trade_date",
            "instrument",
            "target_weight",
            "current_weight",
            "weight_change",
            "execute_weight",
            "action",
        ]
    ]


def apply_min_holding_period(
    target_weights: pd.DataFrame,
    holding_history: pd.DataFrame,
    min_holding_days: int = 3,
) -> pd.DataFrame:
    """最小持有期约束：持有不足 min_holding_days 天的股票不强制卖出。

    参数
    ----
    target_weights : pd.DataFrame
        含 trade_date / instrument / weight 的目标权重。
    holding_history : pd.DataFrame
        含 instrument / entry_date 的持仓历史（记录每只股票的买入日期）。
    min_holding_days : int
        最小持有天数，默认 3。

    返回
    ----
    pd.DataFrame
        调整后的目标权重（强制保留未满持有期的股票）。
    """
    if holding_history.empty or min_holding_days <= 0:
        return target_weights.copy()

    if "trade_date" not in target_weights.columns:
        return target_weights.copy()

    current_date = pd.Timestamp(target_weights["trade_date"].iloc[0])
    out = target_weights.copy()

    # 找出持有不足 min_holding_days 天的股票
    holding_history = holding_history.copy()
    holding_history["entry_date"] = pd.to_datetime(holding_history["entry_date"])
    holding_history["days_held"] = (
        current_date - holding_history["entry_date"]
    ).dt.days

    locked_stocks = set(
        holding_history[holding_history["days_held"] < min_holding_days][
            "instrument"
        ].tolist()
    )

    if not locked_stocks:
        return out

    # 对锁定股票：若目标权重为 0，恢复为等权
    locked_in_target = out["instrument"].isin(locked_stocks)
    locked_missing = locked_stocks - set(out["instrument"].tolist())

    # 恢复被移除的锁定股票
    if locked_missing:
        trade_date = out["trade_date"].iloc[0]
        extra_rows = pd.DataFrame(
            {
                "trade_date": trade_date,
                "instrument": list(locked_missing),
                "weight": 0.0,
            }
        )
        out = pd.concat([out, extra_rows], ignore_index=True)

    # 给锁定股票分配最小权重（不为 0）
    min_weight = 1.0 / max(len(out), 1)
    out.loc[out["instrument"].isin(locked_stocks) & (out["weight"] == 0), "weight"] = (
        min_weight
    )

    # 重新归一化
    total_w = out["weight"].sum()
    if total_w > 0:
        out["weight"] = out["weight"] / total_w

    logger.info(
        "最小持有期约束：锁定 %d 支股票（%d 天）", len(locked_stocks), min_holding_days
    )
    return out
