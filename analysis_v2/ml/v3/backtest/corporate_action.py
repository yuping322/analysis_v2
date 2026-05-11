"""企业行为处理：分红、送转、拆并股等事件对收益和仓位的影响。"""

from __future__ import annotations

import pandas as pd


def adjust_returns_for_corporate_actions(
    returns: pd.DataFrame,
    adj_factors: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """调整收益率以反映企业行为（复权因子）。

    参数
    ----
    returns : pd.DataFrame
        含 trade_date / instrument / future_return_1d 的收益数据。
    adj_factors : pd.DataFrame | None
        含 trade_date / instrument / adj_factor 的复权因子数据。
        若为 None，则直接返回原始收益（不做调整）。

    返回
    ----
    pd.DataFrame
        调整后的收益数据，结构与输入相同。
    """
    if adj_factors is None or adj_factors.empty:
        return returns.copy()

    out = returns.merge(
        adj_factors[["trade_date", "instrument", "adj_factor"]],
        on=["trade_date", "instrument"],
        how="left",
    )
    # 若无复权因子，默认为 1.0（不调整）
    out["adj_factor"] = out["adj_factor"].fillna(1.0)
    out["future_return_1d"] = out["future_return_1d"] * out["adj_factor"]
    return out.drop(columns=["adj_factor"])


def handle_suspension_in_weights(
    weights: pd.DataFrame,
    market: pd.DataFrame,
) -> pd.DataFrame:
    """处理停牌股票的权重：将停牌股票权重置零并重新归一化。

    参数
    ----
    weights : pd.DataFrame
        含 trade_date / instrument / weight 的权重数据。
    market : pd.DataFrame
        含 trade_date / instrument / is_suspended 的市场数据。

    返回
    ----
    pd.DataFrame
        处理后的权重数据，停牌股票权重为 0，其余权重重新归一化。
    """
    if "is_suspended" not in market.columns:
        return weights.copy()

    out = weights.merge(
        market[["trade_date", "instrument", "is_suspended"]],
        on=["trade_date", "instrument"],
        how="left",
    )
    out["is_suspended"] = out["is_suspended"].fillna(0).astype(bool)
    out.loc[out["is_suspended"], "weight"] = 0.0

    # 重新归一化
    date_sum = out.groupby("trade_date")["weight"].transform("sum")
    out["weight"] = out.apply(
        lambda r: r["weight"] / date_sum[r.name] if date_sum[r.name] > 0 else 0.0,
        axis=1,
    )
    return out.drop(columns=["is_suspended"])
