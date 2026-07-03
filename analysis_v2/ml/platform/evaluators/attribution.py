"""归因分析：收益来源分解（行业/市值/因子/规则）。"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def attribute_by_sector(
    weights: pd.DataFrame,
    market: pd.DataFrame,
    sector_col: str = "industry",
    return_col: str = "future_return_1d",
) -> pd.DataFrame:
    """按行业归因：计算各行业对组合收益的贡献。

    参数
    ----
    weights : pd.DataFrame
        含 trade_date / instrument / weight 的权重数据。
    market : pd.DataFrame
        含 trade_date / instrument / industry / future_return_1d 的市场数据。
    sector_col : str
        行业列名。
    return_col : str
        收益列名。

    返回
    ----
    pd.DataFrame
        含 trade_date / sector / weight / return / contribution 的归因结果。
    """
    if sector_col not in market.columns:
        logger.warning("attribute_by_sector: 缺少 %s 列", sector_col)
        return pd.DataFrame()

    merged = weights.merge(
        market[["trade_date", "instrument", sector_col, return_col]],
        on=["trade_date", "instrument"],
        how="left",
    )
    merged["contribution"] = merged["weight"] * merged[return_col].fillna(0)

    attribution = (
        merged.groupby(["trade_date", sector_col])
        .agg(
            weight=("weight", "sum"),
            contribution=("contribution", "sum"),
        )
        .reset_index()
    )
    attribution["return"] = attribution.apply(
        lambda r: r["contribution"] / r["weight"] if r["weight"] > 0 else 0.0,
        axis=1,
    )
    return attribution.rename(columns={sector_col: "sector"})


def attribute_by_market_cap(
    weights: pd.DataFrame,
    market: pd.DataFrame,
    mcap_col: str = "circulating_market_cap",
    return_col: str = "future_return_1d",
    n_tiers: int = 5,
) -> pd.DataFrame:
    """按市值分层归因。"""
    if mcap_col not in market.columns:
        logger.warning("attribute_by_market_cap: 缺少 %s 列", mcap_col)
        return pd.DataFrame()

    merged = weights.merge(
        market[["trade_date", "instrument", mcap_col, return_col]],
        on=["trade_date", "instrument"],
        how="left",
    )

    # 按截面市值分层
    merged["mcap_tier"] = merged.groupby("trade_date")[mcap_col].transform(
        lambda s: pd.qcut(s, n_tiers, labels=False, duplicates="drop") + 1
    )
    merged["contribution"] = merged["weight"] * merged[return_col].fillna(0)

    attribution = (
        merged.groupby(["trade_date", "mcap_tier"])
        .agg(weight=("weight", "sum"), contribution=("contribution", "sum"))
        .reset_index()
    )
    return attribution


def attribute_rule_alpha_loss(
    df: pd.DataFrame,
    rule_df: pd.DataFrame,
    score_df: pd.DataFrame,
    return_col: str = "future_return_1d",
) -> dict[str, Any]:
    """规则 alpha 损耗归因：计算每条规则拦截的 alpha。

    参数
    ----
    df : pd.DataFrame
        含 trade_date / instrument / future_return_1d 的市场数据。
    rule_df : pd.DataFrame
        含 trade_date / instrument / pass_flag / reject_reason 的规则结果。
    score_df : pd.DataFrame
        含 trade_date / instrument / ml_score 的打分数据。
    return_col : str
        收益列名。

    返回
    ----
    dict
        各规则的 alpha 损耗分析。
    """
    merged = df.merge(rule_df, on=["trade_date", "instrument"], how="left")
    merged = merged.merge(
        score_df[["trade_date", "instrument", "ml_score"]],
        on=["trade_date", "instrument"],
        how="left",
    )

    overall_alpha = float(merged[return_col].mean())
    kept_alpha = float(merged.loc[merged["pass_flag"] == 1, return_col].mean())
    blocked_alpha = float(merged.loc[merged["pass_flag"] == 0, return_col].mean())

    # 按拒绝原因分析
    reason_analysis: dict[str, dict] = {}
    for reason in merged["reject_reason"].dropna().unique():
        if not reason:
            continue
        reason_mask = merged["reject_reason"] == reason
        reason_analysis[reason] = {
            "n_blocked": int(reason_mask.sum()),
            "block_rate": float(reason_mask.mean()),
            "blocked_alpha": float(merged.loc[reason_mask, return_col].mean()),
            "alpha_loss": float(
                merged.loc[reason_mask, return_col].mean() - overall_alpha
            ),
        }

    return {
        "overall_alpha": overall_alpha,
        "kept_alpha": kept_alpha,
        "blocked_alpha": blocked_alpha,
        "alpha_loss": blocked_alpha - kept_alpha,
        "block_rate": float((merged["pass_flag"] == 0).mean()),
        "by_reason": reason_analysis,
    }
