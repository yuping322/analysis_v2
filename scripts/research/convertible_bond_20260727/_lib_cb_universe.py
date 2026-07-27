"""可转债 Alpha 研究 — 全集（含退市）构造。

从 CONVERT_BOND_UNIVERSE 构建有效 universe，含退市券。
用于 backtest / walk-forward 的 symbol 池。
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def build_universe(
    universe_df: Any,
    start_date: str,
    end_date: str,
    include_retired: bool = True,
) -> Any:
    """构造可转债 universe。

    Args:
        universe_df: convert_bond_universe DataFrame
        start_date: 研究起始日期
        end_date: 研究结束日期
        include_retired: 是否包含退市券

    Returns:
        DataFrame: 构造后的 universe 索引
    """
    import pandas as pd

    if universe_df is None or universe_df.empty:
        logger.warning("universe_df 空，返回空 DataFrame")
        return pd.DataFrame()

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    df = universe_df.copy()

    # 上市日在窗口内：到期日 > 起始日期，且（delist_date 为空 delist_date 在窗口内）
    df["list_date_dt"] = pd.to_datetime(df.get("list_date"), errors="coerce")
    df["delist_date_dt"] = pd.to_datetime(df.get("delist_date"), errors="coerce")
    df["maturity_date_dt"] = pd.to_datetime(df.get("maturity_date"), errors="coerce")

    mask_listed_in_window = df["list_date_dt"].notna() & (df["list_date_dt"] <= end)

    if include_retired:
        mask_active_in_window = (
            df["delist_date_dt"].isna() | (df["delist_date_dt"] >= start)
        ) & mask_listed_in_window
    else:
        mask_active_in_window = df["delist_date_dt"].isna() & mask_listed_in_window

    result = df[mask_active_in_window].copy()
    n_active = int(len(result[result["delist_date_dt"].isna()]))
    n_retired = int(len(result[result["delist_date_dt"].notna()]))

    logger.info(
        "universe built: total=%d active=%d retired=%d date_range=%s~%s",
        len(result),
        n_active,
        n_retired,
        start_date,
        end_date,
    )

    return result


def universe_summary(
    universe_df: Any,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    """Universe 统计摘要。"""
    result = build_universe(universe_df, start_date, end_date)

    if result.empty:
        return {
            "n_total": 0,
            "n_active": 0,
            "n_retired": 0,
            "earliest_list": None,
            "latest_list": None,
        }

    n_active = (
        int(result["delist_date_dt"].isna().sum())
        if "delist_date_dt" in result.columns
        else 0
    )
    n_retired = (
        int(result["delist_date_dt"].notna().sum())
        if "delist_date_dt" in result.columns
        else 0
    )
    earliest_list = (
        str(result["list_date_dt"].min().date())
        if "list_date_dt" in result.columns
        else None
    )
    latest_list = (
        str(result["list_date_dt"].max().date())
        if "list_date_dt" in result.columns
        else None
    )

    return {
        "n_total": int(len(result)),
        "n_active": n_active,
        "n_retired": n_retired,
        "earliest_list": earliest_list,
        "latest_list": latest_list,
    }
