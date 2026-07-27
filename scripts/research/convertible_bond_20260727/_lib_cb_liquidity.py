"""可转债 Alpha 研究 — 流动性过滤 + 临停检测。

过滤规则：
- remain_size < 1亿 或 amount rolling 20d 均值 < 5000万 → 剔除
- 当日 change_pct.abs() > 20% → 标记临停（该日停买）

输出 tradable 掩码 DataFrame。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def apply_liquidity_filter(
    derived: Any,
    daily: Any,
    amount_threshold: float = 50_000_000,
    min_size: float = 100_000_000,
    halt_threshold: float = 0.20,
) -> pd.DataFrame:
    """流动性过滤 + 临停检测。

    Args:
        derived: CONVERT_BOND_DERIVED DataFrame（含 remain_size, double_low）
        daily: CONVERT_BOND_DAILY DataFrame（含 amount, change_pct）
        amount_threshold: amount rolling 20d 均值下限（元）
        min_size: remain_size 下限（元）
        halt_threshold: 日内涨跌幅临停阈值

    Returns:
        DataFrame: tradable_mask（boolean, date x symbol）
                   + 统计字段（liq_filtered_count, halt_days_count）
    """
    if derived is None or derived.empty:
        return pd.DataFrame()

    df_daily = daily.copy() if daily is not None else None
    # daily_names removed (unused)
    if df_daily is not None and not df_daily.empty:
        df_daily["_dt"] = pd.to_datetime(
            df_daily.get("trade_date", df_daily.get("date"))
        )
        df_daily = df_daily.sort_values(["_dt"])

        # amount rolling 20d
        df_daily = df_daily.sort_values(["ts_code", "_dt"])
        df_daily["amount_20d"] = df_daily.groupby("ts_code")["amount"].transform(
            lambda s: s.rolling(20, min_periods=5).mean()
        )

        remain_map = {}
        if not derived.empty:
            last_derived = derived.sort_values("trade_date").groupby("ts_code").last()
            remain_map = last_derived.get(
                "remain_size", pd.Series(dtype=float)
            ).to_dict()

        df_daily["_tradable"] = True

        # 规模过滤
        df_daily["_size_ok"] = df_daily["ts_code"].map(
            lambda c: remain_map.get(c, np.nan) >= min_size if c in remain_map else True
        )
        df_daily.loc[~df_daily["_size_ok"], "_tradable"] = False

        # amount rolling 过滤
        df_daily.loc[df_daily["amount_20d"] < amount_threshold, "_tradable"] = False

        # 临停过滤
        df_daily["change_pct_f"] = pd.to_numeric(
            df_daily.get("change_pct"), errors="coerce"
        )
        df_daily.loc[df_daily["change_pct_f"].abs() > halt_threshold, "_tradable"] = (
            False
        )

        mask = df_daily.pivot_table(
            index="_dt", columns="ts_code", values="_tradable", aggfunc="first"
        )
        mask.index.name = "date"

        liq_filtered = int((df_daily["_tradable"] == False).sum())
        halt_count = int((df_daily["change_pct_f"].abs() > halt_threshold).sum())

        logger.info(
            "liq filter: %d total false rows, %d halt days", liq_filtered, halt_count
        )

        return mask, {
            "liq_filtered_rows": liq_filtered,
            "halt_days_filtered": halt_count,
            "amount_threshold": amount_threshold,
            "min_size": min_size,
            "halt_threshold": halt_threshold,
        }

    return pd.DataFrame(), {"liq_filtered_rows": 0, "halt_days_filtered": 0}
