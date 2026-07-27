"""可转债 Alpha 研究 — PIT 事件因子。

生成下修/强赎/回售事件在公告日期前后 N 天的涨跌幅信号。
PIT 铁律：使用 ann_date 而非 effective_date 作为事件基线日期，
避免前视陷阱。effective_date 用于校验反转是否在预期方向。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── 事件因子窗口 ─────────────────────────────────────────────────
EVENT_WINDOWS = [5, 10, 20, 30]  # 天


def compute_down_revision_returns(
    terms: Any,
    daily: Any,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """下修事件前后涨跌幅。

    Args:
        terms: CONVERT_BOND_TERMS DataFrame
        daily: CONVERT_BOND_DAILY DataFrame（含 close）
        windows: 事件前后窗口（天）

    Returns:
        DataFrame: event_date, ts_code, window, pre_ret, post_ret
    """
    if windows is None:
        windows = EVENT_WINDOWS

    if terms is None or terms.empty or daily is None or daily.empty:
        return pd.DataFrame()

    df_terms = terms[
        terms.get("event_type", terms.get("event_type", "")) == "down_revision"
    ]
    if df_terms.empty:
        return pd.DataFrame()

    records = []
    for _, ev in df_terms.iterrows():
        ts_code = ev.get("ts_code", "")
        ann_dt = pd.Timestamp(ev.get("ann_date", None))
        if not ts_code or pd.isna(ann_dt):
            continue

        bond_rows = daily[
            daily.get("ts_code", pd.Series(dtype=object)) == ts_code
        ].copy()
        if bond_rows.empty:
            continue
        bond_rows["_dt"] = pd.to_datetime(
            bond_rows.get("trade_date", bond_rows.get("date"))
        )
        bond_rows = bond_rows.sort_values("_dt")

        for w in windows:
            pre_mask = (bond_rows["_dt"] >= ann_dt - pd.Timedelta(days=w)) & (
                bond_rows["_dt"] < ann_dt
            )
            post_mask = (bond_rows["_dt"] >= ann_dt) & (
                bond_rows["_dt"] < ann_dt + pd.Timedelta(days=w)
            )

            pre_arr = bond_rows.loc[pre_mask, "close"].dropna()
            post_arr = bond_rows.loc[post_mask, "close"].dropna()

            pre_ret = (
                float(pre_arr.iloc[-1] / pre_arr.iloc[0] - 1)
                if len(pre_arr) >= 2
                else np.nan
            )
            post_ret = (
                float(post_arr.iloc[-1] / post_arr.iloc[0] - 1)
                if len(post_arr) >= 2
                else np.nan
            )

            records.append(
                {
                    "ts_code": ts_code,
                    "event_type": "down_revision",
                    "event_date": str(ann_dt.date()),
                    "window": w,
                    "pre_ret": pre_ret,
                    "post_ret": post_ret,
                    "n_pre": int(len(pre_arr)),
                    "n_post": int(len(post_arr)),
                }
            )

    return pd.DataFrame(records)


def compute_call_returns(
    terms: Any,
    daily: Any,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """强赎/回售事件前后涨跌幅。

    Args:
        terms: CONVERT_BOND_TERMS DataFrame（event_type ∈ {call, put}）
        daily: CONVERT_BOND_DAILY DataFrame
        windows: 窗口

    Returns:
        DataFrame: 同 compute_down_revision_returns
    """
    if windows is None:
        windows = EVENT_WINDOWS

    if terms is None or terms.empty or daily is None or daily.empty:
        return pd.DataFrame()

    df_call = terms[terms.get("event_type", "").isin(["call", "put"])]
    if df_call.empty:
        return pd.DataFrame()

    records = []
    for _, ev in df_call.iterrows():
        ts_code = ev.get("ts_code", "")
        ann_dt = pd.Timestamp(ev.get("ann_date", None))
        if not ts_code or pd.isna(ann_dt):
            continue

        bond_rows = daily[
            daily.get("ts_code", pd.Series(dtype=object)) == ts_code
        ].copy()
        if bond_rows.empty:
            continue
        bond_rows["_dt"] = pd.to_datetime(
            bond_rows.get("trade_date", bond_rows.get("date"))
        )
        bond_rows = bond_rows.sort_values("_dt")

        for w in windows:
            pre_mask = (bond_rows["_dt"] >= ann_dt - pd.Timedelta(days=w)) & (
                bond_rows["_dt"] < ann_dt
            )
            post_mask = (bond_rows["_dt"] >= ann_dt) & (
                bond_rows["_dt"] < ann_dt + pd.Timedelta(days=w)
            )

            pre_arr = bond_rows.loc[pre_mask, "close"].dropna()
            post_arr = bond_rows.loc[post_mask, "close"].dropna()

            pre_ret = (
                float(pre_arr.iloc[-1] / pre_arr.iloc[0] - 1)
                if len(pre_arr) >= 2
                else np.nan
            )
            post_ret = (
                float(post_arr.iloc[-1] / post_arr.iloc[0] - 1)
                if len(post_arr) >= 2
                else np.nan
            )

            records.append(
                {
                    "ts_code": ts_code,
                    "event_type": ev.get("event_type", ""),
                    "event_date": str(ann_dt.date()),
                    "window": w,
                    "pre_ret": pre_ret,
                    "post_ret": post_ret,
                    "n_pre": int(len(pre_arr)),
                    "n_post": int(len(post_arr)),
                }
            )

    return pd.DataFrame(records)
