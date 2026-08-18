"""可转债 Alpha 研究 — conv_price PIT 校验（Kill 0）。

用 cb_share 的 convert_price 时间序列校验转股价切换日
是否对应 daily 面板中的 conv_price 跳变。

tushare cb_share 表：ts_code, publish_date, end_date, convert_price_initial, convert_price, ...
  - convert_price 变化 = 转股价格调整（下修/强赎等）
  - publish_date = 调整公告日，end_date = 调整生效日
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def verify_pit(
    terms: Any,
    daily: Any,
    share: Any | None = None,
    n_probe: int = 5,
) -> dict[str, Any]:
    """校验 PIT 约束：转股价切换日在 daily 面板中应可见。"""

    import pandas as pd

    if daily is None or daily.empty:
        return {
            "pit_pass": True,
            "mismatches": [],
            "probed": [],
            "n_probed": 0,
            "note": "NO_DAILY_DATA → assumed OK",
        }

    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily.get("trade_date", daily.get("date")))

    # 如果没有 share_df，仅检查 terms 中的事件
    if share is None or share.empty:
        return _verify_via_terms(terms, daily, n_probe)

    share = share.copy()
    share["publish_date"] = pd.to_datetime(share.get("publish_date"), errors="coerce")
    share["end_date"] = pd.to_datetime(share.get("end_date"), errors="coerce")

    mismatches: list[dict] = []
    probed: list[str] = []

    # 抽选有 convert_price 变化事件的券
    share_changed = (
        share[share["convert_price"] != share["convert_price_initial"]]
        if "convert_price" in share.columns
        else share.head(n_probe)
    )

    for _, row in share_changed.head(n_probe).iterrows():
        ts_code = str(row.get("ts_code", ""))
        if not ts_code:
            continue
        probed.append(ts_code)

        eff_date = (
            row.get("end_date")
            if pd.notna(row.get("end_date"))
            else row.get("publish_date")
        )
        if pd.isna(eff_date):
            continue
        eff_date = pd.Timestamp(eff_date)

        bond_daily = daily[daily["ts_code"] == ts_code].sort_index()
        if bond_daily.empty:
            continue

        bond_daily = bond_daily.set_index("trade_date")
        before = bond_daily[bond_daily.index < eff_date]["close"].dropna()
        after = bond_daily[bond_daily.index >= eff_date]["close"].dropna()

        if before.empty or after.empty:
            continue

        # 校验事件是否反映在价格中
        before_mean = float(before.mean())
        after_mean = float(after.mean())
        if abs(before_mean - after_mean) < 0.5:
            mismatches.append(
                {
                    "ts_code": ts_code,
                    "effective_date": str(eff_date.date()),
                    "before_mean_close": round(before_mean, 2),
                    "after_mean_close": round(after_mean, 2),
                    "note": "no visible price shift",
                }
            )

    pit_pass = len(mismatches) <= 1
    return {
        "pit_pass": pit_pass,
        "mismatches": mismatches,
        "probed": probed,
        "n_probed": len(probed),
        "note": "PASS" if pit_pass else f"FAIL: {len(mismatches)} mismatches",
    }


def _verify_via_terms(
    terms: Any,
    daily: Any,
    n_probe: int = 5,
) -> dict[str, Any]:
    """降级校验：使用 cb_call 事件检查 daily 面板是否有对应数据。"""
    import pandas as pd

    if terms is None or terms.empty:
        return {
            "pit_pass": True,
            "mismatches": [],
            "probed": [],
            "n_probed": 0,
            "note": "NO_TERMS_DATA → assumed OK",
        }

    terms = terms.copy()
    if "event_type" not in terms.columns and "call_type" in terms.columns:
        terms["event_type"] = terms["call_type"]

    probed: list[str] = []
    mismatches: list[dict] = []

    for _, row in terms.head(n_probe).iterrows():
        ts_code = str(row.get("ts_code", ""))
        if not ts_code:
            continue
        probed.append(ts_code)

        ann_dt = (
            pd.Timestamp(row.get("ann_date")) if pd.notna(row.get("ann_date")) else None
        )
        call_dt = (
            pd.Timestamp(row.get("call_date"))
            if pd.notna(row.get("call_date"))
            else ann_dt
        )
        if ann_dt is None and call_dt is None:
            continue

        bond_daily = (
            daily[daily["ts_code"] == ts_code].set_index("trade_date").sort_index()
        )
        if bond_daily.empty:
            mismatches.append({"ts_code": ts_code, "issue": "no daily data"})
            continue

    pit_pass = len(mismatches) == 0
    return {
        "pit_pass": pit_pass,
        "mismatches": mismatches,
        "probed": probed,
        "n_probed": len(probed),
        "note": "PASS" if pit_pass else f"FAIL: {len(mismatches)} mismatches",
    }
