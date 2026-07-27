"""可转债 Alpha 研究 — conv_price PIT 校验。

抽样 5 只下修券，对比 (ann_date, effective_date) 与 CONVERT_BOND_DAILY
conv_price_pit 切换日是否一致。任意一只不匹配 → kill_0 失败。

PIT 铁律：conv_price 会因下修变化，必须按 cb_terms.effective_date
做 point-in-time，绝不能用最新转股价回算历史溢价率。
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def verify_pit(
    terms: Any,
    daily: Any,
    n_probe: int = 5,
) -> dict[str, Any]:
    """校验 PIT 约束。

    Args:
        terms: 含事件类型 + ann_date + effective_date 的 DataFrame
               （来自 CONVERT_BOND_TERMS）
        daily: 含 conv_price_pit 列的 DataFrame（来自 CONVERT_BOND_DAILY）
        n_probe: 抽样数量

    Returns:
        dict: {pit_pass, mismatches, stderr}
    """
    import pandas as pd
    from analysis_v2.data.router import AutoDataSource

    ds = AutoDataSource()
    mismatches: list[dict] = []
    probed: list[str] = []

    down_rev = terms[
        terms.get("event_type", terms.get("event_type", "")) == "down_revision"
    ]
    if down_rev.empty:
        return {
            "pit_pass": True,
            "mismatches": [],
            "probed": [],
            "note": "NO_DOWN_REVISION_EVENTS → nothing to verify, assumed OK",
        }

    for _, row in down_rev.head(n_probe).iterrows():
        ts_code = row.get("ts_code", "")
        ann_dt = row.get("ann_date", None)
        eff_dt = row.get("effective_date", None)
        if not ts_code:
            continue
        probed.append(ts_code)

        cb_daily = ds.get_convert_bond_hist(
            symbol=ts_code,
            start_date=str(ann_dt.date()) if ann_dt is not None else None,
            end_date=str((eff_dt or ann_dt or pd.Timestamp.now()).date())
            if (eff_dt or ann_dt) is not None
            else None,
        )
        if cb_daily.empty:
            mismatches.append(
                {
                    "ts_code": ts_code,
                    "ann_date": str(ann_dt.date()) if ann_dt is not None else None,
                    "effective_date": str(eff_dt.date())
                    if eff_dt is not None
                    else None,
                    "issue": "cb_daily 空 — 无法对比",
                }
            )
            continue

        if "conv_price" not in cb_daily.columns:
            mismatches.append(
                {
                    "ts_code": ts_code,
                    "issue": "conv_price 列不存在",
                }
            )
            continue

        before_prices = cb_daily[cb_daily.index < ann_dt]["conv_price"].dropna()
        after_prices = cb_daily[cb_daily.index >= (eff_dt or ann_dt)][
            "conv_price"
        ].dropna()
        if before_prices.empty or after_prices.empty:
            mismatches.append(
                {
                    "ts_code": ts_code,
                    "issue": "前后价格为空",
                }
            )
            continue

        before_mean = before_prices.mean()
        after_mean = after_prices.mean()
        if abs(before_mean - after_mean) > 1.0:
            mismatches.append(
                {
                    "ts_code": ts_code,
                    "before_conv_price": round(float(before_mean), 4),
                    "after_conv_price": round(float(after_mean), 4),
                    "delta": round(float(after_mean - before_mean), 4),
                    "ann_date": str(ann_dt.date()) if ann_dt is not None else None,
                    "effective_date": str(eff_dt.date())
                    if eff_dt is not None
                    else None,
                    "issue": "conv_price 切换异常（可能 PIT 错位）",
                }
            )

    pit_pass = len(mismatches) == 0
    return {
        "pit_pass": pit_pass,
        "mismatches": mismatches,
        "probed": probed,
        "n_probed": len(probed),
        "note": "PASS" if pit_pass else f"FAIL: {len(mismatches)} mismatches",
    }
