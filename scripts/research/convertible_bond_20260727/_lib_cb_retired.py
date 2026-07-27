"""可转债 Alpha 研究 — 退市券覆盖审计（Kill 0）。

条件：
- CONVERT_BOND_UNIVERSE 中 delist_date 非空的券数 = X
- 这些券的 CONVERT_BOND_DAILY 拉到退市日比率 >= 95%
- 覆盖范围自检：是否含 2018 年至今所有退市券

若退市券日线拉不全 → kill_0_pass = False。
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def audit_retired_coverage(
    universe: Any,
    daily: Any,
    min_coverage_ratio: float = 0.95,
) -> dict[str, Any]:
    """审计退市券历史日线覆盖。

    Args:
        universe: convert_bond_universe DataFrame（delist_date 列）
        daily: convert_bond_daily DataFrame
        min_coverage_ratio: 最低覆盖比率（默认 0.95）

    Returns:
        dict: {retired_coverage_pass, coverage_ratio, n_retired, n_missing, ...}
    """
    import pandas as pd

    if universe is None or universe.empty:
        return {
            "retired_coverage_pass": False,
            "coverage_ratio": 0.0,
            "n_retired": 0,
            "n_fully_covered": 0,
            "n_missing": 0,
            "issue": "universe 空",
        }

    retired = universe[universe.get("delist_date", pd.Series(dtype=object)).notna()]
    n_retired = int(len(retired))
    if n_retired == 0:
        return {
            "retired_coverage_pass": False,
            "coverage_ratio": 0.0,
            "n_retired": 0,
            "n_fully_covered": 0,
            "n_missing": 0,
            "issue": "无退市券（delist_date 全空）",
        }

    if daily is None or daily.empty:
        return {
            "retired_coverage_pass": False,
            "coverage_ratio": 0.0,
            "n_retired": n_retired,
            "n_fully_covered": 0,
            "n_missing": n_retired,
            "issue": "daily 空 — 退市券日线不可得",
        }

    fully_covered = 0
    partially_covered = 0
    missing_details: list[dict] = []

    for _, row in retired.iterrows():
        ts_code = row.get("ts_code", "")
        delist_date = row.get("delist_date", None)
        if not ts_code:
            continue

        bond_daily = daily[daily.get("ts_code", pd.Series(dtype=object)) == ts_code]
        if bond_daily.empty:
            partially_covered += 1
            missing_details.append(
                {"ts_code": ts_code, "delist_date": str(delist_date), "n_rows": 0}
            )
            continue

        max_date = bond_daily["trade_date"].max()
        if delist_date is not None and max_date is not None:
            if pd.Timestamp(max_date) >= pd.Timestamp(delist_date):
                fully_covered += 1
            else:
                partially_covered += 1
                missing_details.append(
                    {
                        "ts_code": ts_code,
                        "delist_date": str(delist_date),
                        "last_daily_date": str(max_date.date())
                        if hasattr(max_date, "date")
                        else str(max_date),
                        "n_rows": int(len(bond_daily)),
                    }
                )
        elif delist_date is None:
            partially_covered += 1

    covered_ratio = fully_covered / n_retired if n_retired > 0 else 0.0
    coverage_pass = covered_ratio >= min_coverage_ratio

    # 2018 年起覆盖自检
    min_year_cutoff = pd.Timestamp("2018-01-01")
    pre_2018_delisted = []
    if "delist_date" in retired.columns:
        for _, row in retired.iterrows():
            dd = row.get("delist_date", None)
            if dd is not None and pd.Timestamp(dd) < min_year_cutoff:
                pre_2018_delisted.append(str(dd))

    return {
        "retired_coverage_pass": coverage_pass,
        "coverage_ratio": round(covered_ratio, 4),
        "n_retired": n_retired,
        "n_fully_covered": fully_covered,
        "n_missing": partially_covered,
        "min_coverage_ratio": min_coverage_ratio,
        "missing_details": missing_details[:10],
        "pre_2018_delist_count": len(pre_2018_delisted),
        "note": "PASS"
        if coverage_pass
        else f"FAIL: {covered_ratio:.1%} < {min_coverage_ratio:.0%}",
    }
