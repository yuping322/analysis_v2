"""Example 02 — 质量因子组合（ROE / GPM / 低周转）。

需要 panel 包含估值/财务数据（pe_ratio / roe / gross_profit_margin /
turnover_rate）。如果 panel 缺少这些列，返回 None（不产出）。

输出：宽表因子 (date × symbol)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.mining.controllib import (
    long_to_wide, cs_rank, zscore, neutralize_cross_section,
)
from analysis_v2.mining.plugin import register_plugin


@register_plugin(
    "ex_quality_combo",
    direction="00_examples",
    description="ROE / 毛利率 / 低周转 三因子等权组合",
    use_industry_neutral=True,
)
def produce(panel, use_industry_neutral: bool = True):
    """质量因子组合。

    依赖列：
      - roe_ttm          (净资产收益率 TTM)
      - gross_profit_margin (毛利率 TTM)
      - turnover_rate    (换手率；越低越好)
    """
    daily = panel.daily
    if daily is None or daily.empty:
        return None

    # 必须至少有一个基本面列（roe / gpm），turnover_rate 是次要的
    has_fundamental = panel.has("roe_ttm") or panel.has("gross_profit_margin")
    if not has_fundamental:
        return None

    # 收集可用列
    cols = {}
    for col in ("roe_ttm", "gross_profit_margin", "turnover_rate"):
        if panel.has(col):
            arr = panel.get(col)
            if arr is not None and len(arr) == len(daily):
                cols[col] = arr

    long_df = daily[["date", "symbol"]].copy() if "date" in daily.columns else daily.reset_index()[["date", "symbol"]].copy()
    for col, arr in cols.items():
        long_df[col] = arr

    # 每个质量指标 → 宽表 → 跨截面 rank
    parts = []
    for col in ("roe_ttm", "gross_profit_margin"):
        if col not in long_df.columns:
            continue
        wide = long_to_wide(long_df, col)
        if wide is None or wide.empty:
            continue
        ranked = cs_rank(wide)
        parts.append(ranked)
    # 低换手 = 看好（反向 rank）
    if "turnover_rate" in long_df.columns:
        wide_to = long_to_wide(long_df, "turnover_rate")
        if wide_to is not None and not wide_to.empty:
            parts.append(-cs_rank(wide_to))

    if not parts:
        return None

    factor = sum(parts) / len(parts)

    # 行业中性化（如果 panel 提供 industry）
    if use_industry_neutral and panel.has("industry_code"):
        industry = panel.get("industry_code")
        if industry is not None:
            # 简化为按日 rank-标准化（不引入额外依赖）
            factor = factor.groupby(factor.index).rank(pct=True)

    return factor
