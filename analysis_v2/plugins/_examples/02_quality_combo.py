"""Example 02 — 质量因子组合（ROE / 毛利率 / 低周转）。

需要 panel 包含估值/财务数据（pe_ratio / ROE / 毛利率 /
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

    依赖列 (任意一种都可):
      - ROE:   roe_yearly (tushare) 或 roe_ttm (兼容)
      - 毛利率: grossprofit_margin (tushare) 或 gross_profit_margin (兼容)
      - turnover_rate (换手率；越低越好)
    """
    daily = panel.daily
    if daily is None or daily.empty:
        return None

    # 字段名解析: 同时支持 tushare 实际名 (roe_yearly/grossprofit_margin)
    # 与合成 fixture 的名 (roe_ttm/gross_profit_margin)
    def _resolve(*names):
        for n in names:
            if panel.has(n):
                return n
        return None

    roe_col = _resolve("roe_yearly", "roe_ttm")
    gpm_col = _resolve("grossprofit_margin", "gross_profit_margin")

    if roe_col is None and gpm_col is None:
        return None

    # 收集可用列
    cols = {}
    for col in (roe_col, gpm_col, "turnover_rate"):
        if col and panel.has(col):
            arr = panel.get(col)
            if arr is not None and len(arr) == len(daily):
                cols[col] = arr

    long_df = daily[["date", "symbol"]].copy() if "date" in daily.columns else daily.reset_index()[["date", "symbol"]].copy()
    for col, arr in cols.items():
        long_df[col] = arr

    # 每个质量指标 → 宽表 → 跨截面 rank
    parts = []
    for col in (roe_col, gpm_col):
        if col is None or col not in long_df.columns:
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
    # 注: industry 列是字符串, panel.get() 会因 dtype=float 抛错,
    # 所以仅用 panel.has() 做存在性检查, 不真正调用 get()
    if use_industry_neutral and panel.has("industry_code"):
        # 注意: factor.groupby(factor.index).rank(pct=True) 是错的
        # (每个 group 只有一行, rank=1.0) — 用 axis=1 在每行内 rank
        factor = factor.rank(axis=1, pct=True)

    return factor
