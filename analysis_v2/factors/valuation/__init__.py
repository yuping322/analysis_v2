"""估值因子：PB/PE/市值/股息率的批量 Panel 计算。

与 ``analysis_v2.factors.defense_value`` 不同：
  - defense_value 是 per-symbol FactorBase 计算（每个股票遍历读 Parquet）
  - valuation 包使用 compute_panels() 批量读取 stock_valuation 全量 Parquet，
    返回 {name: DataFrame}，适合 FactorBatchEngine 管道。
  - 同时注册为 FactorRegistry 因子，可通过 FactorCache.get() 缓存访问。

注册的因子:
  pb_ratio                  — 市净率 (raw)
  pe_ratio                  — 市盈率 (raw)
  market_cap                — 总市值 (亿元)
  circulating_market_cap    — 流通市值 (亿元)
  dv_ttm                    — 股息率 TTM (%)
  dv_ratio                  — 股息率 (raw)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.factors.base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

__all__ = [
    "CirculatingMarketCapFactor",
    "DvRatioFactor",
    "DvTtmFactor",
    "MarketCapFactor",
    "PBRatioFactor",
    "PERatioFactor",
    "compute_valuation_panels",
]

# ── 因子注册 ────────────────────────────────────────────

_VALUATION_COLUMNS = {
    "pb_ratio": "pb_ratio",
    "pe_ratio": "pe_ratio",
    "market_cap": "market_cap",
    "circulating_market_cap": "circulating_market_cap",
    "dv_ttm": "dv_ttm",
    "dv_ratio": "dv_ratio",
}


def _panel_loader(end_date, count=500):
    """批量读取 stock_valuation 面板（使用 FactorCache 替代目录扫描）。"""
    cache = FactorCache()
    panels = cache.load_meta_panel("stock_valuation")
    if not panels or isinstance(panels, pd.DataFrame):
        return {}
    sorted_dates = sorted(panels.keys())
    if end_date:
        sorted_dates = [d for d in sorted_dates if d <= end_date]
    sorted_dates = (
        sorted_dates[-count:] if count and len(sorted_dates) > count else sorted_dates
    )
    all_rows = []
    for date_str in sorted_dates:
        df = panels[date_str]
        if df.empty:
            continue
        df = df.copy()
        df["date"] = date_str
        all_rows.append(df)
    if not all_rows:
        return {}
    raw = pd.concat(all_rows, ignore_index=True)
    raw["symbol"] = raw["symbol"].astype(str).str.lower()
    panels = {}
    for col, name in _VALUATION_COLUMNS.items():
        p = raw.pivot_table(index="date", columns="symbol", values=col, aggfunc="first")
        p = p.apply(pd.to_numeric, errors="coerce").sort_index()
        # market_cap 转亿元
        if col in ("market_cap", "circulating_market_cap") and not p.empty:
            if p.max(numeric_only=True).max() > 1e6:
                p = p / 1e8
        panels[name] = p
    return panels


# ── FactorBase 子类（发现 + Cache 兼容） ────────────────


# ── 因子已由 style_value / defense_dividend 注册 ─────────────────────
# pb_ratio     → style_value.PBRatioFactor
# pe_ratio     → style_value.PERatioFactor
# market_cap   → style_value.MarketCapFactor
# dv_ttm       → defense_dividend.dividend_yield_ttm
# dv_ratio     → defense_dividend.dividend_yield_trailing
#
# 本包只提供 compute_valuation_panels() 批量面板函数。
# 别名已由原注册模块自带，不需要重复注册。


def _load_single_series(symbol, col, end_date=None, count=500, div_1e8=False):
    """兼容单股票 FactorBase 模式（使用 FactorCache.get 替代目录扫描）。"""
    cache = FactorCache()
    end = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
    panel = cache.get(col, "2000-01-01", end, ffill_days=0, ohlcv_fallback=False)
    if panel.empty:
        return pd.Series(dtype=float)
    sym = symbol.lower().strip()
    sym_cols = [c for c in panel.columns if c.lower().strip() == sym]
    if not sym_cols:
        return pd.Series(dtype=float)
    result = panel[sym_cols[0]].dropna()
    if div_1e8:
        result = result / 1e8
    if count and len(result) > count:
        result = result.iloc[-count:]
    return result


# ── 批量面板计算（FactorBatchEngine 管道入口） ─────────


def compute_valuation_panels(
    start: str | None = None,
    end: str | None = None,
    count: int = 500,
) -> dict[str, pd.DataFrame]:
    """批量计算估值因子面板，返回 {name: DataFrame(date×symbol)}。

    等价于 FactorCache.get_many(['pb_ratio','pe_ratio',...]) 的底层实现，
    直接读 stock_valuation。
    """
    logger.info(
        "computing valuation panels: start=%s end=%s count=%d", start, end, count
    )
    return _panel_loader(end_date=end, count=count)
