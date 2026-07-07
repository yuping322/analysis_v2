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

from analysis_v2.factors.base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

__all__ = [
    "PBRatioFactor",
    "PERatioFactor",
    "MarketCapFactor",
    "CirculatingMarketCapFactor",
    "DvTtmFactor",
    "DvRatioFactor",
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
    """批量读取 stock_valuation 面板。"""
    from pathlib import Path
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    base = FACTOR_CACHE_DIR.parent / "market_data" / "daily" / "stock_valuation"
    if not base.exists():
        return {}
    dirs = sorted(base.glob("date=*"))
    if end_date:
        dirs = [d for d in dirs if d.name.split("=", 1)[1] <= end_date]
    dirs = dirs[-count:] if count and len(dirs) > count else dirs
    if not dirs:
        return {}
    records = []
    for d in dirs:
        date_str = d.name.split("=", 1)[1]
        for fn in ("data.parquet", "part_0000.parquet", "data_0.parquet"):
            fp = d / fn
            if fp.exists():
                try:
                    df = pd.read_parquet(
                        fp,
                        columns=list(_VALUATION_COLUMNS.keys()) + ["symbol"],
                    )
                    df["date"] = pd.Timestamp(date_str)
                    records.append(df)
                except Exception:
                    pass
                break
    if not records:
        return {}
    raw = pd.concat(records, ignore_index=True)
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


@FactorRegistry.register("pb_ratio", aliases=["PB"])
class PBRatioFactor(FactorBase):
    name = "pb_ratio"
    category = "valuation"
    description = "市净率（来自 stock_valuation 面板）"
    min_history = 5

    def compute(self, symbol, end_date=None, **kwargs):
        return _load_single_series(symbol, "pb_ratio", end_date, kwargs.get("count"))


@FactorRegistry.register("pe_ratio", aliases=["PE"])
class PERatioFactor(FactorBase):
    name = "pe_ratio"
    category = "valuation"
    description = "市盈率（来自 stock_valuation 面板）"
    min_history = 5

    def compute(self, symbol, end_date=None, **kwargs):
        return _load_single_series(symbol, "pe_ratio", end_date, kwargs.get("count"))


@FactorRegistry.register("market_cap", aliases=["MCAP", "市值"])
class MarketCapFactor(FactorBase):
    name = "market_cap"
    category = "valuation"
    description = "总市值（亿元，来自 stock_valuation 面板）"
    min_history = 5

    def compute(self, symbol, end_date=None, **kwargs):
        return _load_single_series(symbol, "market_cap", end_date, kwargs.get("count"), div_1e8=True)


@FactorRegistry.register("circulating_market_cap", aliases=["CMCAP", "流通市值"])
class CirculatingMarketCapFactor(FactorBase):
    name = "circulating_market_cap"
    category = "valuation"
    description = "流通市值（亿元，来自 stock_valuation 面板）"
    min_history = 5

    def compute(self, symbol, end_date=None, **kwargs):
        return _load_single_series(symbol, "circulating_market_cap", end_date, kwargs.get("count"), div_1e8=True)


@FactorRegistry.register("dv_ttm", aliases=["DIV_YIELD_TTM", "股息率TTM"])
class DvTtmFactor(FactorBase):
    name = "dv_ttm"
    category = "valuation"
    description = "股息率 TTM（%，来自 stock_valuation 面板）"
    min_history = 5

    def compute(self, symbol, end_date=None, **kwargs):
        return _load_single_series(symbol, "dv_ttm", end_date, kwargs.get("count"))


@FactorRegistry.register("dv_ratio", aliases=["DIV_RATIO"])
class DvRatioFactor(FactorBase):
    name = "dv_ratio"
    category = "valuation"
    description = "股息率（raw，来自 stock_valuation 面板）"
    min_history = 5

    def compute(self, symbol, end_date=None, **kwargs):
        return _load_single_series(symbol, "dv_ratio", end_date, kwargs.get("count"))


def _load_single_series(symbol, col, end_date=None, count=500, div_1e8=False):
    """兼容单股票 FactorBase 模式。"""
    from pathlib import Path
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    base = FACTOR_CACHE_DIR.parent / "market_data" / "daily" / "stock_valuation"
    if not base.exists():
        return pd.Series(dtype=float)
    dirs = sorted(base.glob("date=*"))
    if end_date:
        dirs = [d for d in dirs if d.name.split("=", 1)[1] <= end_date]
    dirs = dirs[-count:] if count and len(dirs) > count else dirs
    if not dirs:
        return pd.Series(dtype=float)
    sym = symbol.lower().strip()
    rows = []
    for d in dirs:
        date_str = d.name.split("=", 1)[1]
        for fn in ("data.parquet", "part_0000.parquet", "data_0.parquet"):
            fp = d / fn
            if fp.exists():
                try:
                    df = pd.read_parquet(fp, columns=["symbol", col])
                    sub = df[df["symbol"].str.lower().str.strip() == sym]
                    if not sub.empty:
                        v = sub.iloc[0][col]
                        if div_1e8 and pd.notna(v):
                            v = v / 1e8
                        rows.append({"date": date_str, col: v})
                except Exception:
                    pass
                break
    if not rows:
        return pd.Series(dtype=float)
    result = pd.DataFrame(rows).set_index("date").sort_index()[col]
    result.index = pd.to_datetime(result.index)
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
    logger.info("computing valuation panels: start=%s end=%s count=%d", start, end, count)
    return _panel_loader(end_date=end, count=count)
