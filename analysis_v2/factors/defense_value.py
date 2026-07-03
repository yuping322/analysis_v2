"""
估值因子 — 来自 evaluate_defense_alpha_theme.py add_defense_quality

因子:
    - value_earnings_yield: 1/PE (E/P)
    - value_book_to_price: 1/PB (B/P)
    - value_pb_raw: log(PB)
    - value_ps_inv: 1/PS
    - value_pcf_inv: 1/PCF
    - value_composite: 等权排名合成

依赖:
    - PE, PB, PS, PCF 数据从 stock_valuation 加载
    - market_data/daily/stock_valuation/date=*/*.parquet
"""

from __future__ import annotations

import logging
import pathlib

import numpy as np
import pandas as pd

from ..core.config import FACTOR_CACHE_DIR, WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

_VALUATION_DIR = FACTOR_CACHE_DIR.parent / "market_data" / "daily" / "stock_valuation"


def _load_valuation_panel(
    symbol: str,
    col: str,
    end_date: str | None = None,
    count: int = 500,
) -> pd.Series | None:
    """从 stock_valuation parquet 分区加载单个 symbol 的估值序列。"""
    from pathlib import Path
    base = Path(_VALUATION_DIR)
    if not base.exists():
        return None
    dirs = sorted([d for d in base.glob("date=*")])
    if end_date:
        dirs = [d for d in dirs if d.name.split("=")[1] <= end_date]
    dirs = dirs[-count:] if len(dirs) > count else dirs
    if not dirs:
        return None
    rows = []
    sym = symbol.lower().strip()
    for d in dirs:
        date_str = d.name.split("=")[1]
        for fn in ("data.parquet", "part_0000.parquet", "data_0.parquet"):
            fpath = d / fn
            if fpath.exists():
                try:
                    df = pd.read_parquet(fpath, columns=["symbol", col])
                    sub = df[df["symbol"].str.lower().str.strip() == sym]
                    if not sub.empty:
                        rows.append({"date": date_str, col: sub.iloc[0][col]})
                except Exception:
                    pass
                break
    if not rows:
        return None
    result = pd.DataFrame(rows).set_index("date").sort_index()[col]
    result.index = pd.to_datetime(result.index)
    return result


# ── 1. value_earnings_yield: 1/PE (E/P) ─────────────────────


@FactorRegistry.register("value_earnings_yield", aliases=["VALUE_EARNINGS_YIELD", "EP"])
class ValueEarningsYieldFactor(FactorBase):
    """E/P 比率 — 1/PE，盈利收益率。"""

    name = "value_earnings_yield"
    category = "defense_value"
    description = "盈利收益率 — 1/PE"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        pe = _load_valuation_panel(symbol, "pe_ratio", end_date=end_date, count=count or 250)
        if pe is None or pe.empty:
            return pd.Series(dtype=float)
        result = 1.0 / pe.clip(lower=1e-10).replace([np.inf, -np.inf, 0], np.nan)
        return _trim_result(result, count)


# ── 2. value_book_to_price: 1/PB ──────────────────────────────


@FactorRegistry.register("value_book_to_price", aliases=["VALUE_BOOK_TO_PRICE", "BP"])
class ValueBookToPriceFactor(FactorBase):
    """B/P 比率 — 1/PB，市净率倒数。"""

    name = "value_book_to_price"
    category = "defense_value"
    description = "市净率倒数 — 1/PB"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        pb = _load_valuation_panel(symbol, "pb_ratio", end_date=end_date, count=count or 250)
        if pb is None or pb.empty:
            return pd.Series(dtype=float)
        result = 1.0 / pb.replace(0, np.nan)
        return _trim_result(result, count)


# ── 3. value_pb_raw: log(PB) ──────────────────────────────────


@FactorRegistry.register("value_pb_raw", aliases=["VALUE_PB_RAW"])
class ValuePbRawFactor(FactorBase):
    """log(PB) — 对数市净率。"""

    name = "value_pb_raw"
    category = "defense_value"
    description = "对数市净率 — log(PB)"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        pb = _load_valuation_panel(symbol, "pb_ratio", end_date=end_date, count=count or 250)
        if pb is None or pb.empty:
            return pd.Series(dtype=float)
        result = np.log(pb.replace(0, np.nan).clip(lower=1))
        return _trim_result(result, count)


# ── 4. value_ps_inv: 1/PS ─────────────────────────────────────


@FactorRegistry.register("value_ps_inv", aliases=["VALUE_PS_INV"])
class ValuePsInvFactor(FactorBase):
    """市销率倒数 — 1/PS。"""

    name = "value_ps_inv"
    category = "defense_value"
    description = "市销率倒数 — 1/PS"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        ps = _load_valuation_panel(symbol, "ps_ratio", end_date=end_date, count=count or 250)
        if ps is None or ps.empty:
            return pd.Series(dtype=float)
        result = 1.0 / ps.replace(0, np.nan)
        return _trim_result(result, count)


# ── 5. value_pcf_inv: 1/PCF ───────────────────────────────────


@FactorRegistry.register("value_pcf_inv", aliases=["VALUE_PCF_INV"])
class ValuePcfInvFactor(FactorBase):
    """市现率倒数 — 1/PCF。"""

    name = "value_pcf_inv"
    category = "defense_value"
    description = "市现率倒数 — 1/PCF"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        pcf = _load_valuation_panel(symbol, "pcf_ratio", end_date=end_date, count=count or 250)
        if pcf is None or pcf.empty:
            return pd.Series(dtype=float)
        result = 1.0 / pcf.replace(0, np.nan)
        return _trim_result(result, count)


# ── 6. value_composite: 等权排名合成 ─────────────────────────


@FactorRegistry.register("value_composite", aliases=["VALUE_COMPOSITE"])
class ValueCompositeFactor(FactorBase):
    """综合估值得分 — 等权平均各估值因子的百分位排名。

    注: 这是一个跨截面因子，compute() 返回单个股票的截面排名。
        实际使用中推荐使用 compute_batch() 获取完整面板。
    """

    name = "value_composite"
    category = "defense_value"
    description = "综合估值得分 — 等权排名合成"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        # 逐只股票的估值排名在截面有意义，这里做合理近似
        count = kwargs.get("count") or 250
        val_factors = []
        for col, name in [("pe_ratio", "ep"), ("pb_ratio", "bp"),
                          ("ps_ratio", "sp"), ("pcf_ratio", "cfp")]:
            s = _load_valuation_panel(symbol, col, end_date=end_date, count=count)
            if s is not None and not s.empty:
                if col == "pe_ratio":
                    s = 1.0 / s.clip(lower=1e-10).replace([np.inf, -np.inf, 0], np.nan)
                elif col in ("pb_ratio", "ps_ratio", "pcf_ratio"):
                    s = 1.0 / s.replace(0, np.nan)
                val_factors.append(s)
        if len(val_factors) < 2:
            return pd.Series(dtype=float)
        combined = pd.concat(val_factors, axis=1).mean(axis=1)
        return _trim_result(combined, count)




# ── Panel computation function ─────────────────────────────


def compute_value_panels(
    pe: pd.DataFrame | None = None,
    pb: pd.DataFrame | None = None,
    ps: pd.DataFrame | None = None,
    pcf: pd.DataFrame | None = None,
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """全量计算估值因子面板，返回 {name: panel}

    匹配 evaluate_defense_alpha_theme.add_defense_quality 的估值部分。
    需要外部传入 PE/PB/PS/PCF 面板数据（如 stock_valuation 面板）。
    """
    panels: dict[str, pd.DataFrame] = {}

    if pe is not None and not pe.empty:
        panels["value_earnings_yield"] = 1.0 / pe.clip(lower=1e-10).replace(
            [np.inf, -np.inf, 0], np.nan)
    if pb is not None and not pb.empty:
        panels["value_book_to_price"] = 1.0 / pb.replace(0, np.nan)
        panels["value_pb_raw"] = np.log(pb.replace(0, np.nan).clip(lower=1))
    if ps is not None and not ps.empty:
        panels["value_ps_inv"] = 1.0 / ps.replace(0, np.nan)
    if pcf is not None and not pcf.empty:
        panels["value_pcf_inv"] = 1.0 / pcf.replace(0, np.nan)

    # 综合估值得分
    val_cols = [k for k in ["value_earnings_yield", "value_book_to_price",
                            "value_ps_inv", "value_pcf_inv"] if k in panels]
    if len(val_cols) >= 2:
        val_ranked = pd.concat(
            [panels[k].rank(axis=1, pct=True) for k in val_cols],
            axis=1, keys=val_cols
        )
        panels["value_composite"] = val_ranked.T.groupby(level=0).mean().T

    return panels


class ValueBatch:
    """Batch computation wrapper for value panels."""
    _compute_panels = staticmethod(compute_value_panels)
