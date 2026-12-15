"""
市场宽度因子 — 涨停计数 + HS300 宽度 + 经典广度指标(ADR/TRIN/McClellan)

因子:
    - zt_count_full_a: 全A涨停家数（当日 close >= high_limit*0.995，排除688/4/8/3开头）
    - hs300_breadth: HS300成分中收盘价≥MA20的比例 (0-1)
    - adv_decl_ratio: 涨跌家数比 (advances/declines)
    - adv_decl_line: 涨跌家数线 (A/D Line, 净上涨家数累积)
    - trin: Arms指数(TRIN) — (涨跌家数比)/(涨跌成交量比)
    - mcclellan_osc: 麦克莱伦摆动指标 — EMA19(净上涨家数)-EMA39(净上涨家数)
    - mcclellan_summ: 麦克莱伦累积指标 — mcclellan_osc 的累积和

依赖:
    - market_data: close, high_limit, volume
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..core import FactorCache
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


def _is_old_prefix(symbol: str) -> bool:
    return symbol[:1] in ("4", "8") or (
        symbol[:1] == "3" and not symbol.startswith("30")
    )


def calc_zt_count(close: pd.Series, high_limit: pd.Series) -> int:
    valid = [
        c
        for c in close.index
        if c in high_limit.index and not c.startswith("688") and not _is_old_prefix(c)
    ]
    if not valid:
        return 0
    c = close[valid]
    h = high_limit[valid]
    return int((c >= h * 0.995).sum())


@FactorRegistry.register("zt_count_full_a", aliases=["ZT_COUNT_FULL_A"])
class ZtCountFullAFactor(FactorBase):
    """全A涨停家数 — close>=high*0.995 的股票数（排除688/4/8/3前缀）"""

    name = "zt_count_full_a"
    category = "market_breadth"
    description = "全A涨停家数"
    min_history = 20
    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        cache = FactorCache()
        ohlcv = cache.load_market_panel(
            start_date or "2018-01-01",
            end_date or "2025-12-31",
            columns=["close", "high_limit"],
        )
        close = ohlcv.get("close", pd.DataFrame())
        high_limit = ohlcv.get("high_limit", pd.DataFrame())
        if close.empty or high_limit.empty:
            return pd.DataFrame()
        counts = []
        for dt in close.index:
            c = close.loc[dt].dropna()
            h = high_limit.loc[dt] if dt in high_limit.index else pd.Series(dtype=float)
            counts.append({"date": dt, "zt_count": calc_zt_count(c, h)})
        result = pd.DataFrame(counts).set_index("date").sort_index()
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result


# ── 经典市场广度指标 (ADR / TRIN / McClellan) ──────────────────


def _load_breadth_base(start_date: str | None, end_date: str | None) -> pd.DataFrame:
    """加载 close/volume 面板，逐日计算涨跌家数与涨跌成交量。

    Returns:
        date-indexed DataFrame，列: advances, declines, adv_vol, decl_vol, net_advances
    """
    from analysis_v2.data.context import DataSourceContext

    close = pd.DataFrame()
    volume = pd.DataFrame()
    ds = DataSourceContext.get_data_source()
    if ds is not None and hasattr(ds, "get_market_panels"):
        try:
            mp = ds.get_market_panels(start=start_date, end=end_date, columns=["close", "volume"])
            if isinstance(mp, dict) and mp.get("close") is not None and not mp["close"].empty:
                close = mp["close"]
                volume = mp.get("volume", pd.DataFrame())
        except Exception:
            pass
    if close.empty:
        cache = FactorCache()
        panels = cache.load_market_panel(
            start_date or "2018-01-01",
            end_date or "2025-12-31",
            columns=["close", "volume"],
        )
        close = panels.get("close", pd.DataFrame())
        volume = panels.get("volume", pd.DataFrame())
    if close.empty:
        return pd.DataFrame()
    rets = close.pct_change()
    up_mask = rets > 0
    down_mask = rets < 0
    rows = []
    for dt in rets.index:
        up = up_mask.loc[dt]
        down = down_mask.loc[dt]
        advances = int(up.sum())
        declines = int(down.sum())
        if not volume.empty and dt in volume.index:
            vol = volume.loc[dt]
            adv_vol = float(vol[up.reindex(vol.index, fill_value=False)].sum())
            decl_vol = float(vol[down.reindex(vol.index, fill_value=False)].sum())
        else:
            adv_vol = float("nan")
            decl_vol = float("nan")
        rows.append(
            {
                "date": dt,
                "advances": advances,
                "declines": declines,
                "adv_vol": adv_vol,
                "decl_vol": decl_vol,
                "net_advances": advances - declines,
            }
        )
    result = pd.DataFrame(rows).set_index("date").sort_index()
    if start_date:
        result = result[result.index >= pd.Timestamp(start_date)]
    return result


@FactorRegistry.register("adv_decl_ratio", aliases=["ADV_DECL_RATIO", "ADR"])
class AdvDeclRatioFactor(FactorBase):
    """涨跌家数比 — 当日上涨家数/下跌家数（全市场）。"""

    name = "adv_decl_ratio"
    category = "market_breadth"
    description = "涨跌家数比(ADR) — advances/declines"
    min_history = 20
    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        base = _load_breadth_base(start_date, end_date)
        if base.empty:
            return pd.DataFrame()
        # 使用 np.nan 替代 pd.NA，避免 nullable 类型跨 dtype 边界时的 NAType 污染
        declines = base["declines"].replace(0, np.nan).astype(float)
        ratio = base["advances"].astype(float) / declines
        return pd.DataFrame({"adv_decl_ratio": ratio.astype(float)})


@FactorRegistry.register("adv_decl_line", aliases=["ADV_DECL_LINE", "AD_LINE"])
class AdvDeclLineFactor(FactorBase):
    """涨跌家数线(A/D Line) — 净上涨家数(advances-declines)的累积和。"""

    name = "adv_decl_line"
    category = "market_breadth"
    description = "涨跌家数线(A/D Line) — 净上涨家数累积和"
    min_history = 20
    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        base = _load_breadth_base(start_date, end_date)
        if base.empty:
            return pd.DataFrame()
        return pd.DataFrame(
            {"adv_decl_line": base["net_advances"].cumsum().astype(float)}
        )


@FactorRegistry.register("trin", aliases=["TRIN", "ARMS_INDEX"])
class TrinFactor(FactorBase):
    """Arms指数(TRIN) — (涨跌家数比)/(涨跌成交量比)。

    TRIN < 1 表示上涨股票承接了更多成交量（强势）；
    TRIN > 1 表示上涨股票成交量不足（弱势，资金更偏向下跌股票）。
    """

    name = "trin"
    category = "market_breadth"
    description = "Arms指数(TRIN) — (涨跌家数比)/(涨跌成交量比)"
    min_history = 20
    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        base = _load_breadth_base(start_date, end_date)
        if base.empty:
            return pd.DataFrame()
        # 使用 np.nan 替代 pd.NA，避免 nullable 类型跨 dtype 边界时的 NAType 污染
        declines = base["declines"].replace(0, np.nan).astype(float)
        decl_vol = base["decl_vol"].replace(0, np.nan).astype(float)
        adr = base["advances"].astype(float) / declines
        vol_ratio = base["adv_vol"].astype(float) / decl_vol
        trin = adr / vol_ratio
        return pd.DataFrame({"trin": trin.astype(float)})


@FactorRegistry.register(
    "mcclellan_osc", aliases=["MCCLELLAN_OSC", "MCCLELLAN_OSCILLATOR"]
)
class McClellanOscillatorFactor(FactorBase):
    """麦克莱伦摆动指标 — EMA19(净上涨家数) - EMA39(净上涨家数)。"""

    name = "mcclellan_osc"
    category = "market_breadth"
    description = "麦克莱伦摆动指标 — EMA19(净上涨家数)-EMA39(净上涨家数)"
    min_history = 60
    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        base = _load_breadth_base(start_date, end_date)
        if base.empty:
            return pd.DataFrame()
        net_adv = base["net_advances"].astype(float)
        osc = (
            net_adv.ewm(span=19, adjust=False).mean()
            - net_adv.ewm(span=39, adjust=False).mean()
        )
        return pd.DataFrame({"mcclellan_osc": osc})


@FactorRegistry.register(
    "mcclellan_summ", aliases=["MCCLELLAN_SUMM", "MCCLELLAN_SUMMATION"]
)
class McClellanSummationFactor(FactorBase):
    """麦克莱伦累积指标(Summation Index) — mcclellan_osc 的累积和。"""

    name = "mcclellan_summ"
    category = "market_breadth"
    description = "麦克莱伦累积指标 — mcclellan_osc累积和"
    min_history = 60
    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        base = _load_breadth_base(start_date, end_date)
        if base.empty:
            return pd.DataFrame()
        net_adv = base["net_advances"].astype(float)
        osc = (
            net_adv.ewm(span=19, adjust=False).mean()
            - net_adv.ewm(span=39, adjust=False).mean()
        )
        return pd.DataFrame({"mcclellan_summ": osc.cumsum()})
