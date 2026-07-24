"""
行业轮动与板块因子 — 来自 evaluate_defense_alpha_theme.py

Sector Rotation:
    - sector_rotation_strength: 行业轮动强度
    - sector_rotation_ma20: 轮动强度 MA
    - sector_mom_spread_5/20/60: 行业动量离散度
    - sector_breadth_20/60: 行业动量广度
    - sector_hhi_20/60: 行业集中度

Industry Factors:
    - ind_momentum_5/20/60: 行业等权中位数动量
    - ind_adjusted_mom_5/20/60: 个股收益减行业中位数
    - ind_breadth_20/60: 行业内正收益股票占比
    - ind_rotation_5/20: 行业排名变化

依赖:
    - market_data/daily/industry_daily: 行业指数日线
    - market_data/meta/industry: 股票→行业映射
"""

from __future__ import annotations

import logging
<<<<<<< Updated upstream
=======
import time
>>>>>>> Stashed changes

import pandas as pd

from ..core import FactorCache
from ..core.config import FACTOR_CACHE_DIR, MARKET_DATA_DIR
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry
from .defense_panel_base import load_industry_close_panel

logger = logging.getLogger(__name__)

<<<<<<< Updated upstream
# 走配置常量，禁止 FACTOR_CACHE_DIR.parent 拼接路径
_META_INDUSTRY_DIR = MARKET_DATA_DIR / "meta" / "industry"
_INDUSTRY_DAILY_DIR = MARKET_DATA_DIR / "daily" / "industry_daily"


def _load_industry_map() -> dict[str, str] | None:
    """加载最新的 stock→industry 映射。"""
    try:
        cache = FactorCache()
        meta = cache.load_meta_panel("industry")
        if meta is None or meta.empty or "industry_l1" not in meta.columns:
            return None
        return dict(zip(meta["symbol"].str.lower(), meta["industry_l1"]))
=======

def _load_industry_map() -> dict[str, str] | None:
    """加载最新的 stock→industry 映射（走 FactorCache）。"""
    try:
        from analysis_v2.core.factor_cache import FactorCache
        cache = FactorCache()
        df = cache.load_meta_panel("industry")
        if df is None or df.empty:
            return None
        return df.set_index("symbol")["industry_l1"].to_dict()
>>>>>>> Stashed changes
    except Exception:
        return None


def _load_industry_daily(
    start_date: str | None,
    end_date: str | None,
    count: int = 250,
) -> pd.DataFrame | None:
<<<<<<< Updated upstream
    """加载行业指数日线 close panel。"""
    parent = str(FACTOR_CACHE_DIR.parent)
    sd = start_date or "2000-01-01"
    ed = end_date or "2030-12-31"
    return load_industry_close_panel(parent, sd, ed)
=======
    """加载行业指数日线 close panel（走 EventLive）。"""
    from analysis_v2.data.event_live import load_event_panel
    panel = load_event_panel(
        "industry_daily",
        start_date=start_date,
        end_date=end_date,
        columns=["industry_code", "close"],
    )
    if panel is None or panel.empty:
        return None
    pivot = panel.pivot_table(index="date", columns="industry_code", values="close", aggfunc="first")
    pivot = pivot.sort_index().astype(float)
    if not isinstance(pivot.index, pd.DatetimeIndex):
        pivot.index = pd.to_datetime(pivot.index)
    return pivot
>>>>>>> Stashed changes


# ── Sector Rotation 行业轮动 ──────────────────────────────────


@FactorRegistry.register(
    "sector_rotation_strength", aliases=["SECTOR_ROTATION_STRENGTH"]
)
class SectorRotationStrengthFactor(FactorBase):
    """行业轮动强度 — 行业收益的横截面标准差。

    高值表示行业分化大，轮动强。
    """

    name = "sector_rotation_strength"
    category = "defense_sector"
    description = "行业轮动强度 — 行业收益标准差"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        logger.debug(
            f"sector_rotation_strength requires cross-sectional industry data; {symbol} returns NaN"
        )
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), count).index
        )


@FactorRegistry.register("sector_rotation_ma20", aliases=["SECTOR_ROTATION_MA20"])
class SectorRotationMa20Factor(FactorBase):
    """行业轮动强度 20日 MA。"""

    name = "sector_rotation_ma20"
    category = "defense_sector"
    description = "行业轮动强度 — 20日 MA"
    min_history = 60

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), count).index
        )


@FactorRegistry.register("sector_mom_spread_5", aliases=["SECTOR_MOM_SPREAD_5"])
class SectorMomSpread5Factor(FactorBase):
    """行业动量离散度 (5日)。"""

    name = "sector_mom_spread_5"
    category = "defense_sector"
    description = "行业动量离散度 — 5日"
    min_history = 25

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("sector_mom_spread_20", aliases=["SECTOR_MOM_SPREAD_20"])
class SectorMomSpread20Factor(FactorBase):
    """行业动量离散度 (20日)。"""

    name = "sector_mom_spread_20"
    category = "defense_sector"
    description = "行业动量离散度 — 20日"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("sector_mom_spread_60", aliases=["SECTOR_MOM_SPREAD_60"])
class SectorMomSpread60Factor(FactorBase):
    """行业动量离散度 (60日)。"""

    name = "sector_mom_spread_60"
    category = "defense_sector"
    description = "行业动量离散度 — 60日"
    min_history = 120

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("sector_breadth_20", aliases=["SECTOR_BREADTH_20"])
class SectorBreadth20Factor(FactorBase):
    """行业动量广度 (20日) — 正收益行业占比。"""

    name = "sector_breadth_20"
    category = "defense_sector"
    description = "行业动量广度 — 20日"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("sector_breadth_60", aliases=["SECTOR_BREADTH_60"])
class SectorBreadth60Factor(FactorBase):
    """行业动量广度 (60日)。"""

    name = "sector_breadth_60"
    category = "defense_sector"
    description = "行业动量广度 — 60日"
    min_history = 120

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("sector_hhi_20", aliases=["SECTOR_HHI_20"])
class SectorHhi20Factor(FactorBase):
    """行业集中度 HHI (20日)。"""

    name = "sector_hhi_20"
    category = "defense_sector"
    description = "行业集中度 — 20日 HHI"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("sector_hhi_60", aliases=["SECTOR_HHI_60"])
class SectorHhi60Factor(FactorBase):
    """行业集中度 HHI (60日)。"""

    name = "sector_hhi_60"
    category = "defense_sector"
    description = "行业集中度 — 60日 HHI"
    min_history = 120

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


# ── Industry 板块因子 ─────────────────────────────────────────


@FactorRegistry.register("ind_momentum_5", aliases=["IND_MOMENTUM_5"])
class IndMomentum5Factor(FactorBase):
    """行业等权中位数动量 (5日)。"""

    name = "ind_momentum_5"
    category = "defense_sector"
    description = "板块动量 — 5日行业等权中位数"
    min_history = 25

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        logger.debug(
            f"ind_momentum requires cross-sectional data; {symbol} returns NaN"
        )
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("ind_momentum_20", aliases=["IND_MOMENTUM_20"])
class IndMomentum20Factor(FactorBase):
    """行业等权中位数动量 (20日)。"""

    name = "ind_momentum_20"
    category = "defense_sector"
    description = "板块动量 — 20日行业等权中位数"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("ind_momentum_60", aliases=["IND_MOMENTUM_60"])
class IndMomentum60Factor(FactorBase):
    """行业等权中位数动量 (60日)。"""

    name = "ind_momentum_60"
    category = "defense_sector"
    description = "板块动量 — 60日行业等权中位数"
    min_history = 120

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("ind_adjusted_mom_5", aliases=["IND_ADJUSTED_MOM_5"])
class IndAdjustedMom5Factor(FactorBase):
    """个股收益减行业等权中位数 (5日)。"""

    name = "ind_adjusted_mom_5"
    category = "defense_sector"
    description = "板块调整动量 — 个股-行业中位数(5日)"
    min_history = 25

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ind_map = _load_industry_map()
        if ind_map is None:
            return pd.Series(
                dtype=float, index=_trim_result(df["close"].pct_change(), n).index
            )
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("ind_adjusted_mom_20", aliases=["IND_ADJUSTED_MOM_20"])
class IndAdjustedMom20Factor(FactorBase):
    """个股收益减行业等权中位数 (20日)。"""

    name = "ind_adjusted_mom_20"
    category = "defense_sector"
    description = "板块调整动量 — 个股-行业中位数(20日)"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("ind_adjusted_mom_60", aliases=["IND_ADJUSTED_MOM_60"])
class IndAdjustedMom60Factor(FactorBase):
    """个股收益减行业等权中位数 (60日)。"""

    name = "ind_adjusted_mom_60"
    category = "defense_sector"
    description = "板块调整动量 — 个股-行业中位数(60日)"
    min_history = 120

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("ind_breadth_20", aliases=["IND_BREADTH_20"])
class IndBreadth20Factor(FactorBase):
    """行业内正收益股票占比 (20日)。"""

    name = "ind_breadth_20"
    category = "defense_sector"
    description = "板块广度 — 正收益股票占比(20日)"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("ind_breadth_60", aliases=["IND_BREADTH_60"])
class IndBreadth60Factor(FactorBase):
    """行业内正收益股票占比 (60日)。"""

    name = "ind_breadth_60"
    category = "defense_sector"
    description = "板块广度 — 正收益股票占比(60日)"
    min_history = 120

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("ind_rotation_5", aliases=["IND_ROTATION_5"])
class IndRotation5Factor(FactorBase):
    """行业排名变化 (5日) — 行业内排名变动。"""

    name = "ind_rotation_5"
    category = "defense_sector"
    description = "板块轮动 — 行业排名变化(5日)"
    min_history = 25

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )


@FactorRegistry.register("ind_rotation_20", aliases=["IND_ROTATION_20"])
class IndRotation20Factor(FactorBase):
    """行业排名变化 (20日)。"""

    name = "ind_rotation_20"
    category = "defense_sector"
    description = "板块轮动 — 行业排名变化(20日)"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        n = kwargs.get("count") or 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=n, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), n).index
        )
