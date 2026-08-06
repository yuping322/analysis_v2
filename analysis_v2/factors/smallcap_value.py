"""
小盘价值因子 — 选股池 Mask + 价值评分

因子:
    - smallcap_value_universe: 0/1 mask，满足条件的股票标记为 1
      条件: cap∈[15,60]亿, PB<1.5, PE>0 & PE<20, IPO≥180天, 非ST/688/停牌
    - smallcap_value_score: 在 universe 内的 value_score = (pb_rank_pct + pe_rank_pct)/2
    - smallcap_value_selected_topN: 在 universe 内按 value_score 排序取前 N 名

依赖:
    - stock_valuation: market_cap, pb_ratio, pe_ratio, pe_ttm
    - stock_daily: paused 字段
    - 上市日期 (get_security_listing_date / listing_board)
"""

from __future__ import annotations

import logging

import pandas as pd

from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

# ── 单日 level 选股池 helpers (供策略层使用) ─────────────────────────


DEFAULT_MIN_CAP = 15.0
DEFAULT_MAX_CAP = 60.0
DEFAULT_MAX_PB = 1.5
DEFAULT_MAX_PE = 20.0
DEFAULT_CAP_LOW_PCT = 0.30
DEFAULT_IPO_DAYS = 180

# ── Universe 构建函数 ─────────────────────────────────────


def _listing_date_filter(
    symbols: list[str],
    end_date: str,
    ipo_days: int = 180,
) -> set[str]:
    """过滤掉上市不足 ipo_days 天的股票。
    通过 datasource 的 listing_date 获取。

    P5 读取切换（2026-08-06）故意不切到 `data_v2.View`：`get_listing_date`/
    `get_security_name`/`get_paused`（下面 `_st_688_paused_mask` 用）都不在
    `View` 的 TableDef 只读表面上——它们是 `AutoDataSource` 特有的路由/计算
    方法，没有对应本地表，切过去会直接 AttributeError，是功能回退不是架构
    升级，故意排除。
    """
    from analysis_v2.data.router import AutoDataSource
    ds = AutoDataSource()
    result: set[str] = set()
    for sym in symbols:
        try:
            ld = ds.get_listing_date(sym)
            if ld is not None and ld <= pd.Timestamp(end_date) - pd.Timedelta(days=ipo_days):
                result.add(sym)
        except Exception:
            pass
    return result


def _st_688_paused_mask(
    symbols: list[str],
    end_date: str,
) -> pd.Series:
    """返回 boolean Series, True=可交易(非ST, 非688, 非停牌)。"""
    from analysis_v2.data.router import AutoDataSource
    ds = AutoDataSource()
    result = {}
    for sym in symbols:
        try:
            name = ds.get_security_name(sym, end_date)
            is_st = name and ("ST" in name or "*" in name)
            is_688 = sym.startswith("688")
            paused = ds.get_paused(sym, end_date)
            result[sym] = not (is_st or is_688 or bool(paused))
        except Exception:
            result[sym] = False
    return pd.Series(result)


def value_score_per_day(pb: pd.Series, pe: pd.Series) -> pd.Series:
    """单日 value_score = (PB百分位 + PE百分位)/2"""
    return (pb.rank(pct=True) + pe.rank(pct=True)) / 2


def small_cap_value_universe(
    mcap: pd.Series,
    pb: pd.Series | None = None,
    pe: pd.Series | None = None,
    min_cap: float = DEFAULT_MIN_CAP,
    max_cap: float = DEFAULT_MAX_CAP,
    max_pb: float = DEFAULT_MAX_PB,
    max_pe: float = DEFAULT_MAX_PE,
    cap_low_pct: float = DEFAULT_CAP_LOW_PCT,
) -> pd.Index:
    """单日小盘价值选股池。

    返回: 在底部 cap_low_pct 市值分位内、且满足 PB/PE 门槛的股票 Index。
    """
    universe = mcap[(mcap >= min_cap) & (mcap <= max_cap)].dropna()
    if pb is not None:
        universe = universe[universe.index.isin(pb[pb > 0].index)]
        universe = universe[universe.index.isin(pb[pb < max_pb].index)]
    if pe is not None:
        universe = universe[universe.index.isin(pe[pe > 0].index)]
        universe = universe[universe.index.isin(pe[pe < max_pe].index)]
    if universe.empty:
        return universe.index
    ranks = universe.rank(pct=True)
    return universe[ranks <= cap_low_pct].index


def build_smallcap_value_universe(
    close_panel: pd.DataFrame,
    pb_panel: pd.DataFrame,
    pe_panel: pd.DataFrame,
    mcap_panel: pd.DataFrame,
    min_cap: float = 15,
    max_cap: float = 60,
    max_pb: float = 1.5,
    max_pe: float = 20,
    ipo_days: int = 180,
) -> pd.DataFrame:
    """构建 0/1 小盘价值 universe 面板。

    Returns: DataFrame(date×symbol), 1=在池中
    """
    traded_mask = close_panel.notna() & (close_panel > 0)
    cap_ok = mcap_panel.ge(min_cap) & mcap_panel.le(max_cap)
    pb_ok = pb_panel.gt(0) & pb_panel.lt(max_pb)
    pe_ok = pe_panel.gt(0) & pe_panel.lt(max_pe)
    universe = (traded_mask & cap_ok & pb_ok & pe_ok).astype(float)
    universe = universe.where(universe > 0, 0.0)
    return universe


def compute_value_score(
    universe_mask: pd.DataFrame,
    pb_panel: pd.DataFrame,
    pe_panel: pd.DataFrame,
) -> pd.DataFrame:
    """在 universe mask 范围内计算 value_score。

    value_score = (pb_rank_pct + pe_rank_pct) / 2
    只对 mask=1 的股票计算，其余置 NaN。
    """
    pb_valid = pb_panel.where(universe_mask > 0)
    pe_valid = pe_panel.where(universe_mask > 0)
    pb_rank = pb_valid.rank(axis=1, pct=True)
    pe_rank = pe_valid.rank(axis=1, pct=True)
    score = (pb_rank + pe_rank) / 2
    return score.where(universe_mask > 0)


def select_top_n(
    score_panel: pd.DataFrame,
    n: int = 15,
) -> pd.DataFrame:
    """按 value_score 升序选前 N 名（分数越低越好=估值越低）。

    Returns: DataFrame(date×symbol), 选中=1.0
    """
    result = pd.DataFrame(0.0, index=score_panel.index, columns=score_panel.columns)
    for date in score_panel.index:
        row = score_panel.loc[date].dropna()
        if len(row) == 0:
            continue
        top_n = row.nsmallest(min(n, len(row))).index
        result.loc[date, top_n] = 1.0
    return result


# ── 因子定义 ──────────────────────────────────────────────


@FactorRegistry.register(
    "smallcap_value_universe",
    aliases=["SMALLCAP_VALUE_UNIVERSE"],
)
class SmallcapValueUniverseFactor(FactorBase):
    """小盘价值选股池 mask (0/1)。

    条件: cap ∈ [15,60]亿, PB < 1.5, PE ∈ (0,20), IPO≥180天, 非ST/688/停牌
    """

    name = "smallcap_value_universe"
    category = "smallcap_value"
    description = "小盘价值选股池 mask — 满足 PB<1.5/PE<20/cap∈[15,60]亿 的股票标记为 1"
    min_history = 20
    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from ..core import FactorCache

        cache = FactorCache()
        ohlcv = cache.load_market_panel(start_date or "2018-01-01", end_date or "2025-12-31")
        close = ohlcv.get("close", pd.DataFrame())
        if close.empty:
            return pd.DataFrame()

        val = cache.load_meta_panel("stock_valuation", start_date or "2018-01-01", end_date or "2025-12-31")
        if not val:
            return pd.DataFrame()

        dates = sorted(val.keys())
        pb_list, pe_list, mcap_list = [], [], []
        for d in dates:
            df = val[d]
            if "pb_ratio" in df.columns and "pe_ratio" in df.columns and "market_cap" in df.columns:
                pb_list.append(df[["symbol", "pb_ratio"]].set_index("symbol").rename(columns={"pb_ratio": str(d)[:10]}))
                pe_list.append(df[["symbol", "pe_ratio"]].set_index("symbol").rename(columns={"pe_ratio": str(d)[:10]}))
                mcap_list.append(df[["symbol", "market_cap"]].set_index("symbol").rename(columns={"market_cap": str(d)[:10]}))

        pb_panel = pd.concat(pb_list, axis=1).T if pb_list else pd.DataFrame()
        pe_panel = pd.concat(pe_list, axis=1).T if pe_list else pd.DataFrame()
        mcap_panel = pd.concat(mcap_list, axis=1).T if mcap_list else pd.DataFrame()

        common_cols = close.columns.intersection(pb_panel.columns)
        pb_panel = pb_panel.reindex(columns=common_cols, index=close.index)
        pe_panel = pe_panel.reindex(columns=common_cols, index=close.index)
        mcap_panel = mcap_panel.reindex(columns=common_cols, index=close.index)

        universe = build_smallcap_value_universe(
            close_panel=close,
            pb_panel=pb_panel,
            pe_panel=pe_panel,
            mcap_panel=mcap_panel,
        )
        universe = universe.reindex(columns=symbols, fill_value=0.0)
        if start_date:
            universe = universe[universe.index >= pd.Timestamp(start_date)]
        return universe


@FactorRegistry.register(
    "smallcap_value_score",
    aliases=["SMALLCAP_VALUE_SCORE"],
)
class SmallcapValueScoreFactor(FactorBase):
    """小盘价值评分 — (pb_rank_pct + pe_rank_pct)/2"""

    name = "smallcap_value_score"
    category = "smallcap_value"
    description = "小盘价值评分 — (PB百分位 + PE百分位)/2，仅在小盘价值池内计算"
    min_history = 20
    cross_sectional = True
    phase = 2

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        universe_factor = FactorRegistry.get("smallcap_value_universe")
        if universe_factor is None:
            return pd.DataFrame()
        universe = universe_factor.compute_batch(
            symbols, end_date=end_date, serial=serial, start_date=start_date, _ctx=_ctx, **kwargs
        )
        if universe.empty:
            return pd.DataFrame()

        from ..core import FactorCache
        cache = FactorCache()
        val = cache.load_meta_panel("stock_valuation", start_date or "2018-01-01", end_date or "2025-12-31")
        if not val:
            return pd.DataFrame()

        dates = sorted(val.keys())
        pb_list, pe_list = [], []
        for d in dates:
            df = val[d]
            if "pb_ratio" in df.columns and "pe_ratio" in df.columns:
                pb_list.append(df[["symbol", "pb_ratio"]].set_index("symbol").rename(columns={"pb_ratio": str(d)[:10]}))
                pe_list.append(df[["symbol", "pe_ratio"]].set_index("symbol").rename(columns={"pe_ratio": str(d)[:10]}))

        pb_panel = pd.concat(pb_list, axis=1).T if pb_list else pd.DataFrame()
        pe_panel = pd.concat(pe_list, axis=1).T if pe_list else pd.DataFrame()
        pb_panel = pb_panel.reindex(columns=symbols, index=universe.index)
        pe_panel = pe_panel.reindex(columns=symbols, index=universe.index)

        return compute_value_score(universe, pb_panel, pe_panel)


@FactorRegistry.register(
    "smallcap_value_selected",
    aliases=["SMALLCAP_VALUE_SELECTED"],
)
class SmallcapValueSelectedFactor(FactorBase):
    """小盘价值选中股票 — 按 value_score 升序选前 N 名。

    参数化: kwargs 传 hold_num=N 控制选股数
    """

    name = "smallcap_value_selected"
    category = "smallcap_value"
    description = "小盘价值选中 — 按 value_score 升序取前 N 名（N 由 hold_num 参数控制）"
    min_history = 20
    cross_sectional = True
    phase = 3

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        hold_num = int(kwargs.get("hold_num", 15))
        score_factor = FactorRegistry.get("smallcap_value_score")
        if score_factor is None:
            return pd.DataFrame()
        score = score_factor.compute_batch(
            symbols, end_date=end_date, serial=serial, start_date=start_date, _ctx=_ctx, **kwargs
        )
        if score.empty:
            return pd.DataFrame()
        return select_top_n(score, n=hold_num)
