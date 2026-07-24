"""Defense 因子面板基类 — 共享数据加载与面板计算

<<<<<<< Updated upstream
为 evaluate_defense_alpha_theme.py 中的所有因子提供批量计算支持。
每个域（VPIN/Sentiment/Micro/等）提供 _compute_<domain>_panels() 函数。
FactorBase 子类通过 DefenseBatchFactor 基类调用面板函数。

数据加载统一走 FactorCache / event_live.fetch，禁止直接 pd.read_parquet 遍历分区。
=======
警告：以下 5 个函数已被移除（原实现直接 pd.read_parquet 遍历 Hive 分区，违反 AGENTS.md 规范）：
  - load_event_panel        → 请使用 analysis_v2.data.event_live.load_event_panel
  - load_money_flow_panel   → 请使用 analysis_v2.data.event_live.load_event_panel("money_flow", ...)
  - load_industry_close_panel → 请使用 analysis_v2.data.event_live.load_event_panel("industry_daily", ...)
  - load_macro_ts           → 请使用 analysis_v2.data.event_live.load_event_panel(subdir, ...)
  - load_cached_factor_panel → 请使用 FactorCache().get(name, start, end)

目前本文件只保留: DefenseBatchFactor, safe_div, load_ohlcv_panels。
>>>>>>> Stashed changes
"""

from __future__ import annotations

import logging
<<<<<<< Updated upstream
import warnings
=======
>>>>>>> Stashed changes

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.event_live import fetch as _fetch_event

from .base import FactorBase

logger = logging.getLogger(__name__)


def safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return a.div(b.replace(0, np.nan))


def load_ohlcv_panels(
    cache_dir: str,
    start_date: str,
    end_date: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame | None,
    pd.DataFrame | None,
]:
    """加载 OHLCV + amount 面板数据，和 _cmd_strategy_a 方式一致

    Returns:
        c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc
        All are date×symbol DataFrames.
    """
<<<<<<< Updated upstream
=======
    import warnings

>>>>>>> Stashed changes
    warnings.warn(
        "defense_panel_base.load_ohlcv_panels is deprecated - "
        "use load_ohlcv_panels_v2 instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _load_ohlcv_panels_impl(cache_dir, start_date, end_date)


<<<<<<< Updated upstream
def load_ohlcv_panels_v2(
    cache_dir: str | None = None,
    start_date: str = "2025-07-01",
    end_date: str = "2026-06-30",
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame | None,
    pd.DataFrame | None,
]:
    """加载 OHLCV + amount 面板数据（无 deprecation warning）。

    与 ``load_ohlcv_panels`` 行为完全一致，但不抛 ``DeprecationWarning``。
    新增 ``cache_dir`` 默认值 ``None`` 以兼容现有 kwargs 调用风格。

    Returns:
        c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc
        All are date×symbol DataFrames.
    """
    return _load_ohlcv_panels_impl(cache_dir, start_date, end_date)


def _load_ohlcv_panels_impl(
    cache_dir: str | None,
    start_date: str,
    end_date: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame | None,
    pd.DataFrame | None,
]:
    cache = FactorCache() if cache_dir is None else FactorCache(cache_dir)

=======
    # Load OHLCV + amount via FactorCache (replaces fast_batch_evaluator.load_raw_data)
>>>>>>> Stashed changes
    panels = cache.load_market_panel(
        start_date,
        end_date,
        columns=[
            "close",
            "open",
            "high",
            "low",
            "volume",
            "amount",
        ],
    )

    c = panels.get("close", pd.DataFrame())
    o = panels.get("open", pd.DataFrame())
    h = panels.get("high", pd.DataFrame())
    l = panels.get("low", pd.DataFrame())
    v = panels.get("volume", pd.DataFrame())
    a_amt = panels.get("amount", pd.DataFrame())

    rets = c.pct_change().shift(-1) if not c.empty else pd.DataFrame()
    concurrent_rets = c.pct_change() if not c.empty else pd.DataFrame()

<<<<<<< Updated upstream
    try:
        val = cache.load_meta_panel(
=======
    # Load valuation (if available)
    from analysis_v2.core.factor_cache import FactorCache as _FC

    try:
        val = _FC(cache_dir).load_meta_panel(
>>>>>>> Stashed changes
            "stock_valuation",
            start_date,
            end_date,
            columns=["pe_ratio", "market_cap", "circulating_market_cap"],
        )
<<<<<<< Updated upstream
        if isinstance(val, pd.DataFrame) and not val.empty:
            pe = val.get("pe_ratio") if "pe_ratio" in val.columns else None
            mc = val.get("market_cap") if "market_cap" in val.columns else None
            if pe is not None and not (isinstance(pe, pd.DataFrame) and pe.empty):
                pe = pe.astype(float) if hasattr(pe, "astype") else None
            if mc is not None and not (isinstance(mc, pd.DataFrame) and mc.empty):
                mc = mc.astype(float) if hasattr(mc, "astype") else None
        else:
            pe = None
            mc = None
=======
        pe = val.get("pe_ratio", None) if val else None
        mc = val.get("market_cap", None) if val else None
        if pe is not None and not pe.empty:
            pe = pe.astype(float)
        if mc is not None and not mc.empty:
            mc = mc.astype(float)
>>>>>>> Stashed changes
    except Exception:
        pe = None
        mc = None

    return c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc


<<<<<<< Updated upstream
def _fetch_event_rows(
    cache_dir: str,
    subdir: str,
    start_date: str,
    end_date: str,
    cols_needed: list[str],
) -> list[pd.DataFrame]:
    """Fetch per-date rows for an event table or per-day meta subdir."""
    from analysis_v2.core.factor_cache import FactorCache
    from analysis_v2.data.event_live import supported_tables

    rows: list[pd.DataFrame] = []
    if subdir in set(supported_tables()):
        live_dates = pd.date_range(
            pd.Timestamp(start_date), pd.Timestamp(end_date), freq="B"
        )
        for d in live_dates:
            dstr = d.strftime("%Y-%m-%d")
            df = _fetch_event(subdir, date=dstr, write_cache=True)
            if df is None or df.empty:
                continue
            keep = [col for col in cols_needed if col in df.columns]
            if not keep:
                continue
            sub = df[keep].copy()
            sub["date"] = dstr
            rows.append(sub)
    else:
        per_date = FactorCache(cache_dir).load_meta_panel(
            subdir, start_date, end_date, ignore_partition=True
        )
        if isinstance(per_date, dict):
            for dstr, df in per_date.items():
                if df is None or df.empty:
                    continue
                keep = [col for col in cols_needed if col in df.columns]
                if not keep:
                    continue
                sub = df[keep].copy()
                sub["date"] = dstr
                rows.append(sub)
    return rows


def _pivot_long_to_panel(
    all_df: pd.DataFrame,
    target_col: str,
    aggfunc: str,
    extra_cols: list[str],
) -> pd.DataFrame:
    """Pivot long-format rows into date×symbol panel."""
    if not extra_cols:
        return pd.DataFrame()
    if len(extra_cols) > 1:
        pivot = all_df.groupby(["date", "symbol"])[extra_cols].mean().reset_index()
        result = pivot.pivot_table(
            index="date", columns="symbol", values=target_col, aggfunc=aggfunc
        ).sort_index()
    else:
        pivot = (
            all_df.groupby(["date", "symbol"])[target_col].agg(aggfunc).reset_index()
        )
        result = pivot.pivot_table(
            index="date", columns="symbol", values=target_col
        ).sort_index()
    result = result.astype(float)
    if not isinstance(result.index, pd.DatetimeIndex):
        result.index = pd.to_datetime(result.index)
    return result


def load_event_panel(  # noqa: PLR0913
    cache_dir: str,
    subdir: str,
    start_date: str,
    end_date: str,
    target_col: str,
    aggfunc: str = "sum",
    extra_cols: list[str] | None = None,
    c: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """从事件表或 meta 表加载 long-format 行 → pivot 为 date×symbol panel。

    - subdir 在 ``supported_tables()`` 中 → 走 ``EventLive.fetch`` 按需实时拉取
    - 其他 meta 表 → 走 ``FactorCache.load_meta_panel`` 统一入口
    """
    if not subdir:
        return None
    extra_cols = list(extra_cols or []) or [target_col]
    cols_needed = sorted({"symbol", *extra_cols})
    rows = _fetch_event_rows(cache_dir, subdir, start_date, end_date, cols_needed)
    if not rows:
        return None
    all_df = pd.concat(rows, ignore_index=True)
    all_df["symbol"] = all_df["symbol"].astype(str).str.lower().str.strip()
    result = _pivot_long_to_panel(all_df, target_col, aggfunc, extra_cols)
    if c is not None and not result.empty:
        result = result.reindex(index=c.index, columns=c.columns)
        if result.notna().sum().sum() == 0 and len(result) > 0:
            result.index = pd.to_datetime(result.index)
            result = result.reindex(index=c.index, columns=c.columns)
    return result


def load_money_flow_panel(
    cache_dir: str,
    start_date: str,
    end_date: str,
    min_stocks: int = 500,
) -> pd.DataFrame | None:
    """加载资金流并返回 long-format DataFrame（走 FactorCache 统一入口）"""
    per_date = FactorCache(cache_dir).load_meta_panel(
        "money_flow", start_date, end_date, ignore_partition=True
    )
    if not isinstance(per_date, dict):
        return None
    rows: list[pd.DataFrame] = []
    for dstr, df in per_date.items():
        if df is None or df.empty or len(df) < min_stocks:
            continue
        sub = df.copy()
        sub["date"] = dstr
        rows.append(sub)
    if not rows:
        return None
    all_flow = pd.concat(rows, ignore_index=True)
    if "symbol" in all_flow.columns:
        all_flow["symbol"] = all_flow["symbol"].astype(str).str.lower().str.strip()
    return all_flow


def load_industry_close_panel(
    _cache_dir: str,
    start_date: str,
    end_date: str,  # noqa: ARG001
) -> pd.DataFrame | None:
    """加载行业指数日线 → date×industry_code close panel（走 EventLive 实时拉）"""

    live_dates = pd.date_range(
        pd.Timestamp(start_date), pd.Timestamp(end_date), freq="B"
    )
    rows: list[pd.DataFrame] = []
    for d in live_dates:
        dstr = d.strftime("%Y-%m-%d")
        df = _fetch_event("industry_daily", date=dstr, write_cache=True)
        if df is None or df.empty:
            continue
        if "industry_code" not in df.columns or "close" not in df.columns:
            continue
        keep = ["industry_code", "close"] + (
            ["change_pct"] if "change_pct" in df.columns else []
        )
        sub = df[keep].copy()
        sub["date"] = dstr
        rows.append(sub)
    if not rows:
        return None
    all_ind = pd.concat(rows, ignore_index=True)
    pivot = all_ind.pivot_table(
        index="date", columns="industry_code", values="close", aggfunc="first"
    )
    pivot = pivot.sort_index().astype(float)
    if not isinstance(pivot.index, pd.DatetimeIndex):
        pivot.index = pd.to_datetime(pivot.index)
    return pivot


def load_macro_ts(
    cache_dir: str,
    subdir: str,
    cols: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame | None:
    """加载宏观时间序列（走 FactorCache 统一入口）"""
    per_date = FactorCache(cache_dir).load_meta_panel(
        subdir, start_date, end_date, ignore_partition=True
    )
    if not isinstance(per_date, dict) or not per_date:
        return None
    rows: list[pd.DataFrame] = []
    for dstr, df in per_date.items():
        if df is None or df.empty:
            continue
        sub = df.copy()
        sub["date"] = dstr
        rows.append(sub)
    if not rows:
        return None
    ts = pd.concat(rows, ignore_index=True).set_index("date").sort_index()
    ts = ts[~ts.index.duplicated(keep="first")]
    cols_present = [c for c in cols if c in ts.columns]
    if not cols_present:
        return None
    ts = ts[cols_present]
    if not isinstance(ts.index, pd.DatetimeIndex):
        ts.index = pd.to_datetime(ts.index)
    return ts


def load_cached_factor_panel(
    cache_dir: str,
    date_str: str,
    col_name: str,
) -> pd.Series | None:
    """从预计算因子缓存读取单日单因子值（走 FactorCache.get）"""
    import datetime as _dt

    from analysis_v2.core.factor_cache import FactorCache

    cache = FactorCache(cache_dir)
    try:
        dt = pd.Timestamp(_dt.datetime.strptime(date_str, "%Y-%m-%d").date())  # noqa: DTZ007
    except ValueError:
        return None
    start_str = (dt - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    end_str = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        panel = cache.get(col_name, start_str, end_str)
    except Exception:
        return None
    if panel is None or panel.empty:
        return None
    if isinstance(panel, pd.DataFrame):
        if (
            "date" in panel.columns
            and "symbol" in panel.columns
            and col_name in panel.columns
        ):
            row = panel[panel["date"] == dt]
            if row.empty:
                return None
            return row.set_index("symbol")[col_name].replace([np.inf, -np.inf], np.nan)
        if col_name in panel.columns and panel.index.name == "symbol":
            return panel[col_name].replace([np.inf, -np.inf], np.nan)
    return None


=======
>>>>>>> Stashed changes
class DefenseBatchFactor(FactorBase):
    """防御因子基类 — 通过面板批量计算

    子类只需覆盖:
        name (str): 因子名称
        description (str): 因子描述
        _compute_panels (**kwargs) -> dict[str, pd.DataFrame]

    其中 _compute_panels 返回 {name: date×symbol DataFrame} 的字典。
    compute_batch 自动提取本因子对应的面板。
    """

    name = ""
    category = "defense"
    description = ""
    cross_sectional = True
    min_history = 120

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
<<<<<<< Updated upstream
=======
        from ..data.abstract_data_source import DataSourceContext

>>>>>>> Stashed changes
        ds = DataSourceContext.get_data_source()
        symbols = ds.list_symbols() if ds and hasattr(ds, "list_symbols") else [symbol]
        df = self.compute_batch(symbols, end_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        ser = df[symbol]
        ser.index = pd.to_datetime(ser.index)
        if end_date:
            ser = ser[ser.index <= pd.Timestamp(end_date)]
        return ser.sort_index().astype(float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """计算本因子在所有股票上的值"""
        panels = self._compute_panels(**kwargs)
        if self.name not in panels:
            return pd.DataFrame()
        panel = panels[self.name]
        if panel.empty:
            return panel
        if not isinstance(panel.index, pd.DatetimeIndex):
            panel.index = pd.to_datetime(panel.index)
        avail = [s for s in symbols if s in panel.columns]
        return panel[avail]

    def _compute_panels(self, **kwargs) -> dict[str, pd.DataFrame]:
        """子类覆盖此方法，返回 {name: panel} 字典"""
        raise NotImplementedError
