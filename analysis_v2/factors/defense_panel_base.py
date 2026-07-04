"""
Defense 因子面板基类 — 共享数据加载与面板计算

为 evaluate_defense_alpha_theme.py 中的所有因子提供批量计算支持。
每个域（VPIN/Sentiment/Micro/等）提供 _compute_<domain>_panels() 函数。
FactorBase 子类通过 DefenseBatchFactor 基类调用面板函数。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from .base import FactorBase

logger = logging.getLogger(__name__)


def safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return a.div(b.replace(0, np.nan))


def load_ohlcv_panels(
    cache_dir: str,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame,
            pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame,
            pd.DataFrame | None, pd.DataFrame | None]:
    """加载 OHLCV + amount 面板数据，和 _cmd_strategy_a 方式一致

    Returns:
        c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc
        All are date×symbol DataFrames.
    """
    import warnings
    warnings.warn(
        "defense_panel_base.load_ohlcv_panels is deprecated — "
        "use FactorCache (analysis_v2.core.FactorCache) directly.",
        DeprecationWarning,
        stacklevel=2,
    )
    from analysis_v2.core.factor_cache import FactorCache

    cache = FactorCache(cache_dir)

    # Load OHLCV + amount via FactorCache (replaces fast_batch_evaluator.load_raw_data)
    panels = cache.load_market_panel(start_date, end_date, columns=[
        "close", "open", "high", "low", "volume", "amount",
    ])

    c = panels.get("close", pd.DataFrame())
    o = panels.get("open", pd.DataFrame())
    h = panels.get("high", pd.DataFrame())
    l = panels.get("low", pd.DataFrame())
    v = panels.get("volume", pd.DataFrame())
    a_amt = panels.get("amount", pd.DataFrame())

    # Compute returns (same as store + forward pct_change)
    rets = c.pct_change().shift(-1) if not c.empty else pd.DataFrame()
    concurrent_rets = c.pct_change() if not c.empty else pd.DataFrame()

    # Load valuation (if available)
    from analysis_v2.core.factor_cache import FactorCache as _FC
    try:
        val = _FC(cache_dir).load_meta_panel("stock_valuation", start_date, end_date,
                                              columns=["pe_ratio", "market_cap", "circulating_market_cap"])
        pe = val.get("pe_ratio", None) if val else None
        mc = val.get("market_cap", None) if val else None
        if pe is not None and not pe.empty:
            pe = pe.astype(float)
        if mc is not None and not mc.empty:
            mc = mc.astype(float)
    except Exception:
        pe = None
        mc = None

    return c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc


def load_event_panel(
    cache_dir: str, subdir: str, start_date: str, end_date: str,
    target_col: str, aggfunc: str = "sum",
    extra_cols: list[str] | None = None,
    c: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """从 parquet 分区加载事件数据并聚合为 date×symbol panel"""
    from pathlib import Path

    base = Path(cache_dir) / "market_data" / "daily" / subdir
    if not base.exists():
        return None
    dirs = sorted(
        [d for d in base.glob("date=*")
         if start_date <= d.name.split("=")[1] <= end_date]
    )
    if not dirs:
        return None
    dfs = []
    for d in dirs:
        date_str = d.name.split("=")[1]
        for fname in ("data.parquet", "part_0000.parquet", "data_0.parquet"):
            fpath = d / fname
            if fpath.exists():
                try:
                    cols_to_read = ["symbol"] + (
                        extra_cols if extra_cols else [target_col]
                    )
                    df = pd.read_parquet(
                        fpath, columns=[c for c in cols_to_read if c != "date"]
                    )
                    df["date"] = date_str
                    dfs.append(df)
                except Exception:
                    pass
                break
    if not dfs:
        return None
    all_df = pd.concat(dfs, ignore_index=True)
    all_df["symbol"] = all_df["symbol"].str.lower().str.strip()
    if extra_cols:
        pivot = (
            all_df.groupby(["date", "symbol"])[extra_cols]
            .mean()
            .reset_index()
        )
        result = pivot.pivot_table(
            index="date", columns="symbol", values=target_col, aggfunc=aggfunc
        ).sort_index()
    else:
        pivot = (
            all_df.groupby(["date", "symbol"])[target_col]
            .agg(aggfunc)
            .reset_index()
        )
        result = pivot.pivot_table(
            index="date", columns="symbol", values=target_col
        ).sort_index()
    result = result.astype(float)
    if not isinstance(result.index, pd.DatetimeIndex):
        result.index = pd.to_datetime(result.index)

    # Reindex to match c's index and columns if c provided
    if c is not None:
        result = result.reindex(index=c.index, columns=c.columns)
        # If all NaN after reindex, try with DatetimeIndex
        if result.notna().sum().sum() == 0 and len(result) > 0:
            result.index = pd.to_datetime(result.index)
            result = result.reindex(index=c.index, columns=c.columns)
    return result


def load_money_flow_panel(
    cache_dir: str, start_date: str, end_date: str,
    min_stocks: int = 500,
) -> pd.DataFrame | None:
    """加载资金流并返回 long-format DataFrame"""
    from pathlib import Path

    base = Path(cache_dir) / "market_data" / "daily" / "money_flow"
    if not base.exists():
        return None
    dirs = sorted(
        [d for d in base.glob("date=*")
         if start_date <= d.name.split("=")[1] <= end_date]
    )
    dfs = []
    for d in dirs:
        ds_ = d.name.split("=")[1]
        for fn in ("data.parquet", "part_0000.parquet"):
            fpath = d / fn
            if fpath.exists():
                try:
                    df = pd.read_parquet(
                        fpath,
                        columns=[
                            "symbol", "date",
                            "net_inflow", "net_inflow_pct",
                            "super_large_net_inflow", "large_net_inflow",
                            "medium_net_inflow", "small_net_inflow",
                        ],
                    )
                    df["date"] = ds_
                    if len(df) >= min_stocks:
                        dfs.append(df)
                except Exception:
                    pass
                break
    if not dfs:
        return None
    all_flow = pd.concat(dfs, ignore_index=True)
    all_flow["symbol"] = all_flow["symbol"].str.lower().str.strip()
    return all_flow


def load_industry_close_panel(
    cache_dir: str, start_date: str, end_date: str,
) -> pd.DataFrame | None:
    """加载行业指数日线 → date×industry_code close panel"""
    from pathlib import Path

    base = Path(cache_dir) / "market_data" / "daily" / "industry_daily"
    if not base.exists():
        return None
    dirs = sorted(
        [d for d in base.glob("date=*")
         if start_date <= d.name.split("=")[1] <= end_date]
    )
    dfs = []
    for d in dirs:
        ds_ = d.name.split("=")[1]
        for fn in ("data.parquet", "part_0000.parquet"):
            fpath = d / fn
            if fpath.exists():
                try:
                    df = pd.read_parquet(
                        fpath, columns=["industry_code", "close", "change_pct"]
                    )
                    df["date"] = ds_
                    dfs.append(df)
                except Exception:
                    pass
                break
    if not dfs:
        return None
    all_ind = pd.concat(dfs, ignore_index=True)
    pivot = all_ind.pivot_table(
        index="date", columns="industry_code", values="close", aggfunc="first"
    )
    pivot = pivot.sort_index().astype(float)
    if not isinstance(pivot.index, pd.DatetimeIndex):
        pivot.index = pd.to_datetime(pivot.index)
    return pivot


def load_macro_ts(
    cache_dir: str, subdir: str, cols: list[str],
    start_date: str, end_date: str,
) -> pd.DataFrame | None:
    """加载宏观时间序列"""
    from pathlib import Path

    base = Path(cache_dir) / "market_data" / "daily" / subdir
    if not base.exists():
        return None
    dirs = sorted(
        [d for d in base.glob("date=*")
         if start_date <= d.name.split("=")[1] <= end_date]
    )
    rows = []
    alias_map = {}
    for c in cols:
        alias_map[c] = c
        alias_map[f"shibor_{c}"] = c
    for d in dirs:
        ds_ = d.name.split("=")[1]
        for fn in ("data.parquet", "part_0000.parquet"):
            fpath = d / fn
            if fpath.exists():
                try:
                    df = pd.read_parquet(fpath)
                    df = df.rename(
                        columns={k: v for k, v in alias_map.items() if k in df.columns}
                    )
                    df["date"] = ds_
                    rows.append(df[["date"] + cols])
                except Exception:
                    pass
                break
    if not rows:
        return None
    ts = pd.concat(rows, ignore_index=True).set_index("date").sort_index()
    ts = ts[~ts.index.duplicated(keep="first")]
    if not isinstance(ts.index, pd.DatetimeIndex):
        ts.index = pd.to_datetime(ts.index)
    return ts


def load_cached_factor_panel(
    cache_dir: str, date_str: str, col_name: str,
) -> pd.Series | None:
    """从 data_cache/factors/ 读取预计算的因子值"""
    from pathlib import Path

    base = Path(cache_dir) / "factors"
    for yr in sorted(base.glob("*"), reverse=True):
        if yr.is_dir() and yr.name.isdigit() and len(yr.name) == 4:
            d = yr / date_str
            if d.exists():
                date_dir = d
                break
    else:
        return None

    for fp in sorted(date_dir.glob("factors_*.parquet")):
        try:
            import pyarrow.parquet as pq

            cols = pq.read_schema(fp).names
            target_col = None
            if col_name in cols:
                target_col = col_name
            else:
                for c in cols:
                    if c.lower() == col_name.lower():
                        target_col = c
                        break
            if target_col is None:
                continue
            df = pd.read_parquet(fp, columns=[target_col, "symbol"])
            if df is not None and not df.empty and "symbol" in df.columns:
                ser = df.set_index("symbol")[target_col]
                return ser.replace([np.inf, -np.inf], np.nan)
        except Exception:
            continue
    return None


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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        from ..data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        symbols = (
            ds.list_symbols()
            if ds and hasattr(ds, "list_symbols")
            else [symbol]
        )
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
        # Ensure index is DatetimeIndex
        if not isinstance(panel.index, pd.DatetimeIndex):
            panel.index = pd.to_datetime(panel.index)
        # Filter symbols
        avail = [s for s in symbols if s in panel.columns]
        return panel[avail]

    def _compute_panels(self, **kwargs) -> dict[str, pd.DataFrame]:
        """子类覆盖此方法，返回 {name: panel} 字典"""
        raise NotImplementedError
