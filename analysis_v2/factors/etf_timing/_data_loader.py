"""统一数据加载入口 — etf_timing 因子专用。

设计目标:
- 替换 18 个 module 中直读 parquet 分区的反模式 (``.../date=*/data.parquet``)
- 走 :class:`DataSourceContext` / :class:`StoreManager` 统一路径,享受:
  * schema 对齐 (PR #20 _align_read_schema)
  * DataSourceContext 默认数据源路由 (View → akshare/efinance/tushare fallback)
  * EventLive 按需实时拉 (dragon_tiger / limit_up_pool / limit_down_pool)
- 暴露 13 个 ``load_xxx(start, end)`` 函数,被 18 个 module 的 ``_load_*`` 复用
- 事件型表 fallback 到 :class:`EventLive` (AGENTS.md "11 类按需实时拉")

本模块不缓存结果 — 由下游 ``compute_xxx`` 自行管理状态。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

__all__ = [
    "load_ah_premium_series",
    "load_bond_yield",
    "load_currency_exchange_rate",
    "load_dragon_tiger_count",
    "load_etf_hist_panel",
    "load_index_daily_panel",
    "load_index_valuation_panel",
    "load_industry_daily_panel",
    "load_limit_pool_count",
    "load_m2_yoy",
    "load_margin_trading_total",
    "load_money_flow_super_large",
    "load_north_money_series",
    "load_pmi",
    "load_social_financing_yoy",
    "load_stock_daily_panel",
]


# ───────────────────────── helpers ─────────────────────────


def _store_manager() -> Any:
    """获取 StoreManager 单例 (延迟 import)。

    Returns:
        analysis_v2.core.store.manager.StoreManager
    """
    from analysis_v2.core.store import StoreManager
    from analysis_v2.schemas import TABLES as _T

    return StoreManager(str(_module_cache_root()), table_registry=_T)


def _module_cache_root() -> Any:
    """StoreManager base_dir — 与 StorageDataSource 默认一致 (data_cache/market_data)."""
    from analysis_v2.core.config import MARKET_DATA_DIR

    return MARKET_DATA_DIR  # data_cache/market_data, storage_layer="daily" 自动加 daily/ 子目录


def _data_source() -> Any:
    """获取当前线程默认数据源 (延迟 import)."""
    from analysis_v2.data.context import DataSourceContext

    return DataSourceContext.get_data_source()


def _read(
    table: str, where: dict[str, Any], columns: list[str] | None = None
) -> pd.DataFrame:
    """统一读 StoreManager;若空则返回空 DataFrame."""
    mgr = _store_manager()
    df = mgr.read(table, where=where, columns=columns)
    if df is None:
        return pd.DataFrame()
    return df


def _read_full_market(
    table: str, start: str, end: str, columns: list[str] | None = None
) -> pd.DataFrame:
    """读全市场 (无 symbol 过滤) 的某张表,按 date 分区返回全量行."""
    where: dict[str, Any] = {"date": (start, end)}
    return _read(table, where, columns=columns)


# ───────────────────────── 1. stock_daily ─────────────────────────


def load_stock_daily_panel(
    start: str, end: str, columns: list[str] | None = None
) -> pd.DataFrame:
    """读全 A 日线 (date × row),不按 symbol 过滤.

    常用列: ``["date", "symbol", "close", "pre_close", "open", "high", "low", "volume", "amount"]``.

    Returns:
        DataFrame, 长表 (一行一只股票一天),包含 ``date`` / ``symbol`` 列.
        调用方自行 ``drop_duplicates("symbol")`` 与 ``pivot`` 转宽表.
    """
    cols = columns or ["date", "symbol", "close", "pre_close"]
    df = _read_full_market("stock_daily", start, end, columns=cols)
    if df.empty:
        return df
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype(str).str.upper()
    return df


# ───────────────────────── 2. industry_daily ─────────────────────────


def load_industry_daily_panel(
    start: str, end: str, columns: list[str] | None = None
) -> pd.DataFrame:
    """读全市场行业日线 (date × industry_code)."""
    cols = columns or ["date", "industry_code", "close", "change_pct", "amount"]
    df = _read_full_market("industry_daily", start, end, columns=cols)
    if df.empty:
        return df
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    if "industry_code" in df.columns:
        df["industry_code"] = df["industry_code"].astype(str).str.upper()
    return df


# ───────────────────────── 3. index_daily ─────────────────────────


def load_index_daily_panel(
    start: str,
    end: str,
    index_codes: list[str] | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """读指数日线, 可选过滤 index_code.

    Args:
        index_codes: 若给定,只取这些指数 (如 ``["000300.SH", "000852.SH"]``)
        columns: 自定义列名 (兼容旧分区 ts_code alias → 自动改名为 index_code)

    Returns:
        DataFrame, 含 ``date`` / ``index_code`` / ``close`` 列;
        若磁盘是旧 schema (``ts_code``) 自动重命名。
    """
    df = _read_full_market("index_daily", start, end)
    if df.empty:
        return df
    # 兼容旧分区 schema drift: ts_code → index_code, 或 symbol 列存了指数代码
    if "ts_code" in df.columns and "index_code" not in df.columns:
        df = df.rename(columns={"ts_code": "index_code"})
    if "index_code" not in df.columns or df["index_code"].isna().all():
        # 旧分区数据存在 symbol 列
        if "symbol" in df.columns and df["symbol"].notna().any():
            df["index_code"] = df["symbol"]
    if "index_code" in df.columns:
        # 规范化大小写 (磁盘可能是 000300.sh, 业务用 000300.SH)
        df["index_code"] = df["index_code"].astype(str).str.upper()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    if index_codes and "index_code" in df.columns:
        codes_norm = [c.upper() for c in index_codes]
        df = df[df["index_code"].isin(codes_norm)].reset_index(drop=True)
    if columns:
        keep = [c for c in columns if c in df.columns]
        df = df[keep]
    return df


# ───────────────────────── 4. etf_hist ─────────────────────────


def load_etf_hist_panel(
    start: str, end: str, columns: list[str] | None = None
) -> pd.DataFrame:
    """读全市场 ETF 日线 (date × etf_code)."""
    cols = columns or ["date", "etf_code", "close"]
    df = _read_full_market("etf_hist", start, end, columns=cols)
    if df.empty:
        return df
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    if "etf_code" in df.columns:
        df["etf_code"] = df["etf_code"].astype(str).str.upper()
    return df


# ───────────────────────── 5. ah_premium ─────────────────────────


def load_ah_premium_series(start: str, end: str) -> pd.Series:
    """读 AH 溢价指数 - 返回每日均值 series."""
    df = _read_full_market("ah_premium", start, end, columns=["date", "premium_rate"])
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["premium_rate"])
    s = df.groupby("date")["premium_rate"].mean().sort_index()
    return s


# ───────────────────────── 6. index_valuation ─────────────────────────


def load_index_valuation_panel(
    start: str, end: str, columns: list[str] | None = None
) -> pd.DataFrame:
    """读全市场指数估值面板 (date × index_code)."""
    cols = columns or ["date", "index_code", "pe", "dividend_yield"]
    df = _read_full_market("index_valuation", start, end, columns=cols)
    if df.empty:
        return df
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


# ───────────────────────── 7. bond_yield ─────────────────────────


def load_bond_yield(
    start: str, end: str, columns: list[str] | None = None
) -> pd.Series:
    """读国债收益率, 返回包含 yield_cn_10y / yield_cn_2y 等列的 DataFrame (date-indexed)."""
    cols = columns or ["date", "yield_cn_10y", "yield_cn_2y", "yield_cn_spread_10_2"]
    df = _read_full_market("bond_yield", start, end, columns=cols)
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"]).set_index("date").sort_index()
    return df


# ───────────────────────── 8. pmi ─────────────────────────


def load_pmi(start: str, end: str) -> pd.Series:
    """读 PMI 制造业, 返回 date-indexed series."""
    df = _read_full_market(
        "pmi_index", start, end, columns=["date", "pmi_manufacturing"]
    )
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"]).set_index("date")
    return df["pmi_manufacturing"].astype(float)


# ───────────────────────── 9. m2_supply ─────────────────────────


def load_m2_yoy(start: str, end: str) -> pd.Series:
    df = _read_full_market("m2_supply", start, end, columns=["date", "m2_yoy"])
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"]).set_index("date")
    return df["m2_yoy"].astype(float)


# ───────────────────────── 10. social_financing ─────────────────────────


def load_social_financing_yoy(start: str, end: str) -> pd.Series:
    df = _read_full_market(
        "social_financing", start, end, columns=["date", "total_yoy"]
    )
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"]).set_index("date")
    return df["total_yoy"].astype(float)


# ───────────────────────── 11. currency_exchange_rate ─────────────────────────


def load_currency_exchange_rate(start: str, end: str) -> pd.Series:
    """读 USD/CNY, 返回 date-indexed series."""
    df = _read_full_market(
        "currency_exchange_rate", start, end, columns=["date", "usd_cny"]
    )
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"]).set_index("date")
    return df["usd_cny"].astype(float)


# ───────────────────────── 12. margin_trading ─────────────────────────


def load_margin_trading_total(start: str, end: str) -> pd.Series:
    """全市场融资余额总和 - date-indexed series."""
    df = _read_full_market(
        "margin_trading", start, end, columns=["date", "margin_balance"]
    )
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    s = df.groupby("date")["margin_balance"].sum().sort_index()
    return s


# ───────────────────────── 13. money_flow ─────────────────────────


def load_money_flow_super_large(start: str, end: str) -> pd.Series:
    """全市场超大单净流入总和 - date-indexed series."""
    df = _read_full_market(
        "money_flow", start, end, columns=["date", "super_large_net_inflow"]
    )
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    s = df.groupby("date")["super_large_net_inflow"].sum().sort_index()
    return s


# ───────────────────────── 14. north_money (EventLive fallback) ───────────────


def load_north_money_series(start: str, end: str) -> pd.Series:
    """北向资金每日净流入 - date-indexed series.

    先尝试 storage (north_money 表), 空 fallback :class:`EventLive`.
    """
    df = _read_full_market("north_money", start, end)
    if df.empty or "date" not in df.columns:
        return _load_north_money_via_eventlive(start, end)
    df["date"] = pd.to_datetime(df["date"])
    if "north_net_inflow" in df.columns:
        s = df.groupby("date")["north_net_inflow"].sum()
    elif "net_inflow" in df.columns:
        s = df.groupby("date")["net_inflow"].sum()
    else:
        return _load_north_money_via_eventlive(start, end)
    return s.sort_index()


def _load_north_money_via_eventlive(start: str, end: str) -> pd.Series:
    """事件型表 fallback: 走 EventLive 按日实时拉, 不写缓存."""
    try:
        from analysis_v2.data.event_live import EventLive

        live = EventLive()
        dates = pd.date_range(start, end, freq="B")
        out: dict[str, float] = {}
        for d in dates:
            try:
                df = live.fetch("north_money", date=d.strftime("%Y-%m-%d"))
            except Exception:
                continue
            if df is None or df.empty:
                continue
            if "north_net_inflow" in df.columns:
                out[d.strftime("%Y-%m-%d")] = float(df["north_net_inflow"].sum())
            elif "net_inflow" in df.columns:
                out[d.strftime("%Y-%m-%d")] = float(df["net_inflow"].sum())
        s = pd.Series(out).sort_index()
        s.index = pd.to_datetime(s.index)
        return s
    except Exception:
        return pd.Series(dtype=float)


# ───────────────────────── 15. dragon_tiger (EventLive fallback) ─────────────


def load_dragon_tiger_count(start: str, end: str) -> pd.Series:
    """龙虎榜每日上榜家数 - date-indexed series.

    先尝试 storage (dragon_tiger 表), 空走 EventLive.dragon_tiger(date).
    """
    df = _read_full_market("dragon_tiger", start, end, columns=["date"])
    if not df.empty and "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        s = df.groupby("date").size().sort_index()
        if not s.empty:
            return s
    return _load_dragon_tiger_via_eventlive(start, end)


def _load_dragon_tiger_via_eventlive(start: str, end: str) -> pd.Series:
    try:
        from analysis_v2.data.event_live import EventLive

        live = EventLive()
        dates = pd.date_range(start, end, freq="B")
        out: dict[str, int] = {}
        for d in dates:
            try:
                df = live.dragon_tiger(d.strftime("%Y-%m-%d"))
            except Exception:
                continue
            if df is None or df.empty:
                continue
            out[d.strftime("%Y-%m-%d")] = len(df)
        s = pd.Series(out).sort_index()
        s.index = pd.to_datetime(s.index)
        return s
    except Exception:
        return pd.Series(dtype=float)


# ───────────────────────── 16. limit_up_pool / limit_down_pool ───────────


def load_limit_pool_count(start: str, end: str, sub: str) -> pd.Series:
    """涨停/跌停池每日家数.

    Args:
        sub: ``"limit_up_pool"`` 或 ``"limit_down_pool"``
    """
    df = _read_full_market(sub, start, end, columns=["date"])
    if not df.empty and "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        s = df.groupby("date").size().sort_index()
        if not s.empty:
            return s
    return _load_limit_pool_via_eventlive(start, end, sub)


def _load_limit_pool_via_eventlive(start: str, end: str, sub: str) -> pd.Series:
    try:
        from analysis_v2.data.event_live import EventLive

        live = EventLive()
        dates = pd.date_range(start, end, freq="B")
        out: dict[str, int] = {}
        for d in dates:
            try:
                df = live.fetch(sub, date=d.strftime("%Y-%m-%d"))
            except Exception:
                continue
            if df is None or df.empty:
                continue
            out[d.strftime("%Y-%m-%d")] = len(df)
        s = pd.Series(out).sort_index()
        s.index = pd.to_datetime(s.index)
        return s
    except Exception:
        return pd.Series(dtype=float)
