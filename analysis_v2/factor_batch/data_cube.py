"""DEPRECATED — 数据立方体 Layer A/B/C/D 宽表构建与注册表（Phase C）
已废弃，请使用 ``factor_batch._data_loaders`` 替代。

Layer A: OHLCV 日频宽表
Layer B: 财务季报按 pub_date 对齐交易日并 ffill
        （无 pub_date 的字段不参与，避免前视偏差）
Layer C: 估值宽表按交易日 reindex 并 ffill
Layer D: Market / Sentiment — 同源日频序列按 (date × symbol) 广播

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
端到端 Registry 键约定（inputs 三元组第三位 subkey）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

``DataCubeRegistry.build_key(source, start_date, end_date, subkey)``

+----------------+------------------+-----------------------------------------------+
| source         | 典型 subkey      | 说明                                          |
+----------------+------------------+-----------------------------------------------+
| ``ohlcv``      | ``qfq`` / ``hfq``| Phase1 可走磁盘；仅用 registry 时需先 register |
| ``financial``  | ``quarterly``    | ``build_financial_cube(..., period=...)``     |
| ``financial``  | ``annual``       | 年报口径                                      |
| ``valuation``  | （空字符串）       |                                               |
| ``market``     | ``macro_bundle`` | 宏观多列纵向拼接后经 macro_* 前缀列           |
| ``sentiment``  | ``north_money``  | 北向等截面情绪 proxy（列名前缀 ``sentiment_``）|
+----------------+------------------+-----------------------------------------------+

财务宽表字段命名与本模块 ``_merge_financial_tables`` 一致：
balance 无前缀、cashflow 列为 ``cf_*``，income 列为 ``income_*``。
若 ``normalize_tables=True``，则先执行 ``factors/financials._normalize_*``，
列名仍为英文再接前缀。
"""

# ruff: noqa: C901, PLR0913, PLC0415

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import duckdb
import pandas as pd

from analysis_v2.data._error import API_EXCEPTIONS

from .duckdb_parquet import query_long_ohlcv

warnings.warn(
    "factor_batch.data_cube is deprecated. "
    "Use factor_batch._data_loaders for data loading functions instead.",
    DeprecationWarning,
    stacklevel=2,
)

if TYPE_CHECKING:
    from analysis_v2.data.abstract_data_source import AbstractDataSource

logger = logging.getLogger(__name__)

FinancialTable = Literal["income", "balance", "cashflow"]
ReportPeriod = Literal["quarterly", "annual"]

# ── Registry subkey 常量（与 Factor.inputs 第三位对齐）
SUBKEY_OHLCV_QFQ = "qfq"
SUBKEY_OHLCV_HFQ = "hfq"
SUBKEY_FINANCIAL_QUARTERLY = "quarterly"
SUBKEY_FINANCIAL_ANNUAL = "annual"
SUBKEY_VALUATION_DEFAULT = ""
SUBKEY_MARKET_MACRO_BUNDLE = "macro_bundle"
SUBKEY_SENTIMENT_NORTH = "north_money"
SUBKEY_INDUSTRY_SW_L1 = "sw_l1"
SUBKEY_INDUSTRY_SW_L2 = "sw_l2"
SUBKEY_INDUSTRY_SW_L3 = "sw_l3"
SUBKEY_INDUSTRY_ZHONGXIN_L1 = "zhongxin_l1"
SUBKEY_NEWS_DEFAULT = "daily"
SUBKEY_INDEX_DEFAULT = "daily"
SUBKEY_NORTH_HOLDINGS = "holdings"
SUBKEY_ANALYST_FORECAST = "forecast"
SUBKEY_EXTERNAL_CSV = "external_csv"
SUBKEY_EVENTS_DEFAULT = "default"

IndustryLevel = Literal["sw_l1", "sw_l2", "sw_l3", "zhongxin_l1"]

_SUBKEY_TO_LEVEL: dict[IndustryLevel, str] = {
    "sw_l1": SUBKEY_INDUSTRY_SW_L1,
    "sw_l2": SUBKEY_INDUSTRY_SW_L2,
    "sw_l3": SUBKEY_INDUSTRY_SW_L3,
    "zhongxin_l1": SUBKEY_INDUSTRY_ZHONGXIN_L1,
}

# 适配器友好的默认宏观指标占位（任选实现；失败则跳过 market 层）
DEFAULT_MACRO_INDICATORS: list[str] = ["cpi", "ppi", "m2", "shibor"]


def _standardize_daily_frame(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None or getattr(df, "empty", True):
        return None
    if isinstance(df.index, pd.DatetimeIndex):
        out = df.drop(columns=["date"], errors="ignore").reset_index()
        if len(out.columns) > 0 and out.columns[0] != "date":
            out = out.rename(columns={out.columns[0]: "date"})
    elif "date" in df.columns:
        out = df.copy()
    elif "trade_date" in df.columns:
        out = df.rename(columns={"trade_date": "date"}).copy()
    elif "monthend" in df.columns:
        out = df.rename(columns={"monthend": "date"}).copy()
    else:
        return None
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    return out.sort_values("date")


def broadcast_features_to_universe(
    feature_daily: pd.DataFrame,
    *,
    symbols: list[str],
    trading_dates: list[str],
    column_prefix: str,
) -> pd.DataFrame:
    """将与市场无关的日频因子列 broadcast 至 (date, symbol) panel。

    Args:
        feature_daily: 含 ``date`` 列及数值特征列。
        symbols: universe。
        trading_dates: 对齐 ``resolve_trading_dates`` 返回值（字符串 YYYY-MM-DD）。
        column_prefix: 列名前缀以防估值/财报列冲突。
    """
    std = _standardize_daily_frame(feature_daily)
    if std is None:
        return pd.DataFrame(columns=["date", "symbol"])

    numeric_cols = [
        c for c in std.columns if c != "date" and pd.api.types.is_numeric_dtype(std[c])
    ]
    if not numeric_cols:
        return pd.DataFrame(columns=["date", "symbol"])

    tix = pd.DatetimeIndex(pd.to_datetime(trading_dates))
    feat = (
        std.drop_duplicates(subset=["date"])
        .set_index("date")[numeric_cols]
        .sort_index()
    )
    feat = feat.reindex(tix.union(feat.index)).ffill().reindex(tix)

    renamed = feat.rename(columns={c: f"{column_prefix}{c}" for c in numeric_cols})

    chunks: list[pd.DataFrame] = []
    for sym in symbols:
        base = renamed.reset_index()
        if base.columns[0] != "date":
            base = base.rename(columns={base.columns[0]: "date"})
        base["symbol"] = sym
        feat_cols = [c for c in base.columns if c not in ("date", "symbol")]
        cols = ["date", "symbol", *feat_cols]
        chunks.append(base[cols])
    return pd.concat(chunks, ignore_index=True)


def build_market_macro_broadcast_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
    indicators: list[str] | None = None,
) -> pd.DataFrame:
    """Layer D‑market：宏观序列 → 对每个 symbol / 交易日广播。"""
    inds = indicators or DEFAULT_MACRO_INDICATORS
    macro: pd.DataFrame | None = None
    try:
        macro = data_source.get_macro_series(
            inds, start_date=start_date, end_date=end_date
        )
    except API_EXCEPTIONS as e:
        logger.debug("build_market_macro_broadcast_cube: get_macro_series: %s", e)
        return pd.DataFrame(columns=["date", "symbol"])
    if macro is None or getattr(macro, "empty", True):
        return pd.DataFrame(columns=["date", "symbol"])

    mf = macro if isinstance(macro, pd.DataFrame) else pd.DataFrame()
    return broadcast_features_to_universe(
        mf,
        symbols=symbols,
        trading_dates=trading_dates,
        column_prefix="macro_",
    )


def build_sentiment_north_money_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
) -> pd.DataFrame:
    """Layer D‑sentiment：北向资金流等截面 proxy → broadcast。"""
    nm: pd.DataFrame | None = None
    try:
        nm = data_source.get_north_money(start_date=start_date, end_date=end_date)
    except API_EXCEPTIONS as e:
        logger.debug("build_sentiment_north_money_cube: %s", e)
        return pd.DataFrame(columns=["date", "symbol"])
    return broadcast_features_to_universe(
        nm if isinstance(nm, pd.DataFrame) else pd.DataFrame(),
        symbols=symbols,
        trading_dates=trading_dates,
        column_prefix="sentiment_",
    )


def build_news_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
) -> pd.DataFrame:
    """Layer D-news: 新闻情绪日频数据 → broadcast 到全市场。"""
    news: pd.DataFrame | None = None
    try:
        news = data_source.get_news_sentiment_daily(
            symbol=None, start_date=start_date, end_date=end_date
        )
    except API_EXCEPTIONS as e:
        logger.debug("build_news_cube: %s", e)
        return pd.DataFrame(columns=["date", "symbol"])
    if news is None or getattr(news, "empty", True):
        return pd.DataFrame(columns=["date", "symbol"])
    return broadcast_features_to_universe(
        news if isinstance(news, pd.DataFrame) else pd.DataFrame(),
        symbols=symbols,
        trading_dates=trading_dates,
        column_prefix="news_",
    )


def build_index_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
    index_codes: list[str] | None = None,
) -> pd.DataFrame:
    """Layer D-index: 市场指数日线 → broadcast 到全市场。"""
    codes = index_codes or ["000300.SH", "000001.SH"]
    frames: list[pd.DataFrame] = []
    for code in codes:
        try:
            idf = data_source.get_index_daily(
                code, start_date=start_date, end_date=end_date
            )
        except API_EXCEPTIONS as e:
            logger.debug("build_index_cube: %s: %s", code, e)
            continue
        if idf is None or getattr(idf, "empty", True):
            continue
        idf = _standardize_daily_frame(idf)
        if idf is None:
            continue
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            if col in idf.columns:
                idf = idf.rename(columns={col: f"index_{col}"})
        frames.append(idf)
    if not frames:
        return pd.DataFrame(columns=["date", "symbol"])
    combined = frames[0]
    for f in frames[1:]:
        combined = combined.merge(f, on="date", how="outer")
    return broadcast_features_to_universe(
        combined,
        symbols=symbols,
        trading_dates=trading_dates,
        column_prefix="",
    )


def build_north_holdings_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
) -> pd.DataFrame:
    """Layer D-north-holdings: 北向资金个股持仓 → date×symbol 面板。"""
    rows: list[pd.DataFrame] = []
    for sym in symbols:
        try:
            df = data_source.get_north_money_holdings(sym, end_date=end_date)
        except API_EXCEPTIONS as e:
            logger.debug("build_north_holdings_cube: %s: %s", sym, e)
            continue
        if df is None or getattr(df, "empty", True):
            continue
        df = _standardize_daily_frame(df)
        if df is None:
            continue
        df["symbol"] = sym
        rows.append(df)
    if not rows:
        return pd.DataFrame(columns=["date", "symbol"])
    panel = pd.concat(rows, ignore_index=True)
    td = pd.DatetimeIndex([pd.Timestamp(d) for d in trading_dates])
    panel = panel[panel["date"].isin(td)]
    for col in list(panel.columns):
        if col not in ("date", "symbol"):
            panel = panel.rename(columns={col: f"sentiment_{col}"})
    return panel


def _build_per_symbol_events_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    end_date: str,
    data_source: AbstractDataSource,
    fetch_func: Any,
    cube_name: str,
) -> pd.DataFrame:
    """通用 per-stock 事件 cube 构建器。"""
    rows: list[pd.DataFrame] = []
    for sym in symbols:
        try:
            df = fetch_func(data_source, sym, end_date)
        except API_EXCEPTIONS as e:
            logger.debug("%s: %s: %s", cube_name, sym, e)
            continue
        if df is None or getattr(df, "empty", True):
            continue
        df = _standardize_daily_frame(df)
        if df is None:
            continue
        df["symbol"] = sym
        rows.append(df)
    if not rows:
        return pd.DataFrame(columns=["date", "symbol"])
    panel = pd.concat(rows, ignore_index=True)
    td = pd.DatetimeIndex([pd.Timestamp(d) for d in trading_dates])
    panel = panel[panel["date"].isin(td)]
    for col in list(panel.columns):
        if col not in ("date", "symbol"):
            panel = panel.rename(columns={col: f"events_{col}"})
    return panel


def _fetch_shareholder(ds: Any, sym: str, end_date: str) -> pd.DataFrame:
    return ds.get_shareholder_data(sym, end_date=end_date)


def _fetch_equity_pledge(ds: Any, sym: str, end_date: str) -> pd.DataFrame:
    return ds.get_equity_pledge(sym)


def _fetch_restricted_release(ds: Any, sym: str, end_date: str) -> pd.DataFrame:  # noqa: ARG001
    return ds.get_restricted_release(symbol=None)


def _fetch_performance_forecast(ds: Any, sym: str, end_date: str) -> pd.DataFrame:
    return ds.get_performance_forecast(sym)


def _fetch_repurchase(ds: Any, sym: str, end_date: str) -> pd.DataFrame:
    return ds.get_repurchase_data(sym)


def _fetch_audit_opinion(ds: Any, sym: str, end_date: str) -> pd.DataFrame:
    return ds.get_audit_opinion(sym)


def _fetch_dividend(ds: Any, sym: str, end_date: str) -> pd.DataFrame:  # noqa: ARG001
    return ds.get_dividend(sym)


def build_shareholder_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
) -> pd.DataFrame:
    """Layer D-events: 股东户数数据 → date×symbol 面板。"""
    return _build_per_symbol_events_cube(
        symbols=symbols,
        trading_dates=trading_dates,
        end_date=end_date,
        data_source=data_source,
        fetch_func=_fetch_shareholder,
        cube_name="build_shareholder_cube",
    )


def build_equity_pledge_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
) -> pd.DataFrame:
    """Layer D-events: 股权质押数据 → date×symbol 面板。"""
    return _build_per_symbol_events_cube(
        symbols=symbols,
        trading_dates=trading_dates,
        end_date=end_date,
        data_source=data_source,
        fetch_func=_fetch_equity_pledge,
        cube_name="build_equity_pledge_cube",
    )


def build_restricted_release_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
) -> pd.DataFrame:
    """Layer D-events: 限售解禁数据 → date×symbol 面板（全市场查询后过滤）。"""
    try:
        df = data_source.get_restricted_release(symbol=None)
    except API_EXCEPTIONS as e:
        logger.debug("build_restricted_release_cube: %s", e)
        return pd.DataFrame(columns=["date", "symbol"])
    if df is None or getattr(df, "empty", True):
        return pd.DataFrame(columns=["date", "symbol"])
    if "symbol" in df.columns:
        df = df[df["symbol"].isin(symbols)]
    df = _standardize_daily_frame(df)
    if df is None:
        return pd.DataFrame(columns=["date", "symbol"])
    td = pd.DatetimeIndex([pd.Timestamp(d) for d in trading_dates])
    df = df[df["date"].isin(td)]
    for col in list(df.columns):
        if col not in ("date", "symbol"):
            df = df.rename(columns={col: f"events_{col}"})
    return df


def build_performance_forecast_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
) -> pd.DataFrame:
    """Layer D-events: 业绩预告数据 → date×symbol 面板。"""
    return _build_per_symbol_events_cube(
        symbols=symbols,
        trading_dates=trading_dates,
        end_date=end_date,
        data_source=data_source,
        fetch_func=_fetch_performance_forecast,
        cube_name="build_performance_forecast_cube",
    )


def build_repurchase_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
) -> pd.DataFrame:
    """Layer D-events: 回购数据 → date×symbol 面板。"""
    return _build_per_symbol_events_cube(
        symbols=symbols,
        trading_dates=trading_dates,
        end_date=end_date,
        data_source=data_source,
        fetch_func=_fetch_repurchase,
        cube_name="build_repurchase_cube",
    )


def build_audit_opinion_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
) -> pd.DataFrame:
    """Layer D-events: 审计意见数据 → date×symbol 面板。"""
    return _build_per_symbol_events_cube(
        symbols=symbols,
        trading_dates=trading_dates,
        end_date=end_date,
        data_source=data_source,
        fetch_func=_fetch_audit_opinion,
        cube_name="build_audit_opinion_cube",
    )


def build_dividend_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
) -> pd.DataFrame:
    """Layer D-events: 分红数据 → date×symbol 面板。"""
    return _build_per_symbol_events_cube(
        symbols=symbols,
        trading_dates=trading_dates,
        end_date=end_date,
        data_source=data_source,
        fetch_func=_fetch_dividend,
        cube_name="build_dividend_cube",
    )


def build_analyst_forecast_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
) -> pd.DataFrame:
    """Layer D-analyst: 分析师一致预期 → date×symbol 面板。"""
    rows: list[pd.DataFrame] = []
    for sym in symbols:
        try:
            df = data_source.get_analyst_forecast(sym, end_date=end_date)
        except API_EXCEPTIONS as e:
            logger.debug("build_analyst_forecast_cube: %s: %s", sym, e)
            continue
        if df is None or getattr(df, "empty", True):
            continue
        date_col = None
        for c in ["report_date", "pub_date", "date", "announce_date"]:
            if c in df.columns:
                date_col = c
                break
        if date_col is None:
            continue
        keep_cols = [date_col]
        for c in ["eps_mean", "eps_min", "eps_max", "year"]:
            if c in df.columns:
                keep_cols.append(c)
        out = df[keep_cols].copy()
        out = out.rename(columns={date_col: "date"})
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        out["symbol"] = sym
        rows.append(out)
    if not rows:
        return pd.DataFrame(columns=["date", "symbol"])
    panel = pd.concat(rows, ignore_index=True)
    td = pd.DatetimeIndex([pd.Timestamp(d) for d in trading_dates])
    panel = panel[panel["date"].isin(td)]
    for col in list(panel.columns):
        if col not in ("date", "symbol"):
            panel = panel.rename(columns={col: f"analyst_{col}"})
    return panel


def build_external_csv_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,  # noqa: ARG001
    csv_dir: str | None = None,
    csv_files: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Layer D-external: 外部 CSV 数据 → date×symbol 面板。"""
    if csv_dir is None and csv_files is None:
        return pd.DataFrame(columns=["date", "symbol"])
    from pathlib import Path

    files_to_load: dict[str, str] = {}
    if csv_files:
        files_to_load = csv_files
    elif csv_dir:
        csv_path = Path(csv_dir)
        if csv_path.exists():
            for csv_file in sorted(csv_path.glob("*.csv")):
                col_name = csv_file.stem
                files_to_load[col_name] = str(csv_file)
    if not files_to_load:
        return pd.DataFrame(columns=["date", "symbol"])
    frames: list[pd.DataFrame] = []
    for col_name, file_path in files_to_load.items():
        try:
            df = pd.read_csv(file_path, dtype={"symbol": str})
        except Exception as e:
            logger.debug("build_external_csv_cube: %s: %s", file_path, e)
            continue
        if df.empty:
            continue
        sym_col = None
        for c in ["symbol", "code", "stock_code", "ts_code"]:
            if c in df.columns:
                sym_col = c
                break
        if sym_col is None and df.index.name in ("symbol", "code"):
            df = df.reset_index()
            sym_col = "symbol" if df.index.name == "symbol" else "code"
        if sym_col is None:
            continue
        val_col = None
        for c in [col_name, "value", "score", "factor_value"]:
            if c in df.columns:
                val_col = c
                break
        if val_col is None:
            val_col = [c for c in df.columns if c != sym_col][0]
        date_col = None
        for c in ["date", "trade_date", "report_date"]:
            if c in df.columns:
                date_col = c
                break
        if date_col:
            out = df[[sym_col, date_col, val_col]].copy()
            out = out.rename(
                columns={
                    sym_col: "symbol",
                    date_col: "date",
                    val_col: f"ext_{col_name}",
                }
            )
            out["date"] = pd.to_datetime(out["date"], errors="coerce")
        else:
            out = df[[sym_col, val_col]].copy()
            out = out.rename(columns={sym_col: "symbol", val_col: f"ext_{col_name}"})
            date_frames = [out.assign(date=pd.Timestamp(d)) for d in trading_dates]
            out = pd.concat(date_frames, ignore_index=True)
        frames.append(out)
    if not frames:
        return pd.DataFrame(columns=["date", "symbol"])
    panel = frames[0]
    for f in frames[1:]:
        panel = panel.merge(f, on=["date", "symbol"], how="outer")
    td = pd.DatetimeIndex([pd.Timestamp(d) for d in trading_dates])
    panel = panel[panel["date"].isin(td)]
    panel = panel[panel["symbol"].isin(symbols)]
    return panel.reset_index(drop=True)


def build_ohlcv_cube(
    data_dir: str,
    symbols: list[str],
    start_date: str,
    end_date: str,
    adjust: str = "qfq",
) -> pd.DataFrame:
    """从 parquet 目录构建 OHLCV 行情宽表。

    列包含 date、symbol、open/high/low/close、volume、amount。
    ``adjust`` 用于 hive 分区/列上的复权过滤（若无元数据则回退为不按复权过滤）。
    """
    adj = adjust or SUBKEY_OHLCV_QFQ
    base = Path(data_dir)
    pq_list = sorted(base.glob("*/data.parquet"))
    if not pq_list:
        logger.warning("No parquet matches %s/*/data.parquet", data_dir)
        cols = ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]
        return pd.DataFrame(columns=cols)

    con = duckdb.connect(":memory:")
    try:
        glob_pat = str(base / "*/data.parquet")
        return query_long_ohlcv(
            con,
            glob_pat,
            list(symbols),
            start_date,
            end_date,
            adjust=adj,
            include_amount=True,
        )
    finally:
        con.close()


def _financial_frame_with_pub(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """保证存在 ``pub_date`` 列以便与交易日对齐。

    - 若已有 ``pub_date`` 直接使用；
    - 否则使用 ``report_date`` / ``date`` / ``DatetimeIndex`` 回退；
    - 无存量的数据源（仅报告期索引）则用索引作为发布时间代理，与遗留
      ``get_financial``（报告期对齐）一致性优先于真实公告滞后。
    """
    if df is None or getattr(df, "empty", True):
        return None
    if "pub_date" in df.columns:
        out = df.copy()
        out["pub_date"] = pd.to_datetime(out["pub_date"], errors="coerce")
        return out
    idx_name = df.index.name
    if idx_name is not None and idx_name in df.columns:
        df = df.rename_axis(index="_idx_renamed")
    work = df.reset_index(drop=False)
    if "report_date" in work.columns:
        dt = pd.to_datetime(work["report_date"], errors="coerce")
    elif "date" in work.columns:
        dt = pd.to_datetime(work["date"], errors="coerce")
    elif "pub_date" in work.columns:
        dt = pd.to_datetime(work["pub_date"], errors="coerce")
    else:
        # reset_index：索引列名常为 'index'
        cand = work.iloc[:, 0]
        dt = pd.to_datetime(cand, errors="coerce")
    bad = getattr(dt, "isna", lambda: ())()
    try:
        n_bad = int(bad.sum())  # type: ignore[union-attr]
    except TypeError:
        n_bad = int(pd.Series(dt).isna().sum())
    if n_bad == len(dt):
        return None
    out = work.copy()
    out["pub_date"] = dt
    return out


def _merge_financial_tables(
    sym_data: dict[FinancialTable, pd.DataFrame],
    fields: set[str] | None,
) -> pd.DataFrame | None:
    """合并三张财务表为 DataFrame[pub_date x fields]。

    income → income_* 前缀；cashflow → cf_*；balance 保持列名（除 pub_date）。
    """
    prefix_map: dict[FinancialTable, str] = {
        "income": "income_",
        "balance": "",
        "cashflow": "cf_",
    }
    all_parts: dict[str, pd.Series] = {}
    for table_name, df in sym_data.items():
        framed = _financial_frame_with_pub(df)
        if framed is None or framed.empty:
            continue
        prefix = prefix_map.get(table_name, f"{table_name}_")
        idx = pd.to_datetime(framed["pub_date"], errors="coerce")
        for col in framed.columns:
            if col == "pub_date":
                continue
            prefixed = prefix + col
            if fields is not None and col not in fields and prefixed not in fields:
                continue
            key = prefixed
            all_parts[key] = pd.Series(framed[col].values, index=idx)
    if not all_parts:
        return None
    return pd.DataFrame(all_parts).sort_index()


def build_financial_cube(
    *,
    symbols: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
    trading_dates: list[str],
    period: ReportPeriod = "quarterly",
    fields: set[str] | None = None,
    normalize_tables: bool = False,
) -> pd.DataFrame:
    """财务 Layer B：按 pub_date 首发、向交易日 reindex 后 ffill。

    Args:
        normalize_tables: True 时对 income/balance/cashflow 先走与 ``financials`` 模块
                          一致的 ``_normalize_*``，便于与遗留 ``compute_batch`` 口径对齐。
    """
    start_ts = pd.Timestamp(start_date) if start_date else None
    end_ts = pd.Timestamp(end_date) if end_date else None
    income_map = data_source.get_financial_batch(symbols, "income", period=period)
    balance_map = data_source.get_financial_batch(symbols, "balance", period=period)
    cash_map = data_source.get_financial_batch(symbols, "cashflow", period=period)

    traders: dict[FinancialTable, Any] | None = None
    if normalize_tables:
        from analysis_v2.factors import financials as fin

        traders = {
            "income": fin._normalize_income,
            "balance": fin._normalize_balance,
            "cashflow": fin._normalize_cashflow,
        }

    trading_idx = pd.DatetimeIndex(pd.to_datetime(trading_dates))
    frames: list[pd.DataFrame] = []

    for sym in symbols:
        sym_data: dict[FinancialTable, pd.DataFrame] = {}
        if sym in income_map:
            sym_data["income"] = income_map[sym]
        if sym in balance_map:
            sym_data["balance"] = balance_map[sym]
        if sym in cash_map:
            sym_data["cashflow"] = cash_map[sym]

        if normalize_tables and traders is not None:
            for lbl in ("income", "balance", "cashflow"):
                raw_t = sym_data.get(lbl)
                if raw_t is None:
                    continue
                fn = traders[lbl]
                norm_df = fn(raw_t)
                if norm_df is not None and not getattr(norm_df, "empty", True):
                    sym_data[lbl] = norm_df

        combined = _merge_financial_tables(sym_data, fields)
        if combined is None or combined.empty:
            continue

        if start_ts is not None:
            combined = combined.loc[combined.index >= start_ts]
        if end_ts is not None:
            combined = combined.loc[combined.index <= end_ts]
        if combined.empty:
            continue

        union_idx = combined.index.union(trading_idx).sort_values()
        aligned = combined.reindex(union_idx).ffill().reindex(trading_idx)
        aligned = aligned.copy()
        aligned["date"] = aligned.index
        aligned["symbol"] = sym
        frames.append(aligned.reset_index(drop=True))

    if not frames:
        return pd.DataFrame(columns=["date", "symbol"])

    return pd.concat(frames, ignore_index=True)


def build_valuation_cube(
    *,
    symbols: list[str],
    start_date: str,
    end_date: str,
    trading_dates: list[str],
    data_source: AbstractDataSource,
    fields: set[str] | None = None,
) -> pd.DataFrame:
    """估值宽表：按交易日对齐、按 symbol 拼接为 long 格式 (date, symbol, …)。"""
    if not symbols or not trading_dates:
        return pd.DataFrame(columns=["date", "symbol"])

    trading_idx = pd.DatetimeIndex(pd.to_datetime(trading_dates))
    frames: list[pd.DataFrame] = []
    for sym in symbols:
        try:
            raw = data_source.get_valuation(
                sym, start_date=start_date, end_date=end_date
            )
        except API_EXCEPTIONS:
            continue
        if raw is None or getattr(raw, "empty", True):
            continue
        if not isinstance(raw, pd.DataFrame):
            continue
        if isinstance(raw.index, pd.DatetimeIndex):
            df = raw.sort_index()
        elif "date" in raw.columns:
            dt = pd.to_datetime(raw["date"], errors="coerce")
            df = raw.set_index(dt).sort_index()
        else:
            df = raw
        union_idx = df.index.union(trading_idx).sort_values()
        aligned = df.reindex(union_idx).ffill().reindex(trading_idx)
        if fields is not None:
            keep = [c for c in aligned.columns if c in fields]
            aligned = aligned[keep]
        aligned = aligned.copy()
        aligned["date"] = aligned.index
        aligned["symbol"] = sym
        frames.append(aligned.reset_index(drop=True))

    if not frames:
        return pd.DataFrame(columns=["date", "symbol"])

    return pd.concat(frames, ignore_index=True)


def register_standard_data_cubes(
    *,
    symbols: list[str],
    trading_dates: list[str],
    start_date: str,
    end_date: str,
    data_source: AbstractDataSource,
    adjust: str = SUBKEY_OHLCV_QFQ,
    data_dir: str | None = None,
    populate_financial: bool = False,
    financial_normalize_when_populated: bool = True,
    populate_valuation: bool = False,
    populate_market: bool = True,
    populate_sentiment: bool = True,
    populate_industry: bool = False,
    industry_level: IndustryLevel = "sw_l1",
    macro_indicators: list[str] | None = None,
    populate_news: bool = False,
    populate_index: bool = False,
    populate_north_holdings: bool = False,
    populate_events: bool = False,
    populate_analyst_forecast: bool = False,
    populate_external_csv: bool = False,
    external_csv_dir: str | None = None,
) -> None:
    """将流水线区间内的 Layer B/C/D 立方体写入 ``DataCubeRegistry``。

    默认 **不** 预加载全截面财务（内存与 IO 成本高）；需要 ``Factor.inputs`` 走
    financial 批量路径时，将 ``populate_financial=True`` 或由单票 ``compute`` 在
    ``Factor._fetch_inputs_single`` 中按需拼装。

    ``market`` / ``sentiment`` 缺数据时静默跳过（仅 debug 日志）。
    """
    adj = adjust or SUBKEY_OHLCV_QFQ

    if data_dir:
        ohlcv = build_ohlcv_cube(data_dir, symbols, start_date, end_date, adjust=adj)
        if ohlcv is not None and not ohlcv.empty:
            DataCubeRegistry.register(
                DataCubeRegistry.build_key("ohlcv", start_date, end_date, adj),
                ohlcv,
            )

    if populate_financial:
        fq = build_financial_cube(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            data_source=data_source,
            trading_dates=trading_dates,
            period="quarterly",
            fields=None,
            normalize_tables=financial_normalize_when_populated,
        )
        if not fq.empty:
            DataCubeRegistry.register(
                DataCubeRegistry.build_key(
                    "financial", start_date, end_date, SUBKEY_FINANCIAL_QUARTERLY
                ),
                fq,
            )
        fa = build_financial_cube(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            data_source=data_source,
            trading_dates=trading_dates,
            period="annual",
            fields=None,
            normalize_tables=financial_normalize_when_populated,
        )
        if not fa.empty:
            DataCubeRegistry.register(
                DataCubeRegistry.build_key(
                    "financial", start_date, end_date, SUBKEY_FINANCIAL_ANNUAL
                ),
                fa,
            )

    if populate_valuation:
        val = build_valuation_cube(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            trading_dates=trading_dates,
            data_source=data_source,
            fields=None,
        )
        if not val.empty:
            DataCubeRegistry.register(
                DataCubeRegistry.build_key(
                    "valuation", start_date, end_date, SUBKEY_VALUATION_DEFAULT
                ),
                val,
            )

    if populate_market:
        mkt = build_market_macro_broadcast_cube(
            symbols=symbols,
            trading_dates=trading_dates,
            start_date=start_date,
            end_date=end_date,
            data_source=data_source,
            indicators=macro_indicators,
        )
        if not mkt.empty:
            DataCubeRegistry.register(
                DataCubeRegistry.build_key(
                    "market", start_date, end_date, SUBKEY_MARKET_MACRO_BUNDLE
                ),
                mkt,
            )

    if populate_sentiment:
        sen = build_sentiment_north_money_cube(
            symbols=symbols,
            trading_dates=trading_dates,
            start_date=start_date,
            end_date=end_date,
            data_source=data_source,
        )
        if not sen.empty:
            DataCubeRegistry.register(
                DataCubeRegistry.build_key(
                    "sentiment", start_date, end_date, SUBKEY_SENTIMENT_NORTH
                ),
                sen,
            )

    if populate_industry:
        ind = build_industry_cube(
            symbols=symbols,
            trading_dates=trading_dates,
            data_source=data_source,
            level=industry_level,
        )
        if not ind.empty:
            DataCubeRegistry.register(
                DataCubeRegistry.build_key(
                    "industry",
                    start_date,
                    end_date,
                    _SUBKEY_TO_LEVEL[industry_level],
                ),
                ind,
            )

    if populate_news:
        nws = build_news_cube(
            symbols=symbols,
            trading_dates=trading_dates,
            start_date=start_date,
            end_date=end_date,
            data_source=data_source,
        )
        if not nws.empty:
            DataCubeRegistry.register(
                DataCubeRegistry.build_key(
                    "news", start_date, end_date, SUBKEY_NEWS_DEFAULT
                ),
                nws,
            )

    if populate_index:
        idx = build_index_cube(
            symbols=symbols,
            trading_dates=trading_dates,
            start_date=start_date,
            end_date=end_date,
            data_source=data_source,
        )
        if not idx.empty:
            DataCubeRegistry.register(
                DataCubeRegistry.build_key(
                    "index", start_date, end_date, SUBKEY_INDEX_DEFAULT
                ),
                idx,
            )

    if populate_north_holdings:
        nh = build_north_holdings_cube(
            symbols=symbols,
            trading_dates=trading_dates,
            start_date=start_date,
            end_date=end_date,
            data_source=data_source,
        )
        if not nh.empty:
            DataCubeRegistry.register(
                DataCubeRegistry.build_key(
                    "sentiment", start_date, end_date, SUBKEY_NORTH_HOLDINGS
                ),
                nh,
            )

    if populate_events:
        for evt_type, evt_builder in [
            ("shareholder", build_shareholder_cube),
            ("dividend", build_dividend_cube),
            ("pledge", build_equity_pledge_cube),
            ("restricted", build_restricted_release_cube),
            ("forecast", build_performance_forecast_cube),
            ("repurchase", build_repurchase_cube),
            ("audit", build_audit_opinion_cube),
        ]:
            evt = evt_builder(
                symbols=symbols,
                trading_dates=trading_dates,
                start_date=start_date,
                end_date=end_date,
                data_source=data_source,
            )
            if not evt.empty:
                DataCubeRegistry.register(
                    DataCubeRegistry.build_key(
                        "events", start_date, end_date, evt_type
                    ),
                    evt,
                )

    if populate_analyst_forecast:
        af = build_analyst_forecast_cube(
            symbols=symbols,
            trading_dates=trading_dates,
            start_date=start_date,
            end_date=end_date,
            data_source=data_source,
        )
        if not af.empty:
            DataCubeRegistry.register(
                DataCubeRegistry.build_key(
                    "analyst", start_date, end_date, SUBKEY_ANALYST_FORECAST
                ),
                af,
            )

    if populate_external_csv:
        ext = build_external_csv_cube(
            symbols=symbols,
            trading_dates=trading_dates,
            start_date=start_date,
            end_date=end_date,
            data_source=data_source,
            csv_dir=external_csv_dir,
        )
        if not ext.empty:
            DataCubeRegistry.register(
                DataCubeRegistry.build_key(
                    "external", start_date, end_date, SUBKEY_EXTERNAL_CSV
                ),
                ext,
            )


def build_industry_cube(
    *,
    symbols: list[str],
    trading_dates: list[str],
    data_source: AbstractDataSource,
    level: IndustryLevel = "sw_l1",
) -> pd.DataFrame:
    """行业分类 data cube — (date × symbol) panel，含 one-hot + 行业名称。

    列: date, symbol, industry_name, industry_{each_industry_key} (one-hot 0/1).
    ``level`` 支持 sw_l1 / sw_l2 / sw_l3 / zhongxin_l1；默认申万一级。
    """

    try:
        raw = data_source.get_industry_classification(symbols, level=level)
    except API_EXCEPTIONS as e:
        logger.debug("build_industry_cube: get_industry_classification: %s", e)
        return pd.DataFrame(columns=["date", "symbol", "industry_name"])

    if raw is None or getattr(raw, "empty", True):
        return pd.DataFrame(columns=["date", "symbol", "industry_name"])

    if "symbol" not in raw.columns:
        return pd.DataFrame(columns=["date", "symbol", "industry_name"])

    if "industry" not in raw.columns and len(raw.columns) >= 2:
        tmp = raw.copy()
        tmp.columns = ["symbol", "industry"]
        raw = tmp

    industry_map: dict[str, str] = dict(
        zip(raw["symbol"].astype(str), raw["industry"].astype(str))
    )

    if level == "sw_l1":
        from ..factors.industry import SHENWAN_L1_INDUSTRIES, normalize_industry_name

        norm_map = {s: normalize_industry_name(v) for s, v in industry_map.items()}
        industry_keys = SHENWAN_L1_INDUSTRIES
    else:
        norm_map = industry_map
        unique_industries = sorted(set(norm_map.values()) - {"Unknown", ""})
        industry_keys = {k: k for k in unique_industries}

    trading_idx = pd.DatetimeIndex(pd.to_datetime(trading_dates))
    rows: list[dict] = []
    for d in trading_idx:
        d_str = str(d.date())
        for sym in symbols:
            ind_name = norm_map.get(str(sym), "")
            row: dict[str, str | float] = {
                "date": d_str,
                "symbol": sym,
                "industry_name": ind_name,
            }
            for cn, ck in industry_keys.items():
                row[f"industry_{ck}"] = 1.0 if ind_name == cn else 0.0
            rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["date", "symbol", "industry_name"])

    return pd.DataFrame(rows)


class DataCubeRegistry:
    """进程内立方体缓存 — 供 ``Factor._fetch_inputs_batch`` 读取；键格式见模块顶部。"""

    _store: ClassVar[dict[str, pd.DataFrame]] = {}

    @classmethod
    def register(cls, key: str, df: pd.DataFrame) -> None:
        cls._store[key] = df

    @classmethod
    def get(cls, key: str) -> pd.DataFrame | None:
        return cls._store.get(key)

    @classmethod
    def clear(cls) -> None:
        cls._store.clear()

    @classmethod
    def build_key(
        cls,
        source: str,
        start_date: str,
        end_date: str,
        adjust: str = "",
    ) -> str:
        return f"{source}|{start_date}|{end_date}|{adjust}"
