"""将原始数据展开为 raw_ 前缀列，附加到因子结果中"""

from __future__ import annotations

import contextlib
import logging
import time as _time

import numpy as np
import pandas as pd

from analysis_v2.core.schemas import build_flatten_config as _build_flatten_config
from analysis_v2.data.abstract_data_source import DataSourceContext

logger = logging.getLogger(__name__)

FLATTEN_CONFIG = _build_flatten_config()

# raw_cache 中 session_cache_enabled=False 的表 → 方法名
_LAZY_LOAD_TABLES: dict[str, str] = {
    "money_flow": "get_money_flow",
    "north_holdings": "get_north_money_holdings",
}


def batch_format_raw_data(
    dates: list[str], symbols: list[str]
) -> dict[str, pd.DataFrame]:
    """批量展开原始数据：逐一日期调用 format_raw_data 并合并结果。"""
    result: dict[str, pd.DataFrame] = {}
    for i, date in enumerate(dates, 1):
        logger.info("batch_format_raw_data: date %d/%d (%s)", i, len(dates), date)
        t0 = _time.time()
        try:
            df = format_raw_data(date, symbols)
            result[date] = df
        except Exception as e:
            logger.warning("batch_format_raw_data failed for %s: %s", date, e)
        logger.info(
            "batch_format_raw_data: date %d/%d (%s) done in %.1fs",
            i,
            len(dates),
            date,
            _time.time() - t0,
        )
    return result


def format_raw_data(date: str, symbols: list[str]) -> pd.DataFrame:
    """展开原始数据列。

    优先使用 SessionDataSource 直接缓存访问 + numpy 向量化提取；
    否则退化为逐 symbol 方法调用（兼容非 SessionDataSource 场景）。
    """
    from analysis_v2.data.session_cache import SessionDataSource

    ds = DataSourceContext.get_data_source()
    rows: list[dict] = [{"date": date, "symbol": s} for s in symbols]

    if isinstance(ds, SessionDataSource):
        _expand_via_cache(rows, ds, date)
    else:
        _expand_via_methods(rows, ds, date)

    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ═══════════════════════════════════════════════════════════════
# SessionDataSource 批量展开 — 直接访问内部缓存
# ═══════════════════════════════════════════════════════════════


def _expand_via_cache(rows: list[dict], ds, date: str) -> None:
    """对每个数据源批量展开，避免 per-symbol × per-formatter 嵌套函数调用。"""
    target_ts = pd.Timestamp(date)

    _ensure_lazy_tables(ds)
    _extract_ops = [
        ("daily", _extract_daily, (rows, ds._daily, target_ts)),
        ("valuation", _extract_valuation, (rows, ds._valuation, target_ts)),
        ("lagged_tables", _extract_lagged_tables, (rows, ds._raw_cache, target_ts)),
        ("single_tables", _extract_single_tables, (rows, ds._raw_cache, target_ts)),
        ("industry", _extract_industry, (rows, ds)),
    ]
    for name, fn, args in _extract_ops:
        t0 = _time.time()
        fn(*args)
        elapsed = _time.time() - t0
        if elapsed > 0.5:  # noqa: PLR2004
            logger.info("  cache extract %s took %.1fs", name, elapsed)


def _ensure_lazy_tables(ds) -> None:
    """对 session_cache_disabled 的表触发 lazy batch load（一次性加载所有 symbol）。"""
    for table_name, method_name in _LAZY_LOAD_TABLES.items():
        cache = ds._raw_cache.get(table_name, {})
        if cache and any(
            isinstance(v, pd.DataFrame) and not v.empty for v in cache.values()
        ):
            continue
        with contextlib.suppress(Exception):
            getattr(ds, method_name)(ds._symbols[0])


def _sym_key(s: str) -> str:
    return s.lower()


def _extract_fields(data: np.ndarray, cols: list[str], prefix: str, row: dict) -> None:
    """从 numpy 矩阵中提取 field×lag 值到 row dict。"""
    n = data.shape[0]
    for j, field in enumerate(cols):
        for lag in range(n):
            row[f"raw_{prefix}_{field}_lag{lag}"] = data[n - 1 - lag, j]


def _extract_daily(rows: list[dict], daily_cache, target_ts: pd.Timestamp) -> None:
    """日线行情：_daily 缓存 + numpy .to_numpy() 取代 iterrows。"""
    cfg = FLATTEN_CONFIG.get("daily", {})
    if not cfg.get("enabled"):
        return
    max_lag = cfg["max_lag"]
    fields = cfg["fields"]

    for row in rows:
        sym = _sym_key(row["symbol"])
        df = daily_cache.get(sym, {}).get("qfq")
        if df is None or df.empty:
            continue
        recent = df[df.index <= target_ts]
        n = len(recent)
        if n == 0:
            continue
        n_use = min(n, max_lag)

        cols = [f for f in fields if f in recent.columns]
        if not cols:
            continue
        data = recent[cols].to_numpy()
        for j, field in enumerate(cols):
            for lag in range(n_use):
                row[f"raw_daily_{field}_lag{lag}"] = data[n - 1 - lag, j]


def _extract_valuation(
    rows: list[dict],
    valuation_cache,
    target_ts: pd.Timestamp,
) -> None:
    """估值：_valuation 缓存 + numpy .to_numpy() 取代 iterrows。"""
    cfg = FLATTEN_CONFIG.get("valuation", {})
    if not cfg.get("enabled"):
        return
    max_lag = cfg["max_lag"]
    fields = cfg["fields"]

    for row in rows:
        sym = _sym_key(row["symbol"])
        df = valuation_cache.get(sym)
        if df is None or df.empty:
            continue
        recent = df[df.index <= target_ts]
        n = len(recent)
        if n == 0:
            continue
        n_use = min(n, max_lag)

        cols = [f for f in fields if f in recent.columns]
        if not cols:
            continue
        data = recent[cols].to_numpy()
        for j, field in enumerate(cols):
            for lag in range(n_use):
                row[f"raw_valuation_{field}_lag{lag}"] = data[n - 1 - lag, j]


def _extract_lagged_tables(
    rows: list[dict],
    raw_cache,
    target_ts: pd.Timestamp,
) -> None:
    """raw_cache 中需要多期 lag 的表（如 money_flow）。"""
    _lagged_names = {"money_flow"}
    for table_name, cfg in FLATTEN_CONFIG.items():
        if table_name not in _lagged_names:
            continue
        if not cfg.get("enabled"):
            continue
        _extract_table_lagged(
            rows,
            raw_cache.get(table_name, {}),
            target_ts,
            table_name,
            cfg,
        )


def _extract_table_lagged(
    rows: list[dict],
    cache: dict,
    target_ts: pd.Timestamp,
    table_name: str,
    cfg: dict,
) -> None:
    """从缓存中提取单张表的多期 lag 数据。"""
    max_lag = cfg.get("max_lag", 1)
    fields = cfg["fields"]

    for row in rows:
        sym = _sym_key(row["symbol"])
        df = cache.get(sym)
        if df is None or df.empty:
            continue
        recent = df[df.index <= target_ts]
        n = len(recent)
        if n == 0:
            continue
        n_use = min(n, max_lag)
        cols = [f for f in fields if f in recent.columns]
        if not cols:
            continue
        data = recent[cols].to_numpy()
        for j, field in enumerate(cols):
            for lag in range(n_use):
                row[f"raw_{table_name}_{field}_lag{lag}"] = data[n - 1 - lag, j]


def _extract_single_tables(
    rows: list[dict],
    raw_cache,
    target_ts: pd.Timestamp,
) -> None:
    """raw_cache 中只需最新期的表（财务指标、股东户数、分析师预测、财务状况表等）。"""
    _single_names = {
        "finance_indicators",
        "north_holdings",
        "shareholder",
        "analyst_forecast",
        "financial_income",
        "financial_balance",
        "financial_cashflow",
        "restricted_release",
        "performance_forecast",
        "audit_opinion",
    }
    for table_name, cfg in FLATTEN_CONFIG.items():
        if table_name not in _single_names:
            continue
        if not cfg.get("enabled"):
            continue
        _extract_table_single(
            rows,
            raw_cache.get(table_name, {}),
            table_name,
            cfg,
            target_ts,
        )


def _extract_table_single(
    rows: list[dict],
    cache: dict,
    table_name: str,
    cfg: dict,
    target_ts: pd.Timestamp,
) -> None:
    """从缓存中提取单张表的最新期数据（需按日期过滤避免前视偏差）。"""
    fields = cfg["fields"]

    for row in rows:
        sym = _sym_key(row["symbol"])
        df = cache.get(sym)
        if df is None or df.empty:
            continue
        recent = df[df.index <= target_ts]
        if recent.empty:
            continue
        last = recent.iloc[-1]
        for field in fields:
            val = last.get(field)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                row[f"raw_{table_name}_{field}"] = val


def _extract_industry(rows: list[dict], ds) -> None:
    """行业分类：ds._industry 缓存，首次 miss 触发 lazy load。"""
    cfg = FLATTEN_CONFIG.get("industry", {})
    if not cfg.get("enabled"):
        return
    fields = cfg["fields"]

    for row in rows:
        sym = _sym_key(row["symbol"])
        ind = ds._industry.get(sym)
        if ind is None:
            with contextlib.suppress(Exception):
                ind = ds.get_stock_industry(sym) or {}
                ds._industry[sym] = ind
        for field in fields:
            if field in ind:
                row[f"raw_industry_{field}"] = ind[field]


# ═══════════════════════════════════════════════════════════════
# Fallback：通过方法调用逐 symbol 展开（非 SessionDataSource）
# ═══════════════════════════════════════════════════════════════


def _expand_via_methods(rows: list[dict], ds, date: str) -> None:
    """逐 symbol 方法调用，兼容原始行为。"""
    _format_ops = [
        ("daily", _fmt_lagged_daily),
        ("valuation", _fmt_lagged_valuation),
        ("finance_indicators", _fmt_latest),
        ("money_flow", _fmt_lagged),
        ("north_holdings", _fmt_latest),
        ("industry", _fmt_industry),
        ("shareholder", _fmt_latest),
        ("analyst_forecast", _fmt_latest),
        ("restricted_release", _fmt_latest),
        ("performance_forecast", _fmt_latest),
        ("audit_opinion", _fmt_latest),
        ("financial_income", _fmt_latest),
        ("financial_balance", _fmt_latest),
        ("financial_cashflow", _fmt_latest),
    ]

    for row in rows:
        symbol = row["symbol"]
        for op_name, op_fn in _format_ops:
            cfg = FLATTEN_CONFIG.get(op_name)
            if not cfg or not cfg.get("enabled"):
                continue
            try:
                op_fn(row, ds, symbol, date, cfg, op_name)
            except Exception as e:
                logger.debug("Fallback %s failed for %s: %s", op_name, symbol, e)


def _fmt_lagged_daily(row, ds, symbol, date, cfg, _name):
    try:
        daily = ds.get_stock_daily(symbol, end_date=date, count=400, adjust="qfq")
        if daily.empty:
            return
        recent = daily.tail(cfg["max_lag"])
        cols = [f for f in cfg["fields"] if f in recent.columns]
        if not cols:
            return
        data = recent[cols].to_numpy()
        n = data.shape[0]
        for j, field in enumerate(cols):
            for lag in range(n):
                row[f"raw_daily_{field}_lag{lag}"] = data[n - 1 - lag, j]
    except Exception as e:
        logger.warning("raw_daily failed for %s on %s: %s", symbol, date, e)


def _fmt_lagged_valuation(row, ds, symbol, date, cfg, _name):
    try:
        val = ds.get_valuation(symbol, end_date=date)
        if isinstance(val, dict):
            val = val.get(symbol, pd.DataFrame())
        if val.empty:
            return
        recent = val.tail(cfg["max_lag"])
        cols = [f for f in cfg["fields"] if f in recent.columns]
        if not cols:
            return
        data = recent[cols].to_numpy()
        n = data.shape[0]
        for j, field in enumerate(cols):
            for lag in range(n):
                row[f"raw_valuation_{field}_lag{lag}"] = data[n - 1 - lag, j]
    except Exception as e:
        logger.warning("raw_valuation failed for %s on %s: %s", symbol, date, e)


def _fmt_lagged(row, ds, symbol, date, cfg, prefix):
    """通用 lagged 提取（money_flow 等）。"""
    _method_map = {
        "money_flow": "get_money_flow",
    }
    method_name = _method_map.get(prefix)
    if not method_name:
        return
    try:
        df = getattr(ds, method_name)(symbol, end_date=date)
        if df.empty:
            return
        recent = df.tail(cfg["max_lag"])
        cols = [f for f in cfg["fields"] if f in recent.columns]
        if not cols:
            return
        data = recent[cols].to_numpy()
        n = data.shape[0]
        for j, field in enumerate(cols):
            for lag in range(n):
                row[f"raw_{prefix}_{field}_lag{lag}"] = data[n - 1 - lag, j]
    except Exception as e:
        logger.warning("raw_%s failed for %s on %s: %s", prefix, symbol, date, e)


def _fmt_latest(row, ds, symbol, date, cfg, prefix):
    """通用最新一期提取（财报、北向、股东等）。"""
    _method_map = {
        "finance_indicators": "get_finance_indicators",
        "north_holdings": "get_north_money_holdings",
        "shareholder": "get_shareholder_data",
        "analyst_forecast": "get_analyst_forecast",
        "restricted_release": "get_restricted_release",
        "performance_forecast": "get_performance_forecast",
        "audit_opinion": "get_audit_opinion",
        "financial_income": ("get_financial", "income"),
        "financial_balance": ("get_financial", "balance"),
        "financial_cashflow": ("get_financial", "cashflow"),
    }
    info = _method_map.get(prefix)
    if not info:
        return

    try:
        if isinstance(info, tuple):
            method_name, table_type = info
            df = getattr(ds, method_name)(symbol, table_type)
        else:
            df = getattr(ds, info)(symbol, end_date=date)

        if df.empty:
            return
        last = df.iloc[-1]
        for field in cfg["fields"]:
            val = last.get(field)
            if val is not None and not (isinstance(val, float) and pd.isna(val)):
                row[f"raw_{prefix}_{field}"] = val
    except Exception as e:
        logger.warning("raw_%s failed for %s on %s: %s", prefix, symbol, date, e)


def _fmt_industry(row, ds, symbol, _date, cfg, _name):
    try:
        ind = ds.get_stock_industry(symbol)
        if ind:
            for field in cfg["fields"]:
                if field in ind:
                    row[f"raw_industry_{field}"] = ind[field]
    except Exception as e:
        logger.warning("raw_industry failed for %s: %s", symbol, e)
