"""
数据质量评分卡 — 完整性、准确性、时效性、一致性、可用性五个维度评分。

Each scorer returns a dict with at least "score" (0.0~1.0) and "weight".
"""

from __future__ import annotations

import logging
import os
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.evaluation.data_quality import (
    ALL_CONFIGS,
    available_sources,
    compare_sources,
    fetch_from_sources,
    get_random_symbols,
)

logger = logging.getLogger(__name__)


def score_completeness() -> dict[str, Any]:
    """完整性 — 检查本地 Parquet 存储的覆盖率."""
    from analysis_v2.core.config import MARKET_DATA_DIR

    base = Path(MARKET_DATA_DIR)

    results: dict[str, Any] = {}
    table_stats: dict[str, dict] = {}

    daily_dir = base / "daily"
    if daily_dir.exists():
        for table_dir in sorted(daily_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            table_name = table_dir.name
            date_dirs = sorted(table_dir.glob("date=*"))
            total_dates = len(date_dirs)
            total_symbols = set()
            total_rows = 0

            sample_dates = (
                date_dirs[:5] + date_dirs[-5:] if len(date_dirs) > 10 else date_dirs
            )
            for dd in sample_dates:
                try:
                    parts = list(dd.glob("*.parquet"))
                    if not parts:
                        continue
                    p = parts[0]
                    cols = ["symbol"] if "stock" in table_name else None
                    df = pd.read_parquet(p, columns=cols)
                    total_rows += len(df)
                    if "symbol" in df.columns:
                        total_symbols.update(df["symbol"].dropna().unique())
                except Exception:
                    pass
            table_stats[table_name] = {
                "type": "daily",
                "dates": total_dates,
                "symbols": len(total_symbols),
                "rows": total_rows,
            }

    meta_dir = base / "meta"
    if meta_dir.exists():
        for f in sorted(meta_dir.glob("*.parquet")):
            table_name = f.stem
            try:
                df = pd.read_parquet(f)
                table_stats[table_name] = {
                    "type": "meta",
                    "rows": len(df),
                    "cols": len(df.columns),
                }
            except Exception:
                pass

    q_dir = base / "quarterly"
    if q_dir.exists():
        for f in sorted(q_dir.glob("*.parquet")):
            table_name = f.stem
            try:
                df = pd.read_parquet(f)
                table_stats[table_name] = {
                    "type": "quarterly",
                    "rows": len(df),
                    "symbols": df["symbol"].nunique() if "symbol" in df.columns else 0,
                }
            except Exception:
                pass

    expected_tables = {
        "stock_daily",
        "stock_valuation",
        "index_daily",
        "stock_info",
        "trading_calendar",
        "finance_indicators",
    }
    found_tables = set(table_stats.keys())
    coverage = len(found_tables & expected_tables) / len(expected_tables)

    stock_daily_dates = table_stats.get("stock_daily", {}).get("dates", 0)
    date_score = min(stock_daily_dates / 252, 1.0)

    score = 0.6 * coverage + 0.4 * date_score

    return {
        "score": round(score, 4),
        "weight": 0.25,
        "coverage": coverage,
        "date_score": date_score,
        "tables": table_stats,
    }


def score_accuracy(
    n_samples: int = 10,
) -> dict[str, Any]:
    """准确性 — 多源交叉比对."""
    _TOKEN_SOURCES = {
        "tushare": "ANALYSIS_TUSHARE_TOKEN",
        "lixinger": "ANALYSIS_LIXINGER_TOKEN",
    }

    def _has_token(s):
        env_var = _TOKEN_SOURCES.get(s)
        return env_var is None or bool(os.environ.get(env_var))

    sources = [
        s
        for s in available_sources()
        if s in ("eastmoney", "tushare") and _has_token(s)
    ]
    if len(sources) < 2:
        return {"score": 0.5, "weight": 0.35, "error": "数据源不足，无法交叉比对"}

    symbols = get_random_symbols(n_samples, seed=42)
    if not symbols:
        return {"score": 0.0, "weight": 0.35, "error": "无法获取股票列表"}

    total_checks = 0
    total_passed = 0
    config = ALL_CONFIGS["stock_daily"]()

    for sym in symbols[:n_samples]:
        results = fetch_from_sources(
            sources,
            config.method,
            sym,
            end_date=datetime.now().strftime("%Y-%m-%d"),
            count=5,
            per_source_timeout=20,
        )
        summary = compare_sources(results, config, symbol=sym)
        total_checks += summary.total_checks - summary.missing_data_count
        total_passed += summary.passed_checks

    score = total_passed / total_checks if total_checks else 0.0
    return {
        "score": round(score, 4),
        "weight": 0.35,
        "total_checks": total_checks,
        "total_passed": total_passed,
        "samples": len(symbols),
        "sources_used": sources,
        "note": "无可用数据源对(需要至少2个源同时返回有效数据)"
        if total_checks == 0
        else "",
    }


def score_freshness() -> dict[str, Any]:
    """时效性 — 最新数据日期."""
    from analysis_v2.core.config import MARKET_DATA_DIR

    base = Path(MARKET_DATA_DIR)
    daily_dir = base / "daily"

    today = datetime.now().date()
    latest_dates: dict[str, date] = {}

    if daily_dir.exists():
        for table_dir in sorted(daily_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            date_dirs = table_dir.glob("date=*")
            dates_list = []
            for dd in date_dirs:
                try:
                    d_str = dd.name.replace("date=", "")
                    dates_list.append(datetime.strptime(d_str, "%Y-%m-%d").date())
                except ValueError:
                    pass
            if dates_list:
                latest_dates[table_dir.name] = max(dates_list)

    if not latest_dates:
        return {"score": 0.0, "weight": 0.20, "error": "无日期数据"}

    scores = {}
    for table, ld in latest_dates.items():
        days_ago = (today - ld).days
        if days_ago <= 2:
            scores[table] = 1.0
        elif days_ago <= 7:
            scores[table] = 0.8
        elif days_ago <= 30:
            scores[table] = 0.5
        elif days_ago <= 90:
            scores[table] = 0.2
        else:
            scores[table] = 0.0

    weights = defaultdict(lambda: 0.1)
    weights["stock_daily"] = 0.3
    weights["stock_valuation"] = 0.2
    weights["index_daily"] = 0.15

    weighted_score = sum(
        scores.get(t, 0) * weights.get(t, 0.1)
        for t in set(list(scores.keys()) + list(weights.keys()))
    ) / sum(
        weights.get(t, 0.1) for t in set(list(scores.keys()) + list(weights.keys()))
    )

    return {
        "score": round(weighted_score, 4),
        "weight": 0.20,
        "latest_dates": {k: str(v) for k, v in latest_dates.items()},
        "days_ago": {k: (today - v).days for k, v in latest_dates.items()},
    }


def score_consistency(n_symbols: int = 10) -> dict[str, Any]:
    """一致性 — 检查连续交易日是否有异常跳变."""
    from analysis_v2.data import DataSourceContext

    symbols = get_random_symbols(n_symbols, seed=47)
    if not symbols:
        return {"score": 0.0, "weight": 0.10, "error": "无法获取股票"}

    total_checks = 0
    abnormal_count = 0

    try:
        ds = DataSourceContext.get_data_source()
        for sym in symbols[:n_symbols]:
            df = ds.get_stock_daily(
                sym, end_date=datetime.now().strftime("%Y-%m-%d"), count=30
            )
            if df is None or df.empty or len(df) < 2:
                continue
            closes = df["close"].values
            for i in range(1, len(closes)):
                total_checks += 1
                prev, curr = closes[i - 1], closes[i]
                if prev > 0 and curr > 0:
                    pct_change = abs(curr - prev) / prev
                    if pct_change > 0.2:
                        abnormal_count += 1
    except Exception:
        pass

    score = 1.0 - (abnormal_count / total_checks) if total_checks else 0.5
    return {
        "score": round(max(score, 0.0), 4),
        "weight": 0.10,
        "total_checks": total_checks,
        "abnormal_jumps": abnormal_count,
    }


def score_availability() -> dict[str, Any]:
    """可用性 — 测试各数据源 API 响应成功率."""
    _TOKEN_SOURCES = {
        "tushare": "ANALYSIS_TUSHARE_TOKEN",
        "lixinger": "ANALYSIS_LIXINGER_TOKEN",
    }
    _HANGING_SOURCES = {"baostock"}

    sources = [
        s
        for s in available_sources()
        if s not in _HANGING_SOURCES
        and (s not in _TOKEN_SOURCES or os.environ.get(_TOKEN_SOURCES[s]))
    ]
    if not sources:
        return {"score": 0.0, "weight": 0.10, "error": "无可用数据源"}

    success = 0
    timing = []
    config = ALL_CONFIGS["stock_daily"]()
    test_symbol = "000001.SZ"
    end = datetime.now().strftime("%Y-%m-%d")

    from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed

    def _test(src_name: str) -> tuple:
        t0 = time.monotonic()
        try:
            results = fetch_from_sources(
                [src_name], config.method, test_symbol, end_date=end, count=1
            )
            elapsed = time.monotonic() - t0
            fr = results.get(src_name)
            if fr and fr.data is not None and not fr.data.empty:
                return src_name, elapsed, True
            return src_name, elapsed, False
        except Exception:
            elapsed = time.monotonic() - t0
            return src_name, elapsed, False

    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        fut_map = {pool.submit(_test, s): s for s in sources}
        try:
            for fut in as_completed(fut_map, timeout=25):
                src_name, elapsed, ok = fut.result()
                timing.append((src_name, elapsed if ok else None))
                if ok:
                    success += 1
        except TimeoutError:
            for s in sources:
                if not any(t[0] == s for t in timing):
                    timing.append((s, None))

    total = len(sources)
    score = success / total if total else 0.0
    avg_time = (
        np.mean([t for _, t in timing if t is not None])
        if any(t for _, t in timing if t is not None)
        else 0
    )

    return {
        "score": round(score, 4),
        "weight": 0.10,
        "success": success,
        "total": total,
        "avg_response_time": round(avg_time, 3),
        "source_timing": timing,
    }
