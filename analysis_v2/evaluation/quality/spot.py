"""
数据随机抽测 — 自动采样交叉比对数据质量。

Provides spot-check functions for stock_daily, valuation, finance,
index coverage, timeseries completeness, and extreme symbols.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from analysis_v2.evaluation.data_quality import (
    ALL_CONFIGS,
    ComparisonSummary,
    available_sources,
    compare_sources,
    fetch_from_sources,
    get_all_stock_symbols,
    get_index_constituents,
    get_random_symbols,
)

logger = logging.getLogger(__name__)


def _pick_spot_check_sources() -> List[str]:
    all_src = available_sources()
    preferred = ["eastmoney", "baostock", "akshare"]
    return [s for s in preferred if s in all_src] or all_src[:3]


def _guess_recent_date() -> str:
    from datetime import datetime, timedelta
    d = datetime.now() - timedelta(days=3)
    return d.strftime("%Y-%m-%d")


def spot_check_daily(
    symbols: List[str],
    sources: List[str],
    end_date: str,
    count: int = 5,
) -> Dict[str, Any]:
    """Spot check: compare stock daily data across sources."""
    results: List[ComparisonSummary] = []
    anomalies: List[str] = []
    config = ALL_CONFIGS["stock_daily"]()

    for sym in symbols:
        fr = fetch_from_sources(sources, config.method, sym,
                                end_date=end_date, count=count)
        summary = compare_sources(fr, config, symbol=sym)
        results.append(summary)

        bad = [d for d in summary.discrepancies if not d.within_tolerance]
        if bad:
            anomalies.append(
                f"{sym} 行情数据: {len(bad)} 项差异 "
                f"(通过率 {summary.pass_rate:.2%})"
            )

    return {"title": f"行情抽测 ({count}天, {end_date})",
            "results": results, "anomalies": anomalies}


def spot_check_valuation(
    symbols: List[str],
    sources: List[str],
    date: str,
) -> Dict[str, Any]:
    """Spot check: compare valuation data across sources."""
    results: List[ComparisonSummary] = []
    anomalies: List[str] = []
    config = ALL_CONFIGS["valuation"]()

    for sym in symbols:
        fr = fetch_from_sources(sources, config.method, sym,
                                start_date=date, end_date=date)
        summary = compare_sources(fr, config, symbol=sym)
        results.append(summary)

        bad = [d for d in summary.discrepancies if not d.within_tolerance]
        if bad:
            anomalies.append(
                f"{sym} 估值数据: {len(bad)} 项差异 "
                f"(通过率 {summary.pass_rate:.2%})"
            )

    return {"title": f"估值抽测 ({date})",
            "results": results, "anomalies": anomalies}


def spot_check_finance(
    symbols: List[str],
    sources: List[str],
) -> Dict[str, Any]:
    """Spot check: compare financial indicators across sources."""
    results: List[ComparisonSummary] = []
    anomalies: List[str] = []
    config = ALL_CONFIGS["finance_indicators"]()

    for sym in symbols:
        fr = fetch_from_sources(sources, config.method, sym)
        summary = compare_sources(fr, config, symbol=sym)
        results.append(summary)

        bad = [d for d in summary.discrepancies if not d.within_tolerance]
        if bad:
            anomalies.append(
                f"{sym} 财务指标: {len(bad)} 项差异 "
                f"(通过率 {summary.pass_rate:.2%})"
            )

    return {"title": "财务指标抽测",
            "results": results, "anomalies": anomalies}


def spot_check_index_coverage(
    index_symbol: str,
    date: str,
) -> Dict[str, Any]:
    """Check that all index constituents have recent daily data."""
    anomalies: List[str] = []
    constituents = get_index_constituents(index_symbol, date)
    if not constituents:
        return {"title": f"{index_symbol} 成分股覆盖检查",
                "results": [], "anomalies": ["无法获取成分股列表"]}

    from analysis_v2.core.config import MARKET_DATA_DIR
    daily_dir = Path(MARKET_DATA_DIR) / "daily" / "stock_daily"
    stored_symbols = set()
    if daily_dir.exists():
        for p in daily_dir.glob(f"date={date}/part_*.parquet"):
            try:
                df = pd.read_parquet(p, columns=["symbol"])
                stored_symbols.update(df["symbol"].dropna().unique().tolist())
            except Exception:
                pass

    missing = [s for s in constituents if s not in stored_symbols]
    if missing:
        anomalies.append(f"{len(missing)} 只成分股缺少 {date} 数据: {missing[:10]}...")
    else:
        anomalies.append(f"全部 {len(constituents)} 只成分股均有 {date} 数据 ✓")

    return {"title": f"{index_symbol} 成分股覆盖检查 ({date})",
            "results": [], "anomalies": anomalies}


def spot_check_timeseries_completeness(
    symbols: List[str],
    end_date: str,
    required_days: int = 60,
) -> Dict[str, Any]:
    """Check that symbols have continuous data for the last N days."""
    anomalies: List[str] = []
    try:
        from analysis_v2.data import DataSourceContext
        ds = DataSourceContext.get_data_source()

        for sym in symbols:
            df = ds.get_stock_daily(sym, end_date=end_date, count=required_days + 10)
            if df is None or df.empty:
                anomalies.append(f"{sym}: 无数据")
                continue
            dates = sorted(df.index.unique())
            if len(dates) < required_days:
                pct = len(dates) / required_days * 100
                anomalies.append(
                    f"{sym}: 近 {required_days} 天仅 {len(dates)} 个交易日 ({pct:.0f}%)"
                )
        if not anomalies:
            anomalies.append(f"全部 {len(symbols)} 只股票数据连续 ✓")
    except Exception as e:
        anomalies.append(f"时间序列检查失败: {e}")

    return {"title": f"时间序列完整性检查 (近{required_days}天)",
            "results": [], "anomalies": anomalies}


def spot_check_extreme_symbols(
    sources: List[str],
    date: str,
) -> Dict[str, Any]:
    """Check extreme cases: ST stocks, newly listed, micro-cap."""
    anomalies: List[str] = []
    all_symbols = get_all_stock_symbols()
    if not all_symbols:
        return {"title": "极端标的检查", "results": [], "anomalies": ["无法获取股票列表"]}

    try:
        from analysis_v2.data import DataSourceContext
        ds = DataSourceContext.get_data_source()
        st_symbols = []
        try:
            st_list = ds.get_st_stocks()
            if isinstance(st_list, list):
                st_symbols = st_list[:5]
            elif isinstance(st_list, pd.DataFrame) and "symbol" in st_list.columns:
                st_symbols = st_list["symbol"].dropna().unique()[:5].tolist()
        except Exception:
            pass

        test_symbols = st_symbols if st_symbols else random.sample(all_symbols, min(5, len(all_symbols)))
        config = ALL_CONFIGS["stock_daily"]()
        for sym in test_symbols:
            fr = fetch_from_sources(sources, config.method, sym,
                                    end_date=date, count=3)
            summary = compare_sources(fr, config, symbol=sym)
            bad = [d for d in summary.discrepancies if not d.within_tolerance]
            if bad:
                anomalies.append(
                    f"{sym} (极端标的): {len(bad)} 项差异 (通过率 {summary.pass_rate:.2%})"
                )
    except Exception as e:
        anomalies.append(f"极端标的检查失败: {e}")

    return {"title": f"极端标的检查 ({date})",
            "results": [], "anomalies": anomalies}
