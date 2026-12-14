from __future__ import annotations

import logging
import math
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.core.config import TEMP_VALIDATION_DIR

from ._terminal import colorize as _color
from .comparison_runner import run_comparison
from .report import write_spot_check_report
from .source_registry import registry
from .symbols import get_all_stock_symbols, get_index_constituents, get_random_symbols

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = str(TEMP_VALIDATION_DIR)


def _pick_spot_check_sources() -> list[str]:
    return registry.get_qa_sources("stock_daily")


def _guess_recent_date() -> str:
    """Return a recent trading date (3 days ago by default to avoid weekend gaps)."""
    d = datetime.now(timezone.utc) - timedelta(days=3)
    return d.strftime("%Y-%m-%d")


def _collect_comparison_anomalies(
    symbols: list[str],
    results: list[Any],
    label: str,
) -> list[str]:
    anomalies: list[str] = []
    for sym, summary in zip(symbols, results, strict=True):
        if not summary.comparable:
            anomalies.append(f"{sym} {label}: 无法比对 ({summary.not_comparable_reason})")
            continue
        bad = [d for d in summary.discrepancies if not d.within_tolerance]
        if bad:
            rate_str = (
                "N/A" if math.isnan(summary.pass_rate) else f"{summary.pass_rate:.2%}"
            )
            anomalies.append(f"{sym} {label}: {len(bad)} 项差异 (通过率 {rate_str})")
    return anomalies


def spot_check_daily(
    symbols: list[str],
    sources: list[str],
    end_date: str,
    count: int = 5,
) -> dict[str, Any]:
    """Spot check: compare stock daily data across sources."""
    end_dt = pd.Timestamp(end_date)
    start_date = (end_dt - pd.Timedelta(days=max(count * 3, 14))).strftime("%Y-%m-%d")
    results = run_comparison(
        "stock_daily",
        symbols,
        sources,
        start_date=start_date,
        end_date=end_date,
        count=count,
    )
    anomalies = _collect_comparison_anomalies(symbols, results, "行情数据")
    return {
        "title": f"行情抽测 ({count}天, {end_date})",
        "results": results,
        "anomalies": anomalies,
        "notes": [],
    }


def spot_check_valuation(
    symbols: list[str],
    sources: list[str],
    date: str,
) -> dict[str, Any]:
    """Spot check: compare valuation data across sources."""
    date_dt = pd.Timestamp(date)
    start = (date_dt - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    end = date

    results = run_comparison(
        "valuation", symbols, sources, start_date=start, end_date=end
    )
    anomalies = _collect_comparison_anomalies(symbols, results, "估值数据")
    return {
        "title": f"估值抽测 ({start} ~ {end})",
        "results": results,
        "anomalies": anomalies,
        "notes": [],
    }


def spot_check_finance(
    symbols: list[str],
    sources: list[str],
) -> dict[str, Any]:
    """Spot check: compare financial indicators across sources."""
    results = run_comparison("finance_indicators", symbols, sources)
    anomalies = _collect_comparison_anomalies(symbols, results, "财务指标")
    return {
        "title": "财务指标抽测",
        "results": results,
        "anomalies": anomalies,
        "notes": [],
    }


def spot_check_index_coverage(
    index_symbol: str,
    date: str,
) -> dict[str, Any]:
    """Check that all index constituents have recent daily data."""
    anomalies: list[str] = []
    notes: list[str] = []
    constituents = get_index_constituents(index_symbol, date)
    if not constituents:
        return {
            "title": f"{index_symbol} 成分股覆盖检查",
            "results": [],
            "anomalies": ["无法获取成分股列表"],
            "notes": [],
        }

    from analysis_v2.core.config import MARKET_DATA_DIR

    daily_dir = Path(MARKET_DATA_DIR) / "daily" / "stock_daily"
    stored_symbols: set[str] = set()
    if daily_dir.exists():
        for p in sorted(daily_dir.glob(f"date={date}/*.parquet")):
            try:
                df = pd.read_parquet(p, columns=["symbol"])
                stored_symbols.update(df["symbol"].dropna().astype(str).unique().tolist())
            except Exception as exc:
                logger.debug("Skipping unreadable parquet %s: %s", p, exc)

    missing = [s for s in constituents if s not in stored_symbols]
    if missing:
        anomalies.append(f"{len(missing)} 只成分股缺少 {date} 数据: {missing[:10]}...")
    else:
        notes.append(f"全部 {len(constituents)} 只成分股均有 {date} 数据 ✓")

    return {
        "title": f"{index_symbol} 成分股覆盖检查 ({date})",
        "results": [],
        "anomalies": anomalies,
        "notes": notes,
    }


def spot_check_timeseries_completeness(
    symbols: list[str],
    end_date: str,
    required_days: int = 60,
) -> dict[str, Any]:
    """Check that symbols have continuous data for the last N days."""
    anomalies: list[str] = []
    notes: list[str] = []
    try:
        from analysis_v2.data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
    except Exception as e:
        anomalies.append(f"时间序列检查失败: {e}")
        return {
            "title": f"时间序列完整性检查 (近{required_days}天)",
            "results": [],
            "anomalies": anomalies,
            "notes": notes,
        }

    for sym in symbols:
        try:
            df = ds.get_stock_daily(sym, end_date=end_date, count=max(required_days, 1) + 10)
            if df is None or df.empty:
                anomalies.append(f"{sym}: 无数据")
                continue
            if "date" in df.columns:
                n_dates = int(df["date"].dropna().nunique())
            else:
                n_dates = int(df.index.nunique())
            if required_days > 0 and n_dates < required_days:
                pct = n_dates / required_days * 100
                anomalies.append(
                    f"{sym}: 近 {required_days} 天仅 {n_dates} 个交易日 ({pct:.0f}%)"
                )
        except Exception as e:
            anomalies.append(f"{sym}: 时间序列检查失败 ({e})")

    if symbols and not anomalies:
        notes.append(f"全部 {len(symbols)} 只股票数据连续 ✓")

    return {
        "title": f"时间序列完整性检查 (近{required_days}天)",
        "results": [],
        "anomalies": anomalies,
        "notes": notes,
    }


def spot_check_extreme_symbols(
    sources: list[str],
    date: str,
) -> dict[str, Any]:
    """Check extreme cases: ST stocks, newly listed, micro-cap."""
    anomalies: list[str] = []
    results: list[Any] = []
    all_symbols = get_all_stock_symbols()
    if not all_symbols:
        return {
            "title": "极端标的检查",
            "results": [],
            "anomalies": ["无法获取股票列表"],
            "notes": [],
        }

    try:
        from analysis_v2.data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
        st_symbols: list[str] = []
        try:
            st_list = ds.get_st_stocks()
            if isinstance(st_list, list):
                st_symbols = st_list[:5]
            elif isinstance(st_list, pd.DataFrame) and "symbol" in st_list.columns:
                st_symbols = st_list["symbol"].dropna().unique()[:5].tolist()
        except Exception as exc:
            logger.debug("get_st_stocks unavailable: %s", exc)

        test_symbols = st_symbols or random.sample(
            all_symbols, min(5, len(all_symbols))
        )
        start_date = (pd.Timestamp(date) - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
        results = run_comparison(
            "stock_daily",
            test_symbols,
            sources,
            start_date=start_date,
            end_date=date,
            count=3,
        )
        anomalies.extend(
            _collect_comparison_anomalies(test_symbols, results, "(极端标的)")
        )
    except Exception as e:
        anomalies.append(f"极端标的检查失败: {e}")

    return {
        "title": f"极端标的检查 ({date})",
        "results": results,
        "anomalies": anomalies,
        "notes": [],
    }


def _print_section(sec: dict[str, Any]) -> None:
    for note in sec.get("notes", []):
        print(f"  {_color('✓', 'green')} {note}")
    for a in sec.get("anomalies", []):
        print(f"  {_color('⚠', 'yellow')} {a}")


def run_spot_check(
    mode: str = "quick",
    date: str | None = None,
    samples: int = 10,
    sources: str | None = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> str:
    """随机数据抽查，返回 Markdown 报告路径。"""
    date = date or _guess_recent_date()
    source_list = (
        [s.strip() for s in sources.split(",") if s.strip()]
        if sources
        else _pick_spot_check_sources()
    )
    n = samples

    print("=" * 60)
    print("  数据随机抽测")
    print(f"  模式: {mode}")
    print(f"  日期: {date}")
    print(f"  样本数: {n}")
    print(f"  数据源: {source_list}")
    print("=" * 60)

    sections: list[dict[str, Any]] = []
    t0 = time.monotonic()

    if mode in ("quick", "comprehensive", "daily"):
        print("\n▸ 行情抽测 ...")
        syms = get_random_symbols(n)
        if syms:
            sec = spot_check_daily(syms, source_list, date, count=5)
            sections.append(sec)
            _print_section(sec)

    if mode in ("quick", "comprehensive", "valuation"):
        print("\n▸ 估值抽测 ...")
        syms = get_random_symbols(n, seed=43)
        if syms:
            val_sources = [
                s for s in source_list if s in registry.get_qa_sources("valuation")
            ]
            if val_sources:
                sec = spot_check_valuation(syms, val_sources, date)
                sections.append(sec)
                _print_section(sec)

    if mode in ("comprehensive", "finance"):
        print("\n▸ 财务抽测 ...")
        syms = get_random_symbols(n, seed=44)
        if syms:
            fin_sources = [
                s
                for s in source_list
                if s in registry.get_qa_sources("finance_indicators")
            ]
            if fin_sources:
                sec = spot_check_finance(syms, fin_sources)
                sections.append(sec)
                _print_section(sec)

    if mode == "comprehensive":
        print("\n▸ 成分股覆盖检查 ...")
        for idx in ("000300.SH", "000905.SH"):
            sec = spot_check_index_coverage(idx, date)
            sections.append(sec)
            _print_section(sec)

        print("\n▸ 时间序列完整性 ...")
        syms = get_random_symbols(min(n, 20), seed=45)
        if syms:
            sec = spot_check_timeseries_completeness(syms, date, required_days=60)
            sections.append(sec)
            _print_section(sec)

        print("\n▸ 极端标的检查 ...")
        sec = spot_check_extreme_symbols(source_list, date)
        sections.append(sec)
        _print_section(sec)

    if mode == "quick":
        print("\n▸ 成分股覆盖检查 (沪深300) ...")
        sec = spot_check_index_coverage("000300.SH", date)
        sections.append(sec)
        _print_section(sec)

        print("\n▸ 时间序列完整性 (10只) ...")
        syms = get_random_symbols(min(10, n), seed=46)
        if syms:
            sec = spot_check_timeseries_completeness(syms, date, required_days=30)
            sections.append(sec)
            _print_section(sec)

    elapsed = time.monotonic() - t0
    print(f"\n{'=' * 60}")
    print(f"抽测完成，耗时 {elapsed:.1f}s")

    total_anomalies = sum(len(s.get("anomalies", [])) for s in sections)
    if total_anomalies == 0:
        print(f"\n{_color('✓ 所有抽测项目均正常', 'green')}")
    else:
        print(f"\n{_color(f'⚠ 发现 {total_anomalies} 项异常', 'yellow')}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = write_spot_check_report(
        sections,
        str(out_dir / f"spot_check_{timestamp}.md"),
    )
    print(f"报告已保存: {report_path}")
    return report_path
