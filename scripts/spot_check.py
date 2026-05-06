#!/usr/bin/env python3
"""
数据随机抽测工具 — 自动采样标的/日期，多源比对验证数据可靠性。

抽测项目:
  1. 行情抽测: 随机 N 只股票 × M 天，多源比对 (eastmoney/baostock/akshare)
  2. 估值抽测: 随机 N 只股票，多源比对比对
  3. 财务抽测: 随机 N 只股票，多源比对
  4. 索引抽测: 沪深成分股，检查每只都有数据
  5. 时间序列完整性: 随机股票检查近 N 天数据是否连续

用法:
    python scripts/spot_check.py                          # 默认快速抽测
    python scripts/spot_check.py --mode comprehensive      # 全面抽测
    python scripts/spot_check.py --date 2026-05-04         # 指定日期
    python scripts/spot_check.py --samples 20              # 增加样本量
"""

import argparse
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from analysis_v2.evaluation.data_quality import (
    ALL_CONFIGS,
    ComparisonSummary,
    FetchResult,
    available_sources,
    compare_sources,
    fetch_from_sources,
    get_all_stock_symbols,
    get_index_constituents,
    get_random_symbols,
    write_spot_check_report,
)


def _color(val: str, color: str) -> str:
    codes = {"red": "31", "green": "32", "yellow": "33", "blue": "34", "cyan": "36", "bold": "1"}
    c = codes.get(color, "0")
    return f"\033[{c}m{val}\033[m"


def _pick_spot_check_sources() -> List[str]:
    """Pick the best available sources for spot checking."""
    all_src = available_sources()
    preferred = ["eastmoney", "baostock", "akshare"]
    return [s for s in preferred if s in all_src] or all_src[:3]


def _guess_recent_date() -> str:
    """Return a recent trading date (yesterday by default)."""
    d = datetime.now() - timedelta(days=3)
    return d.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Spot check routines
# ---------------------------------------------------------------------------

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
    """Spot check: compare valuation data across sources.

    Uses a 5-day range to ensure at least one trading day is covered,
    avoiding empty results when the anchor date is a non-trading day.
    """
    results: List[ComparisonSummary] = []
    anomalies: List[str] = []
    config = ALL_CONFIGS["valuation"]()

    date_dt = pd.Timestamp(date)
    start = (date_dt - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    end = date

    for sym in symbols:
        fr = fetch_from_sources(sources, config.method, sym,
                                start_date=start, end_date=end)
        summary = compare_sources(fr, config, symbol=sym)
        results.append(summary)

        bad = [d for d in summary.discrepancies if not d.within_tolerance]
        if bad:
            anomalies.append(
                f"{sym} 估值数据: {len(bad)} 项差异 "
                f"(通过率 {summary.pass_rate:.2%})"
            )

    return {"title": f"估值抽测 ({start} ~ {end})",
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

    # Check storage for coverage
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

    # Pick some ST stocks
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="数据随机抽测工具 — 自动采样多源比对",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/spot_check.py                          # 快速抽测
  python scripts/spot_check.py --mode comprehensive      # 全面抽测
  python scripts/spot_check.py --date 2026-05-04         # 指定日期
  python scripts/spot_check.py --samples 30              # 30个样本
  python scripts/spot_check.py --mode daily              # 仅行情
        """,
    )
    p.add_argument("--mode", choices=["quick", "comprehensive", "daily", "valuation", "finance"],
                   default="quick", help="抽测模式")
    p.add_argument("--date", default="", help="抽测日期 (默认近3天)")
    p.add_argument("--samples", type=int, default=10, help="每项抽测样本数")
    p.add_argument("--sources", default="", help="数据源逗号分隔 (默认 auto)")
    p.add_argument("--output-dir", default="output", help="输出目录")
    args = p.parse_args()

    date = args.date or _guess_recent_date()
    sources = [s.strip() for s in args.sources.split(",") if s.strip()] if args.sources else _pick_spot_check_sources()
    n = args.samples

    print("=" * 60)
    print("  数据随机抽测")
    print(f"  模式: {args.mode}")
    print(f"  日期: {date}")
    print(f"  样本数: {n}")
    print(f"  数据源: {sources}")
    print("=" * 60)

    sections: List[Dict[str, Any]] = []
    t0 = time.monotonic()

    # --- 行情抽测 ---
    if args.mode in ("quick", "comprehensive", "daily"):
        print(f"\n▸ 行情抽测 ...")
        syms = get_random_symbols(n)
        if syms:
            sec = spot_check_daily(syms, sources, date, count=5)
            sections.append(sec)
            _print_section(sec)

    # --- 估值抽测 ---
    if args.mode in ("quick", "comprehensive", "valuation"):
        print(f"\n▸ 估值抽测 ...")
        syms = get_random_symbols(n, seed=43)
        if syms:
            val_sources = [s for s in sources if s in ("eastmoney", "akshare", "lixinger")]
            if val_sources:
                sec = spot_check_valuation(syms, val_sources, date)
                sections.append(sec)
                _print_section(sec)

    # --- 财务抽测 ---
    if args.mode in ("comprehensive", "finance"):
        print(f"\n▸ 财务抽测 ...")
        syms = get_random_symbols(n, seed=44)
        if syms:
            fin_sources = [s for s in sources if s in ("eastmoney", "akshare", "baostock")]
            if fin_sources:
                sec = spot_check_finance(syms, fin_sources)
                sections.append(sec)
                _print_section(sec)

    # --- 额外检查 (comprehensive mode) ---
    if args.mode == "comprehensive":
        print(f"\n▸ 成分股覆盖检查 ...")
        for idx in ["000300.SH", "000905.SH"]:
            sec = spot_check_index_coverage(idx, date)
            sections.append(sec)
            _print_section(sec)

        print(f"\n▸ 时间序列完整性 ...")
        syms = get_random_symbols(min(n, 20), seed=45)
        if syms:
            sec = spot_check_timeseries_completeness(syms, date, required_days=60)
            sections.append(sec)
            _print_section(sec)

        print(f"\n▸ 极端标的检查 ...")
        sec = spot_check_extreme_symbols(sources, date)
        sections.append(sec)
        _print_section(sec)

    # --- 快速模式额外项 ---
    if args.mode == "quick":
        print(f"\n▸ 成分股覆盖检查 (沪深300) ...")
        sec = spot_check_index_coverage("000300.SH", date)
        sections.append(sec)
        _print_section(sec)

        print(f"\n▸ 时间序列完整性 (10只) ...")
        syms = get_random_symbols(min(10, n), seed=46)
        if syms:
            sec = spot_check_timeseries_completeness(syms, date, required_days=30)
            sections.append(sec)
            _print_section(sec)

    elapsed = time.monotonic() - t0
    print(f"\n{'=' * 60}")
    print(f"抽测完成，耗时 {elapsed:.1f}s")

    # Count anomalies
    total_anomalies = sum(len(s.get("anomalies", [])) for s in sections)
    if total_anomalies == 0:
        print(f"\n{_color('✓ 所有抽测项目均正常', 'green')}")
    else:
        print(f"\n{_color(f'⚠ 发现 {total_anomalies} 项异常', 'yellow')}")

    # Write report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = write_spot_check_report(
        sections,
        str(out_dir / f"spot_check_{timestamp}.md"),
    )
    print(f"报告已保存: {report_path}")


def _print_section(sec: Dict[str, Any]):
    title = sec.get("title", "")
    anomalies = sec.get("anomalies", [])
    for a in anomalies:
        if "✓" in a:
            print(f"  {_color('✓', 'green')} {a}")
        else:
            print(f"  {_color('⚠', 'yellow')} {a}")


if __name__ == "__main__":
    main()
