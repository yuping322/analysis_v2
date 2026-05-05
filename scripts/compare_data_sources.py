#!/usr/bin/env python3
"""
多源交叉比对工具 — 从多个数据源并行拉取同一数据并逐字段比对。

用法:
    # 比对单只股票日线行情（默认: eastmoney vs baostock vs akshare）
    python scripts/compare_data_sources.py \\
        --method stock_daily \\
        --symbol 000001.SZ \\
        --sources eastmoney,baostock,akshare \\
        --start-date 2026-04-01 \\
        --end-date 2026-04-30

    # 比对多只股票估值数据
    python scripts/compare_data_sources.py \\
        --method valuation \\
        --symbol 000001.SZ,000002.SZ,600519.SH \\
        --sources eastmoney,akshare

    # 列出可用数据源
    python scripts/compare_data_sources.py --list-sources

    # 列出可用比对类型
    python scripts/compare_data_sources.py --list-methods

输出:
    - 终端彩色输出摘要
    - output/compare_{method}_{timestamp}.md 详细报告
    - output/compare_{method}_{timestamp}.csv 差异明细
"""

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.lib.data_quality import (
    ALL_CONFIGS,
    ComparisonConfig,
    ComparisonSummary,
    FetchResult,
    available_sources,
    compare_sources,
    create_source,
    fetch_from_sources,
    write_report_to_md,
)


def _color(val: str, color: str) -> str:
    codes = {"red": "31", "green": "32", "yellow": "33", "blue": "34", "cyan": "36", "bold": "1"}
    c = codes.get(color, "0")
    return f"\033[{c}m{val}\033[0m"


def print_summary(summaries: List[ComparisonSummary]):
    for s in summaries:
        label = s.config.label
        symbol = s.symbol
        rate = s.pass_rate
        total = s.total_checks
        passed = s.passed_checks
        failed = s.failed_checks

        color = "green" if rate >= 0.99 else ("yellow" if rate >= 0.95 else "red")
        print(f"\n  {_color('▸', 'cyan')} {label}: {_color(symbol, 'bold')}")
        print(f"    通过率: {_color(f'{rate:.2%}', color)}  ({passed}/{total})")

        for src, res in s.source_results.items():
            status = _color("✓", "green") if res.data is not None and not res.data.empty else _color("✗", "red")
            elapsed = f"{res.elapsed:.2f}s" if res.elapsed else "-"
            err = f" — {res.error}" if res.error else ""
            print(f"    {status} {src} ({elapsed}){err}")

        bad = [d for d in s.discrepancies if not d.within_tolerance]
        if bad:
            print(f"    {_color(f'差异项: {len(bad)}', 'yellow')}")
            for d in bad[:10]:
                print(f"      {d.date} | {d.field_label}: {d.source_a}={d.value_a:.4f} vs {d.source_b}={d.value_b:.4f} ({d.rel_diff:.2%})")
            if len(bad) > 10:
                print(f"      ... 另有 {len(bad) - 10} 项")
        else:
            print(f"    {_color('全部通过 ✓', 'green')}")


def write_csv(summaries: List[ComparisonSummary], path: str):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["symbol", "data_type", "source_a", "source_b", "date", "field",
                         "value_a", "value_b", "abs_diff", "rel_diff", "within_tolerance"])
        for s in summaries:
            for d in s.discrepancies:
                writer.writerow([
                    d.symbol, s.config.label, d.source_a, d.source_b, d.date,
                    d.field, d.value_a, d.value_b, d.abs_diff, d.rel_diff,
                    d.within_tolerance,
                ])


def run_compare(
    method: str,
    symbols: List[str],
    sources: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    count: Optional[int] = None,
    adjust: str = "qfq",
    output_prefix: str = "output/compare",
) -> List[ComparisonSummary]:
    """Run cross-source comparison for given symbols."""
    config_ctor = ALL_CONFIGS.get(method)
    if config_ctor is None:
        print(f"Unknown method '{method}'. Available: {list(ALL_CONFIGS.keys())}")
        sys.exit(1)

    config = config_ctor()
    summaries: List[ComparisonSummary] = []

    print(f"\n比对类型: {config.label}")
    print(f"标的数量: {len(symbols)}")
    print(f"数据源: {', '.join(sources)}")
    print(f"时间范围: {start_date or '?'} ~ {end_date or '?'}")

    for i, sym in enumerate(symbols):
        print(f"\n[{i+1}/{len(symbols)}] 正在比对 {sym} ...", end=" ", flush=True)

        kwargs = {}
        if config.method == "get_stock_daily":
            kwargs = {"start_date": start_date, "end_date": end_date,
                      "count": count, "adjust": adjust}
        elif config.method in ("get_valuation", "get_finance_indicators",
                               "get_money_flow", "get_index_daily"):
            kwargs = {"start_date": start_date, "end_date": end_date}

        results = fetch_from_sources(sources, config.method, sym, **kwargs)
        summary = compare_sources(results, config, symbol=sym)
        summaries.append(summary)
        rate = summary.pass_rate
        color = "green" if rate >= 0.99 else ("yellow" if rate >= 0.95 else "red")
        print(f"通过率: {_color(f'{rate:.2%}', color)} ({summary.passed_checks}/{summary.total_checks})")

    return summaries


def main():
    p = argparse.ArgumentParser(
        description="多源数据交叉比对工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/compare_data_sources.py --method stock_daily --symbol 000001.SZ --sources eastmoney,baostock --start-date 2026-04-01 --end-date 2026-04-10
  python scripts/compare_data_sources.py --method valuation --symbol 600519.SH --sources eastmoney,akshare,lixinger
  python scripts/compare_data_sources.py --list-sources
        """,
    )
    p.add_argument("--method", choices=list(ALL_CONFIGS.keys()),
                   default="stock_daily", help="比对数据类型")
    p.add_argument("--symbol", default="000001.SZ",
                   help="标的代码，多个用逗号分隔 (如 000001.SZ,000002.SZ)")
    p.add_argument("--sources", default="",
                   help="数据源，逗号分隔 (默认: 全量可用源)")
    p.add_argument("--start-date", default="", help="开始日期 YYYY-MM-DD")
    p.add_argument("--end-date", default="", help="结束日期 YYYY-MM-DD")
    p.add_argument("--count", type=int, default=None, help="最近 N 个交易日")
    p.add_argument("--adjust", default="qfq", choices=["qfq", "hfq", "none"],
                   help="复权类型 (仅 stock_daily)")
    p.add_argument("--list-sources", action="store_true", help="列出可用数据源")
    p.add_argument("--list-methods", action="store_true", help="列出可用比对类型")
    p.add_argument("--output-dir", default="output", help="输出目录")
    args = p.parse_args()

    if args.list_sources:
        print("可用数据源:")
        for s in available_sources():
            print(f"  - {s}")
        return

    if args.list_methods:
        print("可用比对类型:")
        for k, v in ALL_CONFIGS.items():
            cfg = v()
            print(f"  - {k}: {cfg.label} (method: {cfg.method})")
            for field, rule in cfg.fields.items():
                label = rule.label or field
                tol = f"abs={rule.abs_tol}" if rule.abs_tol else f"rel={rule.rel_tol:.0%}"
                print(f"      {field:25s} {label:12s}  {tol}")
        return

    # Resolve sources
    all_sources = available_sources()
    if args.sources:
        sources = [s.strip() for s in args.sources.split(",") if s.strip()]
        unknown = [s for s in sources if s not in all_sources]
        if unknown:
            print(f"未知数据源: {unknown}. 可用: {all_sources}")
            sys.exit(1)
    else:
        config_ctor = ALL_CONFIGS.get(args.method)
        if config_ctor is None:
            print(f"Unknown method '{args.method}'")
            sys.exit(1)
        # Auto-pick relevant sources based on method
        method_name = config_ctor().method
        from analysis_v2.data.router import _METHOD_PRIORITY
        preferred = _METHOD_PRIORITY.get(method_name, [])
        sources = [s for s in preferred if s in all_sources]
        if not sources:
            sources = all_sources[:3]

    symbols = [s.strip() for s in args.symbol.split(",") if s.strip()]

    start = args.start_date or None
    end = args.end_date or None

    print("=" * 60)
    print(f"  多源交叉比对")
    print(f"  方法: {args.method}")
    print(f"  标的: {symbols}")
    print(f"  数据源: {sources}")
    print("=" * 60)

    t0 = time.monotonic()
    summaries = run_compare(
        method=args.method,
        symbols=symbols,
        sources=sources,
        start_date=start,
        end_date=end,
        count=args.count,
        adjust=args.adjust,
    )
    elapsed = time.monotonic() - t0

    # Terminal summary
    print(f"\n{'=' * 60}")
    print(f"比对完成，耗时 {elapsed:.1f}s")
    print_summary(summaries)

    # Write reports
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    md_path = write_report_to_md(
        summaries,
        str(out_dir / f"compare_{args.method}_{timestamp}.md"),
        title=f"多源交叉比对: {args.method}",
    )
    print(f"\n报告已保存: {md_path}")

    csv_path = out_dir / f"compare_{args.method}_{timestamp}.csv"
    write_csv(summaries, str(csv_path))
    print(f"明细已保存: {csv_path}")

    # Success/fail summary
    total_failed = sum(s.failed_checks for s in summaries)
    if total_failed == 0:
        print(f"\n{_color('✓ 所有数据完全一致', 'green')}")
    else:
        print(f"\n{_color(f'⚠ 发现 {total_failed} 项差异，请检查报告', 'yellow')}")


if __name__ == "__main__":
    main()
