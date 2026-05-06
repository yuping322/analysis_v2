#!/usr/bin/env python3
"""
自动化数据质量验证调度器 — 支持每日快速验证 / 每周全面验证。

用法:
    # 每日快速验证 (5-10分钟)
    python scripts/run_validation.py --mode daily

    # 每周全面验证 (30-60分钟)
    python scripts/run_validation.py --mode weekly

    # 仅生成可信度矩阵
    python scripts/run_validation.py --mode trust-matrix

    # 指定输出目录
    python scripts/run_validation.py --mode daily --output-dir /tmp/validation
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts.lib.data_quality import (
    ALL_CONFIGS,
    available_sources,
    fetch_from_sources,
    compare_sources,
    get_random_symbols,
    check_historical_consistency,
    check_timeseries_correlation,
    generate_trust_matrix,
    format_trust_matrix,
    write_spot_check_report,
    write_report_to_md,
    ANCHOR_DATES,
    get_source_reliability,
    check_source_warnings,
)


def _guess_recent_date() -> str:
    from datetime import timedelta
    d = datetime.now() - timedelta(days=3)
    return d.strftime("%Y-%m-%d")


def _pick_sources(method: str) -> List[str]:
    all_src = available_sources()
    preferred_map = {
        "stock_daily": ["eastmoney", "tushare", "baostock", "akshare"],
        "valuation": ["eastmoney", "tushare", "lixinger", "akshare"],
        "finance_indicators": ["eastmoney", "akshare"],
        "north_money": ["eastmoney", "tushare"],
        "index_daily": ["eastmoney", "akshare"],
        "money_flow": ["eastmoney"],
    }
    preferred = preferred_map.get(method, all_src[:3])
    return [s for s in preferred if s in all_src] or all_src[:3]


def _color(val: str, color: str) -> str:
    codes = {"red": "31", "green": "32", "yellow": "33", "blue": "34", "cyan": "36", "bold": "1"}
    c = codes.get(color, "0")
    return f"\033[{c}m{val}\033[m"


def _print_section(title: str, lines: List[str], indent: str = "  "):
    print(f"\n{_color('▸', 'cyan')} {title}")
    for l in lines:
        print(f"{indent}{l}")


# ---------------------------------------------------------------------------
# Validation modes
# ---------------------------------------------------------------------------

def run_daily_validation(out_dir: Path) -> int:
    """Daily quick check: 10 stocks × spot check + source availability."""
    print(f"\n{'=' * 60}")
    print(f"  每日数据质量验证 — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 60}")

    date = _guess_recent_date()
    n_samples = 10
    anomaly_count = 0

    # 1. Source availability check
    sources = available_sources()
    print(f"\n可用数据源: {len(sources)} — {', '.join(sources)}")

    # 2. Spot check: stock_daily
    method = "stock_daily"
    src = _pick_sources(method)
    warnings = check_source_warnings(src, ALL_CONFIGS[method]().method)
    for w in warnings:
        print(f"  {_color('⚠', 'yellow')} {w}")

    syms = get_random_symbols(n_samples)
    sections = []
    if syms:
        config = ALL_CONFIGS[method]()
        results: List[Any] = []
        anomalies = []
        for sym in syms:
            fr = fetch_from_sources(src, config.method, sym,
                                    end_date=date, count=5)
            summary = compare_sources(fr, config, symbol=sym)
            results.append(summary)
            bad = [d for d in summary.discrepancies if not d.within_tolerance]
            if bad:
                anomalies.append(
                    f"{sym} 日线行情: {len(bad)} 项差异 "
                    f"(通过率 {summary.pass_rate:.2%})"
                )
                anomaly_count += 1
        sections.append({
            "title": f"日线行情抽测 ({date})",
            "results": results,
            "anomalies": anomalies,
        })

    # 3. Spot check: valuation (if multiple sources available)
    val_src = _pick_sources("valuation")
    if len(val_src) >= 2:
        config = ALL_CONFIGS["valuation"]()
        syms_v = get_random_symbols(min(n_samples, 5), seed=43)
        results_v = []
        anomalies_v = []
        for sym in syms_v:
            fr = fetch_from_sources(val_src, config.method, sym,
                                    start_date=date, end_date=date)
            summary = compare_sources(fr, config, symbol=sym)
            results_v.append(summary)
            bad = [d for d in summary.discrepancies if not d.within_tolerance]
            if bad:
                anomalies_v.append(
                    f"{sym} 估值数据: {len(bad)} 项差异 "
                    f"(通过率 {summary.pass_rate:.2%})"
                )
                anomaly_count += 1
        sections.append({
            "title": f"估值抽测 ({date})",
            "results": results_v,
            "anomalies": anomalies_v,
        })

    # 4. Write report
    report_path = write_spot_check_report(
        sections,
        str(out_dir / f"daily_validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"),
    )
    _print_section("报告已保存", [f"{report_path}"])

    # 5. Print summary
    total_checks = sum(s.total_checks for sec in sections
                       for s in sec.get("results", []))
    total_passed = sum(s.passed_checks for sec in sections
                       for s in sec.get("results", []))
    total_missing = sum(s.missing_data_count for sec in sections
                        for s in sec.get("results", []))
    total_val = total_checks - total_missing
    rate = total_passed / total_val if total_val else 1.0
    print(f"\n{'=' * 60}")
    print(f"验证完成: {total_checks} 项检查, "
          f"{_color(f'{rate:.2%}', 'green' if rate >= 0.95 else 'yellow')} 通过率")
    print(f"  异常: {anomaly_count} 只股票有问题")
    print(f"  数据缺失: {total_missing}")
    print(f"{'=' * 60}")

    return anomaly_count


def run_weekly_validation(out_dir: Path) -> int:
    """Weekly comprehensive validation."""
    print(f"\n{'=' * 60}")
    print(f"  每周全面数据质量验证 — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 60}")

    date = _guess_recent_date()
    anomaly_count = run_daily_validation(out_dir)  # includes daily checks

    # Historical anchor checks
    print(f"\n{_color('▸', 'cyan')} 历史锚点一致性检查")
    sources = _pick_sources("stock_daily")
    syms = get_random_symbols(5, seed=42)
    hist_result = check_historical_consistency(
        symbols=syms,
        sources=sources,
        anchor_dates=ANCHOR_DATES,
    )
    for sym, results in hist_result.get("results", {}).items():
        for r in results:
            summary = r["summary"]
            if summary.failed_checks > 0:
                print(f"  {_color('⚠', 'yellow')} {sym} @ {r['anchor_date']}: "
                      f"{summary.failed_checks} 项差异")
                anomaly_count += 1
            elif not r["has_data"]:
                print(f"  {_color('⚠', 'yellow')} {sym} @ {r['anchor_date']}: 无数据")
            else:
                print(f"  {_color('✓', 'green')} {sym} @ {r['anchor_date']}: 通过")

    # Time series correlation
    print(f"\n{_color('▸', 'cyan')} 时序相关性检查")
    for sym in get_random_symbols(3, seed=47):
        corr_result = check_timeseries_correlation(
            symbol=sym,
            sources=sources,
            count=60,
        )
        for pair, info in corr_result.get("correlations", {}).items():
            status = _color("✓", "green") if info.get("pass") else _color("✗", "red")
            print(f"  {status} {sym} | {pair}: r={info.get('pearson_r', 0):.6f} "
                  f"(n={info.get('n_overlap', 0)})")
            if not info.get("pass"):
                anomaly_count += 1

    # Trust matrix
    print(f"\n{_color('▸', 'cyan')} 生成可信度矩阵")
    matrix = generate_trust_matrix(n_samples=3)
    matrix_md = format_trust_matrix(matrix)
    matrix_path = out_dir / f"trust_matrix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    matrix_path.write_text(matrix_md, encoding="utf-8")
    print(f"  已保存: {matrix_path}")

    return anomaly_count


def run_trust_matrix(out_dir: Path) -> None:
    """Only generate trust matrix."""
    print(f"\n{'=' * 60}")
    print(f"  可信度矩阵生成 — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 60}")

    matrix = generate_trust_matrix(n_samples=5)
    matrix_md = format_trust_matrix(matrix)
    path = out_dir / f"trust_matrix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    path.write_text(matrix_md, encoding="utf-8")
    print(matrix_md)
    print(f"\n已保存: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="自动化数据质量验证调度器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mode", choices=["daily", "weekly", "trust-matrix"],
                   default="daily", help="验证模式")
    p.add_argument("--output-dir", default="output/validation",
                   help="输出目录 (默认 output/validation)")
    p.add_argument("--no-cache", action="store_true", help="清除数据源缓存")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.no_cache:
        try:
            from analysis_v2.data import DataSourceContext
            ds = DataSourceContext.get_data_source()
            if hasattr(ds, "invalidate_cache"):
                ds.invalidate_cache()
                print("已清除数据源缓存")
        except Exception:
            pass

    t0 = time.monotonic()
    if args.mode == "daily":
        anomaly_count = run_daily_validation(out_dir)
    elif args.mode == "weekly":
        anomaly_count = run_weekly_validation(out_dir)
    elif args.mode == "trust-matrix":
        run_trust_matrix(out_dir)
        anomaly_count = 0

    elapsed = time.monotonic() - t0
    print(f"\n总耗时: {elapsed:.1f}s")

    if anomaly_count > 0:
        print(f"\n{_color(f'⚠ 发现 {anomaly_count} 项异常', 'yellow')}")
        sys.exit(1)
    else:
        print(f"\n{_color('✓ 验证通过，无异常', 'green')}")


if __name__ == "__main__":
    main()
