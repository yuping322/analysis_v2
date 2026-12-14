"""
自动化数据质量验证调度器 — 支持每日快速验证 / 每周全面验证。

用法:
    run_validation(mode="daily")
    run_validation(mode="weekly")
    run_validation(mode="trust-matrix")
"""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from analysis_v2.core.config import TEMP_VALIDATION_DIR

from ._terminal import colorize as _color
from .comparator import ALL_CONFIGS
from .comparison_runner import run_comparison
from .consistency import (
    ANCHOR_DATES,
    check_historical_consistency,
    check_timeseries_correlation,
)
from .report import write_spot_check_report
from .source_registry import registry
from .sources import available_sources
from .symbols import get_random_symbols
from .trust import check_source_warnings, format_trust_matrix, generate_trust_matrix

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = str(TEMP_VALIDATION_DIR)


def _guess_recent_date() -> str:
    d = datetime.now(timezone.utc) - timedelta(days=3)
    return d.strftime("%Y-%m-%d")


def _pick_sources(method: str) -> list[str]:
    return registry.get_qa_sources(method)


def _print_section(title: str, lines: list[str], indent: str = "  ") -> None:
    print(f"\n{_color('▸', 'cyan')} {title}")
    for line in lines:
        print(f"{indent}{line}")


# ---------------------------------------------------------------------------
# Validation modes
# ---------------------------------------------------------------------------


def run_daily_validation(out_dir: Path) -> int:
    """Daily quick check: 10 stocks × spot check + source availability."""
    now_utc = datetime.now(timezone.utc)
    print(f"\n{'=' * 60}")
    print(f"  每日数据质量验证 — {now_utc.strftime('%Y-%m-%d %H:%M:%S')} UTC")
    print(f"{'=' * 60}")

    date = _guess_recent_date()
    start_5d = (
        datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        - timedelta(days=5)
    ).strftime("%Y-%m-%d")
    start_15d = (
        datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        - timedelta(days=15)
    ).strftime("%Y-%m-%d")
    n_samples = 10
    anomaly_count = 0

    sources = available_sources()
    print(f"\n可用数据源: {len(sources)} — {', '.join(sources)}")

    method = "stock_daily"
    src = _pick_sources(method)
    warnings = check_source_warnings(src, ALL_CONFIGS[method]().method)
    for w in warnings:
        print(f"  {_color('⚠', 'yellow')} {w}")

    syms = get_random_symbols(n_samples)
    sections: list[dict[str, Any]] = []
    if syms:
        results: list[Any] = run_comparison(
            method, syms, src, start_date=start_15d, end_date=date, count=5
        )
        anomalies: list[str] = []
        for sym, summary in zip(syms, results, strict=True):
            if not summary.comparable:
                anomalies.append(
                    f"{sym} 日线行情: 无法比对 ({summary.not_comparable_reason})"
                )
                anomaly_count += 1
                continue
            bad = [d for d in summary.discrepancies if not d.within_tolerance]
            if bad:
                rate_str = (
                    "N/A"
                    if math.isnan(summary.pass_rate)
                    else f"{summary.pass_rate:.2%}"
                )
                anomalies.append(
                    f"{sym} 日线行情: {len(bad)} 项差异 (通过率 {rate_str})"
                )
                anomaly_count += 1
        sections.append(
            {
                "title": f"日线行情抽测 ({date})",
                "results": results,
                "anomalies": anomalies,
                "notes": [],
            }
        )

    val_src = _pick_sources("valuation")
    if len(val_src) >= 2:
        syms_v = get_random_symbols(min(n_samples, 5), seed=43)
        results_v = run_comparison(
            "valuation", syms_v, val_src, start_date=start_5d, end_date=date
        )
        anomalies_v: list[str] = []
        for sym, summary in zip(syms_v, results_v, strict=True):
            if not summary.comparable:
                anomalies_v.append(
                    f"{sym} 估值数据: 无法比对 ({summary.not_comparable_reason})"
                )
                anomaly_count += 1
                continue
            bad = [d for d in summary.discrepancies if not d.within_tolerance]
            if bad:
                rate_str = (
                    "N/A"
                    if math.isnan(summary.pass_rate)
                    else f"{summary.pass_rate:.2%}"
                )
                anomalies_v.append(
                    f"{sym} 估值数据: {len(bad)} 项差异 (通过率 {rate_str})"
                )
                anomaly_count += 1
        sections.append(
            {
                "title": f"估值抽测 ({start_5d} ~ {date})",
                "results": results_v,
                "anomalies": anomalies_v,
                "notes": [],
            }
        )

    report_path = write_spot_check_report(
        sections,
        str(
            out_dir
            / f"daily_validation_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.md"
        ),
    )
    _print_section("报告已保存", [f"{report_path}"])

    total_checks = sum(
        s.total_checks for sec in sections for s in sec.get("results", [])
    )
    total_passed = sum(
        s.passed_checks for sec in sections for s in sec.get("results", [])
    )
    total_missing = sum(
        s.missing_data_count for sec in sections for s in sec.get("results", [])
    )
    total_val = total_checks - total_missing
    rate = total_passed / total_val if total_val > 0 else float("nan")
    rate_display = (
        _color("N/A", "yellow")
        if math.isnan(rate)
        else _color(f"{rate:.2%}", "green" if rate >= 0.95 else "yellow")
    )
    print(f"\n{'=' * 60}")
    print(f"验证完成: {total_checks} 项检查, {rate_display} 通过率")
    print(f"  异常: {anomaly_count} 项")
    print(f"  数据缺失: {total_missing}")
    print(f"{'=' * 60}")

    return anomaly_count


def run_weekly_validation(out_dir: Path) -> int:
    """Weekly comprehensive validation."""
    print(f"\n{'=' * 60}")
    print(
        f"  每周全面数据质量验证 — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC"
    )
    print(f"{'=' * 60}")

    anomaly_count = run_daily_validation(out_dir)

    print(f"\n{_color('▸', 'cyan')} 历史锚点一致性检查")
    sources = _pick_sources("stock_daily")
    syms = get_random_symbols(5, seed=42)
    hist_result = check_historical_consistency(
        symbols=syms,
        sources=sources,
        method="stock_daily",
        anchor_dates=ANCHOR_DATES,
    )
    if "error" in hist_result:
        print(f"  {_color('⚠', 'yellow')} 历史锚点检查错误: {hist_result['error']}")
        anomaly_count += 1
    for sym, results in hist_result.get("results", {}).items():
        for r in results:
            summary = r["summary"]
            if not summary.comparable:
                print(
                    f"  {_color('⚠', 'yellow')} {sym} @ {r['anchor_date']}: "
                    f"无法比对 ({summary.not_comparable_reason})"
                )
                anomaly_count += 1
            elif summary.failed_checks > 0:
                print(
                    f"  {_color('⚠', 'yellow')} {sym} @ {r['anchor_date']}: "
                    f"{summary.failed_checks} 项差异"
                )
                anomaly_count += 1
            elif not r["has_data"]:
                print(f"  {_color('⚠', 'yellow')} {sym} @ {r['anchor_date']}: 无数据")
            else:
                print(f"  {_color('✓', 'green')} {sym} @ {r['anchor_date']}: 通过")

    print(f"\n{_color('▸', 'cyan')} 时序相关性检查")
    for sym in get_random_symbols(3, seed=47):
        corr_result = check_timeseries_correlation(
            symbol=sym,
            sources=sources,
            count=60,
        )
        for pair, info in corr_result.get("correlations", {}).items():
            status = _color("✓", "green") if info.get("pass") else _color("✗", "red")
            r_val = info.get("pearson_r")
            r_str = f"{r_val:.6f}" if r_val is not None else "N/A"
            print(
                f"  {status} {sym} | {pair}: r={r_str} (n={info.get('n_overlap', 0)})"
            )
            if not info.get("pass"):
                anomaly_count += 1

    print(f"\n{_color('▸', 'cyan')} 生成可信度矩阵")
    matrix = generate_trust_matrix(n_samples=3)
    matrix_md = format_trust_matrix(matrix)
    matrix_path = (
        out_dir
        / f"trust_matrix_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.md"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix_path.write_text(matrix_md, encoding="utf-8")
    print(f"  已保存: {matrix_path}")

    return anomaly_count


def run_trust_matrix(out_dir: Path) -> None:
    """Only generate trust matrix."""
    print(f"\n{'=' * 60}")
    print(
        f"  可信度矩阵生成 — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC"
    )
    print(f"{'=' * 60}")

    matrix = generate_trust_matrix(n_samples=5)
    matrix_md = format_trust_matrix(matrix)
    path = (
        out_dir
        / f"trust_matrix_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.md"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(matrix_md, encoding="utf-8")
    print(matrix_md)
    print(f"\n已保存: {path}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_validation(
    mode: str = "daily",
    output_dir: str = DEFAULT_OUTPUT_DIR,
    no_cache: bool = False,
) -> dict[str, Any]:
    """自动化数据质量验证调度器，返回结果摘要"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if no_cache:
        try:
            from analysis_v2.data.context import DataSourceContext

            ds = DataSourceContext.get_data_source()
            if hasattr(ds, "invalidate_cache"):
                ds.invalidate_cache()
                print("已清除数据源缓存")
        except Exception as exc:
            logger.debug("Cache invalidation failed: %s", exc)

    t0 = time.monotonic()
    if mode == "daily":
        anomaly_count = run_daily_validation(out_dir)
    elif mode == "weekly":
        anomaly_count = run_weekly_validation(out_dir)
    elif mode == "trust-matrix":
        run_trust_matrix(out_dir)
        anomaly_count = 0
    else:
        raise ValueError(f"未知模式: {mode}")

    elapsed = time.monotonic() - t0
    print(f"\n总耗时: {elapsed:.1f}s")

    summary = {
        "mode": mode,
        "elapsed": elapsed,
        "anomaly_count": anomaly_count,
        "output_dir": str(out_dir),
        "passed": anomaly_count == 0,
    }

    if anomaly_count > 0:
        print(f"\n{_color(f'⚠ 发现 {anomaly_count} 项异常', 'yellow')}")
    else:
        print(f"\n{_color('✓ 验证通过，无异常', 'green')}")

    return summary
