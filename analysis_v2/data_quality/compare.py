from __future__ import annotations

import csv
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from analysis_v2.core.config import TEMP_VALIDATION_DIR

from ._terminal import colorize as _color
from .comparator import ALL_CONFIGS, ComparisonSummary
from .comparison_runner import run_comparison
from .report import write_report_to_md
from .sources import available_sources

DEFAULT_OUTPUT_DIR = str(TEMP_VALIDATION_DIR)


def print_summary(summaries: list[ComparisonSummary]) -> None:
    for s in summaries:
        label = s.config.label
        symbol = s.symbol
        rate = s.pass_rate
        valid_total = s.total_checks - s.missing_data_count
        passed = s.passed_checks

        print(f"\n  {_color('▸', 'cyan')} {label}: {_color(symbol, 'bold')}")
        if not s.comparable:
            print(f"    {_color('无法比对', 'red')}: {s.not_comparable_reason}")
        elif math.isnan(rate):
            print(f"    {_color('无有效检查项', 'yellow')}  (0/0)")
        else:
            color = "green" if rate >= 0.99 else ("yellow" if rate >= 0.95 else "red")
            print(f"    通过率: {_color(f'{rate:.2%}', color)}  ({passed}/{valid_total})")

        for src, res in s.source_results.items():
            status = (
                _color("✓", "green")
                if res.data is not None and not res.data.empty
                else _color("✗", "red")
            )
            elapsed = f"{res.elapsed:.2f}s" if res.elapsed is not None else "-"
            err = f" — {res.error}" if res.error else ""
            print(f"    {status} {src} ({elapsed}){err}")

        bad = [d for d in s.discrepancies if not d.within_tolerance]
        if not s.comparable:
            pass
        elif math.isnan(rate):
            pass
        elif bad:
            print(f"    {_color(f'差异项: {len(bad)}', 'yellow')}")
            for d in bad[:10]:
                va = f"{d.value_a:.4f}" if isinstance(d.value_a, (int, float)) and not math.isnan(d.value_a) else "N/A"
                vb = f"{d.value_b:.4f}" if isinstance(d.value_b, (int, float)) and not math.isnan(d.value_b) else "N/A"
                rd = f"{d.rel_diff:.2%}" if isinstance(d.rel_diff, (int, float)) and not math.isnan(d.rel_diff) else "N/A"
                print(
                    f"      {d.date} | {d.field_label}: {d.source_a}={va} vs {d.source_b}={vb} ({rd})"
                )
            if len(bad) > 10:
                print(f"      ... 另有 {len(bad) - 10} 项")
        else:
            print(f"    {_color('全部通过 ✓', 'green')}")


def write_csv(summaries: list[ComparisonSummary], path: str) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "symbol",
                "data_type",
                "source_a",
                "source_b",
                "date",
                "field",
                "value_a",
                "value_b",
                "abs_diff",
                "rel_diff",
                "within_tolerance",
            ]
        )
        for s in summaries:
            for d in s.discrepancies:
                writer.writerow(
                    [
                        d.symbol,
                        s.config.label,
                        d.source_a,
                        d.source_b,
                        d.date,
                        d.field,
                        d.value_a,
                        d.value_b,
                        d.abs_diff,
                        d.rel_diff,
                        d.within_tolerance,
                    ]
                )


def run_compare(
    method: str,
    symbols: list[str],
    sources: list[str],
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    count: int | None = None,
    adjust: str = "qfq",
) -> list[ComparisonSummary]:
    """Run cross-source comparison for given symbols."""
    config_ctor = ALL_CONFIGS.get(method)
    if config_ctor is None:
        print(f"Unknown method '{method}'. Available: {list(ALL_CONFIGS.keys())}")
        return []

    config = config_ctor()
    summaries: list[ComparisonSummary] = []

    print(f"\n比对类型: {config.label}")
    print(f"标的数量: {len(symbols)}")
    print(f"数据源: {', '.join(sources)}")
    print(f"时间范围: {start_date or '?'} ~ {end_date or '?'}")

    for i, sym in enumerate(symbols):
        print(f"\n[{i + 1}/{len(symbols)}] 正在比对 {sym} ...", end=" ", flush=True)

        summary = run_comparison(
            method,
            [sym],
            sources,
            start_date=start_date,
            end_date=end_date,
            count=count,
            adjust=adjust,
        )[0]
        summaries.append(summary)
        if not summary.comparable:
            print(_color(f"无法比对 — {summary.not_comparable_reason}", "red"))
        elif math.isnan(summary.pass_rate):
            print(_color("无有效检查项 (0/0)", "yellow"))
        else:
            rate = summary.pass_rate
            valid_total = summary.total_checks - summary.missing_data_count
            color = "green" if rate >= 0.99 else ("yellow" if rate >= 0.95 else "red")
            print(
                f"通过率: {_color(f'{rate:.2%}', color)} ({summary.passed_checks}/{valid_total})"
            )

    return summaries


def compare_sources_cli(
    method: str = "stock_daily",
    symbol: str = "000001.SZ",
    sources: str = "",
    *,
    start_date: str = "",
    end_date: str = "",
    count: int | None = None,
    adjust: str = "qfq",
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> list[ComparisonSummary]:
    """多源数据交叉比对（CLI 入口）"""
    all_sources = available_sources()
    if sources:
        src_list = [s.strip() for s in sources.split(",") if s.strip()]
        unknown = [s for s in src_list if s not in all_sources]
        if unknown:
            print(f"未知数据源: {unknown}. 可用: {all_sources}")
            return []
    else:
        config_ctor = ALL_CONFIGS.get(method)
        if config_ctor is None:
            print(f"Unknown method '{method}'")
            return []
        from .source_registry import registry

        src_list = [s for s in registry.get_qa_sources(method) if s in all_sources]

    if len(src_list) < 2:
        print(
            f"多源交叉对拍需要至少 2 个可用数据源，当前只发现 {len(src_list)} 个"
            f"（{src_list or '无'}）。\n"
            "  请检查数据源注册表与 Token 环境变量配置（如 ANALYSIS_TUSHARE_TOKEN）。"
        )
        return []

    symbols = [s.strip() for s in symbol.split(",") if s.strip()]
    start = start_date or None
    end = end_date or None

    print("=" * 60)
    print("  多源交叉比对")
    print(f"  方法: {method}")
    print(f"  标的: {symbols}")
    print(f"  数据源: {src_list}")
    print("=" * 60)

    t0 = time.monotonic()
    summaries = run_compare(
        method=method,
        symbols=symbols,
        sources=src_list,
        start_date=start,
        end_date=end,
        count=count,
        adjust=adjust,
    )
    elapsed = time.monotonic() - t0

    print(f"\n{'=' * 60}")
    print(f"比对完成，耗时 {elapsed:.1f}s")
    print_summary(summaries)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    md_path = write_report_to_md(
        summaries,
        str(out_dir / f"compare_{method}_{timestamp}.md"),
        title=f"多源交叉比对: {method}",
    )
    print(f"\n报告已保存: {md_path}")

    csv_path = out_dir / f"compare_{method}_{timestamp}.csv"
    write_csv(summaries, str(csv_path))
    print(f"明细已保存: {csv_path}")

    total_failed = sum(s.failed_checks for s in summaries)
    skipped = [s for s in summaries if not s.comparable]
    if skipped:
        print(
            f"\n{_color(f'⚠ {len(skipped)}/{len(summaries)} 项无法比对（出数的源不足 2 个），未做任何交叉校验', 'red')}"
        )
        for s in skipped:
            print(f"    {s.config.label} {s.symbol}: {s.not_comparable_reason}")
    if total_failed:
        print(f"\n{_color(f'⚠ 发现 {total_failed} 项差异，请检查报告', 'yellow')}")
    elif not skipped:
        print(f"\n{_color('✓ 所有数据完全一致', 'green')}")

    return summaries
