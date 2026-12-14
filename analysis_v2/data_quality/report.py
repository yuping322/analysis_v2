"""Report writers for data quality comparisons."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .trust import check_source_warnings


def _format_rate(rate: float) -> str:
    if rate is None or math.isnan(rate):
        return "N/A"
    return f"{rate:.2%}"


def _fmt_num(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "N/A"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(fval):
        return "N/A"
    return format(fval, fmt)


def write_report_to_md(
    summaries: list[Any],
    output_path: str,
    title: str = "数据源交叉比对报告",
) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        f"# {title}",
        f"\n- 生成时间: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC",
        f"- 比对数据种类: {len(summaries)}",
    ]

    total_checks = sum(s.total_checks for s in summaries)
    total_passed = sum(s.passed_checks for s in summaries)
    total_failed = sum(s.failed_checks for s in summaries)
    total_missing = sum(s.missing_data_count for s in summaries)
    total_valid = total_checks - total_missing
    overall_rate = total_passed / total_valid if total_valid > 0 else float("nan")

    lines.extend(
        [
            f"- 总检查项: {total_checks}",
            f"- 有效检查项: {total_valid}",
            f"- 通过: {total_passed}",
            f"- 失败: {total_failed}",
            f"- 数据缺失: {total_missing}",
            f"- 总体通过率: {_format_rate(overall_rate)}",
        ]
    )

    for summary in summaries:
        lines.append("\n---\n")
        lines.append(f"## {summary.config.label}")
        lines.append(f"\n标的: `{summary.symbol}`")
        total_val = summary.total_checks - summary.missing_data_count
        if not summary.comparable:
            lines.append(f"状态: ⚠️ 无法比对 ({summary.not_comparable_reason})")
        else:
            lines.append(
                f"通过率: {_format_rate(summary.pass_rate)} ({summary.passed_checks}/{total_val})"
            )
        if summary.missing_data_count > 0:
            lines.append(
                f"- 数据缺失: {summary.missing_data_count} 项 (一个源有数据，另一个源为NaN)"
            )

        lines.append("\n### 数据源状态")
        for src, res in summary.source_results.items():
            status = "✅" if res.data is not None and not res.data.empty else "❌"
            elapsed = f"{res.elapsed:.2f}s" if res.elapsed is not None else "-"
            err = f" — {res.error}" if res.error else ""
            lines.append(f"- {status} `{src}` ({elapsed}){err}")

        warnings = check_source_warnings(
            list(summary.source_results.keys()),
            summary.config.method,
        )
        if warnings:
            lines.append("\n### ⚠️ 已知数据源警告")
            lines.extend(f"- {w}" for w in warnings)

        bad = [d for d in summary.discrepancies if not d.within_tolerance]
        if not summary.comparable:
            lines.append("\n⚠️ 未执行有效交叉校验（可用数据源不足 2 个）")
        elif total_val == 0:
            lines.append("\n⚠️ 无有效比对字段（0 项有效检查）")
        elif bad:
            lines.append(f"\n### 差异明细 (共 {len(bad)} 项)")
            lines.append(
                "| 来源A | 来源B | 日期 | 字段 | A值 | B值 | 绝对差 | 相对差 |"
            )
            lines.append(
                "|-------|-------|------|------|------|------|--------|--------|"
            )
            lines.extend(
                f"| {d.source_a} | {d.source_b} | {d.date} "
                f"| {d.field_label} | {_fmt_num(d.value_a)} | {_fmt_num(d.value_b)} "
                f"| {_fmt_num(d.abs_diff)} | {_fmt_num(d.rel_diff, '.2%')} |"
                for d in bad
            )
        else:
            lines.append("\n✅ 所有字段均在容差范围内")

    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def write_spot_check_report(
    sections: list[dict[str, Any]],
    output_path: str,
) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "# 数据随机抽测报告",
        f"\n- 生成时间: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC",
        f"- 抽测项数: {len(sections)}",
    ]

    for sec in sections:
        lines.append("\n---\n")
        lines.append(f"## {sec.get('title', '未命名')}")

        lines.extend(f"\n✅  {msg}" for msg in sec.get("notes", []))
        lines.extend(f"\n⚠️  {anomaly}" for anomaly in sec.get("anomalies", []))

        summaries = sec.get("results", [])
        for s in summaries:
            total_val = s.total_checks - s.missing_data_count
            lines.append(f"\n### {s.config.label}: `{s.symbol}`")
            if not s.comparable:
                lines.append(f"状态: ⚠️ 无法比对 ({s.not_comparable_reason})")
            else:
                lines.append(
                    f"通过率: {_format_rate(s.pass_rate)} ({s.passed_checks}/{total_val})"
                )
            if s.missing_data_count > 0:
                lines.append(f"数据缺失: {s.missing_data_count} 项")

            bad = [d for d in s.discrepancies if not d.within_tolerance]
            if bad:
                lines.append("\n| 来源A | 来源B | 日期 | 字段 | A值 | B值 | 差异% |")
                lines.append("|-------|-------|------|------|------|------|-------|")
                lines.extend(
                    f"| {d.source_a} | {d.source_b} | {d.date} "
                    f"| {d.field_label} | {_fmt_num(d.value_a)} | {_fmt_num(d.value_b)} "
                    f"| {_fmt_num(d.rel_diff, '.2%')} |"
                    for d in bad[:20]
                )
                if len(bad) > 20:
                    lines.append(
                        f"| ... | 另有 {len(bad) - 20} 项差异未显示 | | | | | |"
                    )

    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)
