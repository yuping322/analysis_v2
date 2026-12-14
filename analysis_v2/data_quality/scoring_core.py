from __future__ import annotations

import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from analysis_v2.core.config import TEMP_VALIDATION_DIR

from ._terminal import colorize as _color
from .freshness import score_for_days_since
from .scoring_rules import (
    _KNOWN_STALE,
    EXPECTED_TABLES,
    _score_bar,
    score_accuracy,
    score_availability,
    score_completeness,
    score_consistency,
    score_freshness,
)

DEFAULT_OUTPUT_DIR = str(TEMP_VALIDATION_DIR)

_DIM_NAMES: dict[str, str] = {
    "completeness": "完整性",
    "accuracy": "准确性",
    "freshness": "时效性",
    "consistency": "一致性",
    "availability": "可用性",
}

_DIM_WEIGHTS: dict[str, float] = {
    "completeness": 0.25,
    "accuracy": 0.35,
    "freshness": 0.20,
    "consistency": 0.10,
    "availability": 0.10,
}

_DATA_SOURCE_MAP: dict[str, str] = {
    "completeness": "本地缓存 (Parquet)",
    "accuracy": "实时 API 请求",
    "freshness": "本地缓存 (目录名)",
    "consistency": "本地缓存 (Parquet)",
    "availability": "实时 API 请求",
}


def _fmt_num(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "N/A"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return str(val)
    if math.isnan(fval):
        return "N/A"
    return format(fval, fmt)


def _format_completeness_section(r: dict[str, Any]) -> list[str]:
    expected_n = r.get("expected_table_count", len(EXPECTED_TABLES))
    lines = [
        "\n**评分公式**: 综合评分 = 表覆盖率×60% + 交易日覆盖×40%",
        f"\n- **表覆盖率**: 发现多少张预期表 / 共{expected_n}张预期表",
        "- **交易日覆盖**: stock_daily 分区数 / 252 (年化交易日)",
        "\n### 数据源参数",
        "\n| 数据源 | 参数要求 | 状态 |",
        "|--------|----------|------|",
    ]
    source_params = r.get("source_params", {})
    source_available = r.get("source_params_available", {})
    for src_name, param_desc in source_params.items():
        status = "✅ 已配置" if source_available.get(src_name, False) else "⚠️ 未配置"
        lines.append(f"| {src_name} | {param_desc} | {status} |")

    lines.extend(
        [
            "\n### 数据表覆盖 (本地缓存)",
            "\n| 表名 | 类型 | 记录数 | 估算行数 | 字段列表 | 主键 | 时间范围 | 缓存路径 | 补充命令 |",
            "|------|------|--------|----------|----------|------|----------|----------|----------|",
        ]
    )
    for tname, tinfo in r.get("tables", {}).items():
        t = tinfo.get("type", "")
        fill_cmd = tinfo.get("fill_cmd", "data staged")
        pk = tinfo.get("primary_key", "-")
        cols_str = ", ".join(tinfo.get("columns", [])) or "-"
        min_d = tinfo.get("min_date")
        max_d = tinfo.get("max_date")
        time_range = f"{min_d} ~ {max_d}" if min_d and max_d else "-"
        cache_path = tinfo.get("cache_path", "-")
        rows = tinfo.get("rows", 0)
        record_count = tinfo.get("dates", "-")

        if t == "daily":
            lines.append(
                f"| {tname} | {t} | {record_count} | {rows:,} | {cols_str} | {pk} | {time_range} | `{cache_path}` | `{fill_cmd}` |"
            )
        elif t == "meta":
            lines.append(
                f"| {tname} | {t} | - | {rows:,} | {cols_str} | {pk} | - | `{cache_path}` | `{fill_cmd}` |"
            )
        elif t == "quarterly":
            lines.append(
                f"| {tname} | {t} | {record_count} 期 | {rows:,} | {cols_str} | {pk} | {time_range} | `{cache_path}` | `{fill_cmd}` |"
            )

    lines.extend(
        [
            "\n### 空值率详情 (每个字段)",
            "\n| 表名 | 字段 | 空值率 |",
            "|------|------|--------|",
        ]
    )
    for tname, tinfo in r.get("tables", {}).items():
        if tinfo.get("rows", 0) == 0:
            continue
        null_rates = tinfo.get("null_rates", {})
        if not null_rates:
            lines.append(f"| {tname} | - | - |")
            continue
        sorted_nulls = sorted(
            (
                (col, info["rate"], info.get("optional", False))
                if isinstance(info, dict)
                else (col, info, False)
                for col, info in null_rates.items()
            ),
            key=lambda x: x[1],
            reverse=True,
        )
        for col, rate, is_optional in sorted_nulls:
            marker = "🔵 [可选]" if is_optional else ("⚠️" if rate > 50 else "")
            lines.append(f"| {tname} | {col} | {rate}% {marker} |")
    return lines


def _format_accuracy_section(r: dict[str, Any]) -> list[str]:
    lines = [
        "\n**评分公式**: 通过项数 / 总检查项数",
        "\n**验证方法**:",
        "1. 随机抽取 N 只股票",
        "2. 同时从多个数据源获取最近 5 天日线数据",
        "3. 对比各源的开收盘价、成交量等字段是否一致",
        f"\n- 验证样本: {r.get('samples', 0)} 只股票",
        f"- 检查项: {r.get('total_checks', 0)}",
        f"- 通过: {r.get('total_passed', 0)}",
        f"- 数据源: {', '.join(r.get('sources_used', []))}",
    ]
    if r.get("note"):
        lines.append(f"\n⚠️  {r['note']}")

    discrepancies = r.get("discrepancies", [])
    if not discrepancies:
        lines.extend(["\n### 字段级差异: 无", "\n所有对比字段在各数据源间一致。"])
        return lines

    field_counts: dict[str, int] = defaultdict(int)
    for d in discrepancies:
        field_counts[d["field"]] += 1

    lines.extend(
        [
            "\n### 字段级差异分析",
            "\n**不同步字段统计** (按差异次数排序):",
            "\n| 字段 | 中文名 | 差异次数 |",
            "|------|--------|----------|",
        ]
    )
    for field_name, count in sorted(field_counts.items(), key=lambda x: -x[1]):
        label = next(
            (d["field_label"] for d in discrepancies if d["field"] == field_name),
            field_name,
        )
        lines.append(f"| {field_name} | {label} | {count} |")

    lines.extend(
        [
            "\n### 详细差异记录",
            "\n| 股票 | 日期 | 字段 | 数据源A | 数据源B | 值A | 值B | 绝对差 | 相对差 |",
            "|------|------|------|--------|--------|-----|-----|--------|--------|",
        ]
    )
    lines.extend(
        f"| {d.get('symbol', '')} | {d.get('date', '')} | {d.get('field', '')} | "
        f"{d.get('source_a', '')} | {d.get('source_b', '')} | "
        f"{_fmt_num(d.get('value_a'))} | {_fmt_num(d.get('value_b'))} | "
        f"{_fmt_num(d.get('abs_diff'))} | {_fmt_num(d.get('rel_diff'), '.2%')} |"
        for d in discrepancies[:50]
    )
    if len(discrepancies) > 50:
        lines.append(f"\n*...还有 {len(discrepancies) - 50} 条差异记录*")
    return lines


def _format_freshness_section(r: dict[str, Any]) -> list[str]:
    lines = [
        "\n**评分公式**: 按时区间的分段函数（季度表按自然财报滞后放宽）",
        "\n| 距今天数 (日频) | 得分 |",
        "|----------|------|",
        "| ≤2 天 | 100% |",
        "| 3-7 天 | 80% |",
        "| 8-30 天 | 50% |",
        "| 31-90 天 | 20% |",
        "| >90 天 | 0% |",
        "\n**时间范围**: 取各表中最新分区的日期",
        "\n| 表名 | 最新数据日期 | 距今天数 | 得分 | 备注 |",
        "|------|--------------|----------|------|------|",
    ]
    per_table_scores: dict[str, float] = r.get("scores", {})
    for tname, ld in r.get("latest_dates", {}).items():
        days = r.get("days_ago", {}).get(tname, "?")
        if tname in per_table_scores:
            score_str = f"{per_table_scores[tname]:.0%}"
        elif tname in _KNOWN_STALE:
            score_str = "50%"
        elif isinstance(days, int):
            score_str = f"{score_for_days_since(days):.0%}"
        else:
            score_str = "?"
        note = _KNOWN_STALE.get(tname, "")
        lines.append(f"| {tname} | {ld} | {days} 天 | {score_str} | {note} |")
    return lines


def _format_consistency_section(r: dict[str, Any]) -> list[str]:
    checked = r.get("checked_symbols", 0)
    no_data = r.get("no_data_symbols", 0)
    lines = [
        "\n**评分公式**: 1 - 异常跳变数 / 总检查数",
        "\n**检查逻辑**:",
        "- 读取本地日线数据并按日期排序",
        "- 对每只股票计算相邻交易日涨跌幅（按主板/科创创业/北交所涨跌停阈值校验）",
        f"\n- 检查项: {r.get('total_checks', 0)}",
        f"- 异常跳变: {r.get('abnormal_jumps', 0)}",
        f"- 有数据股票: {checked}/{checked + no_data} 只",
    ]
    if no_data > 0:
        lines.append(f"\n⚠️  {no_data} 只股票无本地日线数据，请检查数据下载覆盖范围")
    return lines


def _format_availability_section(r: dict[str, Any]) -> list[str]:
    lines = [
        "\n**评分公式**: 成功响应数 / 总数据源数",
        "\n**测试方法**: 对每个数据源发送 `get_stock_daily` 请求，25秒超时",
        f"\n- 数据源: {r.get('success', 0)}/{r.get('total', 0)} 可用",
        f"- 平均响应时间: {r.get('avg_response_time', 0):.3f}s",
        "\n| 数据源 | 状态 | 响应时间 |",
        "|--------|------|----------|",
    ]
    for src_name, elapsed in r.get("source_timing", []):
        status = "✅ 正常" if elapsed is not None else "❌ 失败"
        t = f"{elapsed:.3f}s" if elapsed is not None else "超时/错误"
        lines.append(f"| {src_name} | {status} | {t} |")
    return lines


_SECTION_FORMATTERS = {
    "completeness": _format_completeness_section,
    "accuracy": _format_accuracy_section,
    "freshness": _format_freshness_section,
    "consistency": _format_consistency_section,
    "availability": _format_availability_section,
}


def generate_quality_report(
    samples: int = 10,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    no_cache: bool = False,
) -> str:
    """五维数据质量评分卡，返回 Markdown 格式报告路径。"""
    from analysis_v2.data.context import DataSourceContext

    if no_cache:
        ds = DataSourceContext.get_data_source()
        if hasattr(ds, "invalidate_cache"):
            ds.invalidate_cache()
            print("已清除数据源缓存")

    print("=" * 60)
    print("  数据质量评分卡")
    print(f"  样本数: {samples}")
    print("=" * 60)

    scorers = [
        ("completeness", score_completeness),
        ("accuracy", lambda: score_accuracy(samples)),
        ("freshness", score_freshness),
        ("consistency", lambda: score_consistency(max(samples, 30))),
        ("availability", score_availability),
    ]

    overall = 0.0
    all_results: dict[str, Any] = {}

    for key, scorer_fn in scorers:
        print(f"\n  ▸ {_DIM_NAMES[key]}")
        t0 = time.monotonic()
        try:
            result = scorer_fn()
        except Exception as exc:
            result = {
                "score": 0.0,
                "weight": _DIM_WEIGHTS[key],
                "error": f"{type(exc).__name__}: {exc}",
            }
        elapsed = time.monotonic() - t0
        score = result.get("score", 0)
        weight = _DIM_WEIGHTS[key]
        contribution = score * weight
        overall += contribution

        bar = _score_bar(score)
        pct = _color(
            f"{score:.1%}",
            "green" if score >= 0.9 else ("yellow" if score >= 0.7 else "red"),
        )
        print(
            f"    {bar}  {pct}  (权重 {weight:.0%}, 贡献 {contribution:.1%}, {elapsed:.1f}s)"
        )
        all_results[key] = result

    print(f"\n{'=' * 60}")
    bar = _score_bar(overall, width=30)
    pct = _color(
        f"{overall:.1%}",
        "green" if overall >= 0.9 else ("yellow" if overall >= 0.7 else "red"),
    )
    print(f"  综合质量评分: {bar}  {pct}")
    print(f"{'=' * 60}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"data_quality_score_{timestamp}.md"

    lines: list[str] = [
        "# 数据质量评分卡报告",
        f"\n- 生成时间: {timestamp} UTC",
        f"- 样本数: {samples}",
        f"\n## 综合评分: {overall:.1%}",
        "\n| 维度 | 权重 | 得分 | 贡献 | 数据来源 |",
        "|------|------|------|------|----------|",
    ]
    for key, _ in scorers:
        r = all_results.get(key, {})
        s = r.get("score", 0)
        w = _DIM_WEIGHTS[key]
        lines.append(
            f"| {_DIM_NAMES[key]} | {w:.0%} | {s:.1%} | {s * w:.1%} | {_DATA_SOURCE_MAP.get(key, '')} |"
        )

    lines.extend(
        [
            "\n---\n",
            "## 评分维度说明",
            "\n| 维度 | 含义 | 评分逻辑 | 数据来源 |",
            "|------|------|----------|----------|",
            "| 完整性 | 本地存储了多少表、数据覆盖多广 | (覆盖表数/预期表数)×60% + (交易日数/252)×40% | 本地缓存 |",
            "| 准确性 | 多源数据是否一致 | 通过项/总检查项 | 实时请求 |",
            "| 时效性 | 数据有多新 | ≤2天=100%, 3-7天=80%, 8-30天=50%, 31-90天=20%, >90天=0% | 本地缓存 |",
            "| 一致性 | 连续交易日涨跌是否异常 | 1 - (异常跳变数/总检查数) | 本地缓存 |",
            "| 可用性 | 上游API是否可用 | 成功数/总数 | 实时请求 |",
        ]
    )

    for key, _ in scorers:
        r = all_results.get(key, {})
        lines.extend(
            [
                "\n---\n",
                f"## {_DIM_NAMES[key]} (得分: {r.get('score', 0):.1%})",
                f"\n**数据来源**: {_DATA_SOURCE_MAP.get(key, '')}",
            ]
        )
        if "error" in r:
            lines.append(f"\n⚠️  {r['error']}")
            continue
        formatter = _SECTION_FORMATTERS.get(key)
        if formatter is not None:
            lines.extend(formatter(r))

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告已保存: {report_path}")
    return str(report_path)
