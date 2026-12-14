"""Source reliability info and trust matrix generation."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

from .comparator import ALL_CONFIGS
from .comparison_runner import run_comparison
from .source_registry import registry
from .sources import available_sources

TRUST_DATA_TYPES = [
    "stock_daily",
    "valuation",
    "finance_indicators",
    "money_flow",
    "index_daily",
    "north_money",
    "margin_trading",
    "industry_daily",
    "dragon_tiger",
    "fund_nav",
]

TRUST_GRADE_MAP = {
    "A+": 0.95,
    "A": 0.90,
    "A-": 0.85,
    "B+": 0.80,
    "B": 0.70,
    "B-": 0.60,
    "C": 0.40,
    "D": 0.10,
    "N/A": 0.0,
}

_GRADE_THRESHOLDS: tuple[tuple[float, str], ...] = (
    (0.95, "A+"),
    (0.90, "A"),
    (0.85, "A-"),
    (0.80, "B+"),
    (0.70, "B"),
    (0.60, "B-"),
    (0.40, "C"),
    (0.01, "D"),
)

_SOURCE_RELIABILITY: dict[str, dict[str, dict]] = {
    "akshare": {
        "get_stock_daily": {
            "status": "reliable",
            "reason": "Tencent API 'amount' col remapped to volume(lots); amount = volume × 100 × close",
        },
        "get_valuation": {
            "status": "unreliable",
            "reason": "PB differs by ~16% from tushare; returns NaN on certain dates",
        },
    },
}


def get_source_reliability(source: str, method: str) -> dict | None:
    return _SOURCE_RELIABILITY.get(source, {}).get(method)


def check_source_warnings(sources: list[str], method: str) -> list[str]:
    warnings = registry.check_warnings(sources)
    for s in sources:
        info = get_source_reliability(s, method)
        if info:
            status = info.get("status", "unknown")
            reason = info.get("reason", "")
            warnings.append(f"{s} [{status}]: {reason}")
    return warnings


def grade_from_score(score: float) -> str:
    for threshold, grade in _GRADE_THRESHOLDS:
        if score >= threshold:
            return grade
    return "N/A"


def generate_trust_matrix(
    test_symbols: dict[str, list[str]] | None = None,
    n_samples: int = 5,
) -> dict[str, dict]:
    sources = available_sources()
    default_symbols = {
        "stock_daily": ["000001.SZ", "600519.SH", "000002.SZ"],
        "valuation": ["600519.SH", "000001.SZ", "000002.SZ"],
        "finance_indicators": ["000001.SZ", "000002.SZ", "600519.SH"],
        "money_flow": ["000001.SZ", "000002.SZ"],
        "index_daily": ["000300.SH", "000905.SH", "000688.SH"],
        "north_money": ["000300.SH"],
        "margin_trading": ["000001.SZ"],
        "industry_daily": ["000300.SH"],
        "dragon_tiger": ["000001.SZ", "000002.SZ"],
        "fund_nav": ["000001.OF", "110011.OF"],
    }
    test_symbols = test_symbols or default_symbols

    now_utc = datetime.now(timezone.utc)
    end_str = now_utc.strftime("%Y-%m-%d")
    start_str = (now_utc - timedelta(days=max(n_samples * 3, 14))).strftime("%Y-%m-%d")

    matrix: dict[str, dict[str, Any]] = {}

    for dt_name, config_ctor in ALL_CONFIGS.items():
        if dt_name not in TRUST_DATA_TYPES:
            continue
        config = config_ctor()
        syms = test_symbols.get(dt_name, ["000001.SZ"])

        source_scores: dict[str, dict[str, Any]] = {}
        elapsed_samples: dict[str, list[float]] = {s: [] for s in sources}
        for src_name in sources:
            source_scores[src_name] = {
                "total_checks": 0,
                "passed_checks": 0,
                "missing_data": 0,
                "failed": 0,
                "avg_response_ms": 0.0,
            }

        summaries = run_comparison(
            dt_name,
            syms,
            sources,
            start_date=start_str,
            end_date=end_str,
            count=n_samples if dt_name == "stock_daily" else None,
        )

        for summary in summaries:
            for src, res in summary.source_results.items():
                if src in elapsed_samples and res.elapsed is not None:
                    elapsed_samples[src].append(res.elapsed * 1000.0)

            if not summary.comparable:
                continue

            for d in summary.discrepancies:
                for src in (d.source_a, d.source_b):
                    if src not in source_scores:
                        continue
                    ss = source_scores[src]
                    ss["total_checks"] += 1
                    a_nan = d.value_a is None or math.isnan(d.value_a)
                    b_nan = d.value_b is None or math.isnan(d.value_b)
                    is_missing = a_nan != b_nan
                    if is_missing:
                        ss["missing_data"] += 1
                    elif d.within_tolerance:
                        ss["passed_checks"] += 1
                    else:
                        ss["failed"] += 1

        for src_name, ss in source_scores.items():
            times = elapsed_samples.get(src_name, [])
            ss["avg_response_ms"] = round(sum(times) / len(times), 1) if times else 0.0

            valid_total = ss["passed_checks"] + ss["failed"]
            if valid_total == 0:
                ss["grade"] = "N/A"
                ss["score"] = 0.0
                continue

            rel_info = get_source_reliability(src_name, config.method)
            penalty = 0.0
            if rel_info:
                status = rel_info.get("status", "")
                if status == "unreliable":
                    penalty = 0.3
                elif status == "hanging":
                    penalty = 0.5

            raw_score = ss["passed_checks"] / valid_total
            adjusted = max(raw_score - penalty, 0.0)
            ss["score"] = round(adjusted, 4)
            ss["grade"] = grade_from_score(adjusted)

        grade_view = {
            src_name: ss["grade"]
            for src_name, ss in source_scores.items()
            if ss.get("score", 0) > 0 or ss.get("grade", "N/A") != "N/A"
        }

        matrix[dt_name] = {
            "scores": source_scores,
            "grades": grade_view,
        }

    return matrix


def format_trust_matrix(matrix: dict[str, dict]) -> str:
    sources = sorted({s for dt in matrix.values() for s in dt.get("grades", {})})
    lines = [
        "# 数据源可信度矩阵\n",
        f"生成时间: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC\n",
    ]

    if sources:
        header = f"| 数据类型 | {' | '.join(sources)} |"
        sep = f"|----------|{'|'.join('--------' for _ in sources)}|"
        lines.append(header)
        lines.append(sep)

        for dt_name in TRUST_DATA_TYPES:
            info = matrix.get(dt_name, {})
            grades = info.get("grades", {})
            row = f"| {dt_name} "
            for s in sources:
                g = grades.get(s, "-")
                row += f"| {g:>6s} "
            row += "|"
            lines.append(row)
    else:
        lines.append("_暂无可评分的数据源_")

    lines.append("\n## 等级说明")
    lines.append("| 等级 | 含义 |")
    lines.append("|------|------|")
    lines.append("| A+ | 高度可信，多次验证一致性 > 95% |")
    lines.append("| A  | 可信，一致性 > 90% |")
    lines.append("| A- | 较可信，一致性 > 85% |")
    lines.append("| B+ | 基本可信，一致性 > 80% |")
    lines.append("| B  | 部分可信，存在已知差异 |")
    lines.append("| B- | 可用但有较多差异 |")
    lines.append("| C  | 数据质量存疑，需谨慎使用 |")
    lines.append("| D  | 不可靠，不建议使用 |")
    lines.append("| N/A | 该数据源不支持此类数据 |\n")

    lines.append("## 已知问题")
    lines.append("| 数据源 | 数据类型 | 问题 |")
    lines.append("|--------|----------|------|")
    for src_name, methods in _SOURCE_RELIABILITY.items():
        for method, info in methods.items():
            lines.append(f"| {src_name} | {method} | {info.get('reason', '')} |")

    return "\n".join(lines)
