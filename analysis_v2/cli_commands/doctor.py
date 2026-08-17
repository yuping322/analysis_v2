"""doctor — scan .py files for anti-patterns and suggest replacements.

Usage:
    analysis-v2 doctor <path>       # scan file
    analysis-v2 doctor <dir>        # scan all .py files in dir
"""

from __future__ import annotations

import argparse  # noqa: TC003 — CLI framework convention in this repo
import re
from pathlib import Path

from analysis_v2.core.console import err, out

_ANTI_PATTERNS: list[tuple[str, str, str, str]] = [
    (
        "import akshare / import tushare / import baostock",
        r"^\s*import\s+(akshare|tushare|baostock)",
        "Use `from analysis_v2.data.context import DataSourceContext` or `analysis-v2 data sync`",
        "high",
    ),
    (
        "pd.read_parquet not via FactorCache",
        r"pd\.read_parquet\s*\(",
        "Use `from analysis_v2.core import FactorCache; cache.get(name, start, end)`",
        "high",
    ),
    (
        "scipy.stats.spearmanr",
        r"(?:scipy\.stats\.spearmanr|from\s+scipy\.stats\s+import\s+spearmanr\b)",
        "Use `from analysis_v2.evaluation.statistics import FactorEval; FactorEval.ic(factor, returns)`",
        "high",
    ),
    (
        "pct_change().shift(-1)",
        r"pct_change\s*\(\s*[^)]*\s*\)\s*\.\s*shift\s*\(\s*-?\d+\s*\)",
        "Use `FactorCache.forward_returns(close_panel, periods=...)`",
        "medium",
    ),
    (
        "pd.qcut for group returns",
        r"pd\.qcut\s*\(",
        "Use `FactorEval.group_returns(factor, returns, n_groups=5)`",
        "medium",
    ),
    (
        "hand-rolled industry neutralize",
        r"groupby\(.*industry.*\)(?:\[[^\]]*\])?\.transform\(\s*lambda\s+\w+\s*:\s*\w+\s*-\s*\w+\.\w+\(\)\s*\)",
        "Use `from analysis_v2.api import neutralize; neutralize(factor, by='industry')`",
        "medium",
    ),
    (
        "hand-rolled rolling correlation",
        r"\.rolling\s*\(\s*\d+\s*\)\s*\.\s*corr\s*\(",
        "Use `FactorEval.ic_decay(factor, close, max_lag=N)` or `FactorEval.rolling_ic_stats(ic, window=N)`",
        "medium",
    ),
    (
        "direct write into factor cache",
        r"(?:to_parquet|pq\.write_table|write_atomic_parquet)\s*\([\s\S]{0,150}?(?:data_cache/factors|FACTOR_CACHE_DIR)"
        r"|(?:data_cache/factors|FACTOR_CACHE_DIR)[\s\S]{0,150}?(?:to_parquet|pq\.write_table|write_atomic_parquet)\s*\(",
        "Use `analysis_v2.factor_batch._phase_write._write_factors_merge` (column-level merge); "
        "direct writes into data_cache/factors bypass thin/small-universe guards "
        "(2026-07-04 incident: factors_technical 72 cols clobbered to 3 cols)",
        "high",
    ),
    (
        "concat+dedup row merge for factor panels",
        r"pd\.concat\s*\([^)]*\)\s*[\s\S]{0,200}?drop_duplicates\s*\(\s*subset\s*=\s*\[[^\]]*date[^\]]*symbol",
        "Use outer `merge(on=[date, symbol])` — concat+drop_duplicates(keep='last') wipes "
        "columns absent from the new thin frame to NaN",
        "high",
    ),
    # --- 列契约反模式（P1-3 新增） ---
    (
        "hardcoded endpoint whitelist (standard_cols)",
        r"(?:standard_cols|expected_cols|keep_cols|output_cols)\s*=\s*\[.*\"date\"",
        "Use `DataNormalizer.normalize(table_name, df)` — the single source of truth "
        "for per-table column allowlist lives in schemas, not in adapter code",
        "high",
    ),
    (
        "hardcoded date column rename chain",
        r"(?:end_date|ann_date|trade_date|publish_date)\s*=\s*"
        r"df\.rename\s*\(.*\b(?:date|pub_date)\b",
        "Use `normalize_for_storage(df, schema=...)` — the date column resolution "
        "logic is centralized in core/store/normalize.py::_normalize_date_columns "
        "to prevent the *_pct silent-drop incident",
        "high",
    ),
    (
        "f-string in logger call (G004)",
        r"logger\.(?:error|warning|info|debug)\s*\(\s*f[\"']",
        'Use lazy % formatting — `logger.warning("%s", value)` instead of f-string; '
        "f-strings are evaluated even when the log level is disabled",
        "low",
    ),
    (
        "bare except Exception without logging",
        r"except\s+(Exception)\s*(?:as\s+\w+)?:\s*\n\s+(?:pass|return\s+(?:pd\.DataFrame\(\)|True)\s*)$",
        'Bare except with no logging hides all failures; add `logger.warning("<context>: %s", exc_val)` '
        'or `logger.exception("<context>")` — see P1-3 in the adapter column contract plan',
        "medium",
    ),
]

_SEVERITY_ORDER = {"high": 1, "medium": 2, "low": 3}


def _scan_file(path: Path) -> list[dict]:
    issues: list[dict] = []
    if not path.exists():
        return issues

    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return issues

    has_factor_cache_import = "FactorCache" in text
    has_api_import = "analysis_v2.api" in text

    for name, pattern, suggestion, severity in _ANTI_PATTERNS:
        compiled = re.compile(pattern, re.MULTILINE)
        for match in compiled.finditer(text):
            line_num = text[: match.start()].count("\n") + 1

            # Skip pd.read_parquet false positive if FactorCache is imported
            if name == "pd.read_parquet not via FactorCache" and (
                has_factor_cache_import or has_api_import
            ):
                continue

            issues.append(
                {
                    "line": line_num,
                    "name": name,
                    "suggestion": suggestion,
                    "severity": severity,
                }
            )

    return issues


def _migration_difficulty(issues: list[dict]) -> str:
    severities = [i["severity"] for i in issues]
    if any(s == "high" for s in severities):
        return "hard (data download path needs refactor)"
    if len(issues) <= 2:
        return "easy (few issues, local scope)"
    return "medium"


def _cmd_doctor(args: argparse.Namespace) -> int:
    target_path = Path(args.path)

    if target_path.is_dir():
        py_files = sorted(target_path.rglob("*.py"))
    elif target_path.is_file():
        py_files = [target_path]
    else:
        err(f"Path not found: {target_path}")
        return 1

    any_issues = False
    for fp in py_files:
        issues = _scan_file(fp)
        if not issues:
            continue
        any_issues = True

        sev_high = sum(1 for i in issues if i["severity"] == "high")
        sev_med = sum(1 for i in issues if i["severity"] == "medium")
        sev_low = sum(1 for i in issues if i["severity"] == "low")

        out(f"\n{fp} — {len(issues)} issues\n")
        for i in issues:
            out(f"  L{i['line']:<6} {i['name']:<40} → {i['suggestion']}")

        parts = []
        if sev_high:
            parts.append(f"{sev_high} high")
        if sev_med:
            parts.append(f"{sev_med} medium")
        if sev_low:
            parts.append(f"{sev_low} low")
        out(f"\nSeverity: {', '.join(parts)}")
        difficulty = _migration_difficulty(issues)
        out(f"Migration difficulty: {difficulty}")

    if not any_issues:
        out("No anti-patterns detected.")

    return 1 if any_issues else 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "doctor", help="Scan .py files for anti-patterns and suggest replacements"
    )
    parser.add_argument("path", type=str, help="Path to .py file or directory to scan")
    parser.set_defaults(handler=_cmd_doctor)


__all__ = ["register"]
