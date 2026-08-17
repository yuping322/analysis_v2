#!/usr/bin/env python3
"""Script reuse lint — 检测脚本中的反模式，确保使用基础设施而非重新实现。

用法:
    python3 tools/audit/lint_script_reuse.py scripts/eval_*.py
    python3 tools/audit/lint_script_reuse.py scripts/  # 扫描整个目录
    python3 tools/audit/lint_script_reuse.py --fix      # 输出建议但不阻止退出码

退出码:
    0 — 无反模式
    1 — 检测到反模式
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# ── 反模式规则 ──────────────────────────────────────────────

ANTIPATTERNS: list[dict] = [
    {
        "id": "R001",
        "name": "直接数据源 import",
        "message": "请用 analysis-v2 data sync 或 AutoDataSource",
        "test": lambda src: bool(
            re.search(
                r"^\s*(import|from)\s+(akshare|tushare|baostock)\b",
                src,
                re.MULTILINE,
            )
        ),
    },
    {
        "id": "R002",
        "name": "手动 IC 计算（spearmanr）",
        "message": "请用 FactorEval.ic() / .ic_summary()",
        "test": lambda src: bool(
            re.search(
                r"(scipy\.stats\.spearmanr|spearmanr\s*\()",
                src,
            )
        ),
    },
    {
        "id": "R003",
        "name": "手动 IC 计算（df.corr spearman）",
        "message": "请用 FactorEval.ic() / .ic_summary()",
        "test": lambda src: bool(
            re.search(
                r"\.corr\(.*spearman",
                src,
                re.IGNORECASE,
            )
        ),
    },
    {
        "id": "R004",
        "name": "手动分组收益（pd.qcut/pd.cut）",
        "message": "请用 FactorEval.group_returns()",
        "test": lambda src: bool(
            re.search(
                r"(pd|pandas)\.(qcut|cut)\s*\(",
                src,
            )
        ),
    },
    {
        "id": "R005",
        "name": "手动算收益率（pct_change/shift）",
        "message": "请用 FactorCache.with_returns()",
        "test": lambda src: bool(
            re.search(
                r"\.(pct_change|shift)\s*\(.*\b(ret|return|收益)\b",
                src,
                re.IGNORECASE,
            )
        ),
    },
    {
        "id": "R006",
        "name": "直接 read_parquet 遍历分区",
        "message": "请用 FactorCache.get() / FactorCache.load_market_panel()",
        "test": lambda src: bool(
            re.search(
                r"read_parquet.*(iterdir|glob|listdir|walk)",
                src,
            )
        ),
    },
]


# ── 豁免规则 ────────────────────────────────────────────────


def is_exempt(filepath: Path) -> bool:
    """检查文件是否应被豁免（debug 目录、测试文件等）"""
    parts = filepath.parts
    # scripts/debug/ 完全豁免
    if "debug" in parts:
        return True
    # tests/ 目录豁免
    if "tests" in parts:
        return True
    # 设置/配置脚本豁免
    if filepath.name in ("conftest.py", "setup.py", "conf.py"):
        return True
    return False


def is_analysis_v2_internal(filepath: Path) -> bool:
    """检查文件是否属于 analysis_v2 包内部（这些可以用底层 API）"""
    return "analysis_v2" in filepath.parts and filepath.suffix == ".py"


# ── 检查器 ──────────────────────────────────────────────────


def check_file(filepath: Path, fix_hint: bool = False) -> list[dict]:
    """检查单个文件，返回违规列表。"""
    if is_exempt(filepath):
        return []

    if filepath.name.endswith(".py"):
        try:
            source = filepath.read_text(encoding="utf-8")
        except Exception:
            return []
    else:
        return []

    findings: list[dict] = []
    for rule in ANTIPATTERNS:
        if rule["test"](source):
            findings.append(
                {
                    "file": str(filepath),
                    "rule": rule["id"],
                    "name": rule["name"],
                    "message": rule["message"],
                }
            )
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Script reuse lint")
    parser.add_argument(
        "paths",
        nargs="+",
        type=str,
        help="File or directory paths to check",
    )
    parser.add_argument(
        "--fix-hint",
        action="store_true",
        help="Output suggestions instead of blocking exit",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show all findings even in exempt files",
    )
    args = parser.parse_args()

    all_findings: list[dict] = []

    for path_str in args.paths:
        p = Path(path_str)
        if p.is_file():
            findings = check_file(p, fix_hint=args.fix_hint)
            all_findings.extend(findings)
        elif p.is_dir():
            for f in sorted(p.rglob("*.py")):
                findings = check_file(f, fix_hint=args.fix_hint)
                if args.verbose or findings:
                    all_findings.extend(findings)

    # 输出
    if all_findings:
        for f in all_findings:
            rel = f["file"]
            print(f"[{f['rule']}] {rel}: {f['name']} → {f['message']}")
        print(f"\n✗ 发现 {len(all_findings)} 个反模式")
        if not args.fix_hint:
            return 1
    else:
        print("✓ 无反模式")

    return 0


if __name__ == "__main__":
    sys.exit(main())
