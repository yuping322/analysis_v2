"""`analysis-v2 data audit` — unified data audit + autofix CLI.

Replaces 25+ debug scripts with a single command. Argparse/打印/退出码 only —
所有检查/修复/报告逻辑都在 `analysis_v2.data_quality.audit`。

Usage::

    analysis-v2 data audit                              # audit all (dry-run)
    analysis-v2 data audit --tables stock_daily         # one table
    analysis-v2 data audit --tables stock_daily --fix   # audit + autofix
    analysis-v2 data audit --output report.md
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from analysis_v2.core.config import TEMP_AUDIT_DIR
from analysis_v2.data_quality.audit import (
    DEFAULT_SAMPLE_LIMIT,
    audit_tables,
    build_weekly_gap_report,
    write_audit_log,
    write_report,
)
from analysis_v2.schemas import TABLES


def _cmd_data_audit(args: argparse.Namespace) -> int:
    today = datetime.now()
    today_str = today.strftime("%Y-%m-%d")
    tables_val = getattr(args, "tables", None) or ""
    if tables_val.strip():
        table_names = [t.strip() for t in tables_val.split(",") if t.strip()]
        unknown = [t for t in table_names if not TABLES.has(t)]
        if unknown:
            print(f"Error: unknown table(s): {unknown}", file=sys.stderr)
            return 1
    else:
        table_names = sorted(TABLES.list_all().keys())
    do_fix = bool(getattr(args, "fix", False))
    dry_run = bool(getattr(args, "dry_run", False))
    sample_limit = getattr(args, "sample_limit", DEFAULT_SAMPLE_LIMIT)
    if not table_names:
        print("Error: no tables", file=sys.stderr)
        return 1

    print(
        f"[audit] mode={'FIX' if do_fix and not dry_run else 'DRY-RUN'} "
        f"tables={len(table_names)} sample_limit={sample_limit}",
        file=sys.stderr,
    )

    audits, audit_log = audit_tables(
        table_names, do_fix=do_fix and not dry_run, sample_limit=sample_limit
    )
    total_issues = sum(len(a.issues) for a in audits)
    total_fixed = sum(sum(1 for i in a.issues if i.fix_applied) for a in audits)

    print(
        f"\nAudit complete: {len(audits)} tables, {total_issues} issues, {total_fixed} fixes"
    )
    print(f"\n  {'TABLE':<30s} {'STATUS':<10s} {'ISSUES':>7s} {'FIXED':>7s}")
    print(f"  {'-' * 30} {'-' * 10} {'-' * 7} {'-' * 7}")
    for a in audits:
        ni = len(a.issues)
        nf = sum(1 for i in a.issues if i.fix_applied)
        st = a.status if not a.skipped else f"SKIP({a.skip_reason})"
        print(f"  {a.table:<30s} {st:<10s} {ni:>7d} {nf:>7d}")

    if not getattr(args, "quiet", False):
        for a in audits:
            if a.skipped or not a.issues:
                continue
            print(f"\n  {a.table}:")
            for i in a.issues[:5]:
                m = "+" if i.fix_applied else ("!" if i.fixable else "·")
                print(f"    {m} [{i.check}/{i.severity}] {i.partition}: {i.detail}")
            if len(a.issues) > 5:
                print(f"    ... and {len(a.issues) - 5} more")

    output = getattr(args, "output", None)
    if output:
        out_path = Path(output)
    else:
        out_path = TEMP_AUDIT_DIR / f"audit_{today_str}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(
        audits,
        out_path,
        today_str=today_str,
        total_registered=len(TABLES.list_all()),
        did_fix=do_fix and not dry_run,
    )
    print(f"\nReport: {out_path}")

    log_path = out_path.parent / "audit_log.jsonl"
    write_audit_log(audits, audit_log, log_path, dry_run=not do_fix or dry_run)
    print(f"Log: {log_path}")

    unresolved = sum(
        1 for a in audits for i in a.issues if i.fixable and not i.fix_applied
    )
    if dry_run:
        return 0
    return 0 if unresolved == 0 else 2


def _cmd_audit_weekly(args: argparse.Namespace) -> int:
    """生成 weekly gap report：聚合最近 7 天 sync manifest + audit_log。"""
    import json

    result = build_weekly_gap_report()

    out_path = (
        Path(args.output)
        if getattr(args, "output", None)
        else (TEMP_AUDIT_DIR / f"weekly_gap_{result.monday_str}.md")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(result.lines), encoding="utf-8")
    print(f"Weekly gap report: {out_path}")

    if getattr(args, "json", False):
        print(
            json.dumps(
                {
                    "manifests": result.manifests_count,
                    "audits": result.audit_entries_count,
                    "failed_runs": result.failed_runs,
                    "missing_daily": result.missing_daily,
                    "missing_event": result.missing_event,
                    "report": str(out_path),
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    return 0 if not result.has_gap else 2


# ======================================================================
# Registration (called from data.py register())
# ======================================================================


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "audit", help="审计 schema/完整性/新鲜度；默认 dry-run，--fix 生效"
    )
    p.add_argument("--tables", type=str, default="", help="逗号分隔的表名（默认全部）")
    p.add_argument(
        "--fix",
        action="store_true",
        help="实际修复：rename/normalize/date32/drop _source",
    )
    p.add_argument("--dry-run", action="store_true", help="显式 dry-run（默认即此）")
    p.add_argument("--output", "-o", type=str, default=None, help="report.md 路径")
    p.add_argument(
        "--sample-limit",
        type=int,
        default=DEFAULT_SAMPLE_LIMIT,
        help=f"每表采样分区数（默认{DEFAULT_SAMPLE_LIMIT}）",
    )
    p.add_argument("--quiet", action="store_true", help="只输出汇总")
    p.set_defaults(handler=_cmd_data_audit)

    # weekly 作为 audit 的子命令
    p_sub = p.add_subparsers(dest="audit_action")
    pw = p_sub.add_parser(
        "weekly", help="生成周度 gap report：聚合最近 7 天 sync manifest + audit_log"
    )
    pw.add_argument("--output", "-o", type=str, default=None, help="输出 .md 路径")
    pw.add_argument("--json", action="store_true", help="附加 JSON 摘要到 stdout")
    pw.set_defaults(handler=_cmd_audit_weekly)
