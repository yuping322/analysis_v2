"""`analysis-v2 data audit` — unified data audit + autofix CLI.

Replaces 25+ debug scripts with a single command.

Usage::

    analysis-v2 data audit                              # audit all (dry-run)
    analysis-v2 data audit --tables stock_daily         # one table
    analysis-v2 data audit --tables stock_daily --fix   # audit + autofix
    analysis-v2 data audit --output report.md

Checks:
  - schema mismatch (expected cols vs actual cols via ParquetFile)
  - missing schema columns
  - column rename needed (pe -> pe_ratio)
  - symbol format (000001.SZ vs 000001.sz vs SZ000001)
  - date column type (must be date32, not timestamp)
  - _source column pollution
  - empty partitions
  - stale data (>30d daily, >90d monthly)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core.field_mapping import normalize_symbol as _norm_symbol
from analysis_v2.core.schemas import TABLES
from analysis_v2.core.config import MARKET_DATA_DIR

logger = logging.getLogger(__name__)

_RENAME_HINTS: dict[str, str] = {
    "pe": "pe_ratio", "pe_ttm": "pe_ratio", "pb": "pb_ratio",
    "ps": "ps_ratio", "pcf": "pcf_ratio", "peg": "peg_ratio",
    "turnover": "turnover_rate", "turnover_ratio_f": "turnover_ratio",
    "total_share": "total_shares", "float_share": "circulating_shares",
    "circ_mv": "circulating_market_cap", "total_mv": "market_cap",
    "ts_code": "symbol", "trade_date": "date", "vol": "volume",
    "pct_chg": "change_pct", "prev_close": "pre_close",
}


@dataclass
class Issue:
    table: str; partition: str; check: str; severity: str; detail: str
    fixable: bool = False; fix_applied: bool = False; before: Any = None; after: Any = None


@dataclass
class TableAudit:
    table: str; issues: list[Issue] = field(default_factory=list)
    partitions_scanned: int = 0; skipped: bool = False; skip_reason: str = ""

    @property
    def status(self) -> str:
        if self.skipped: return "SKIP"
        if not self.issues: return "OK"
        if all(i.fix_applied for i in self.issues if i.fixable): return "FIXED"
        return "ISSUES"


# ======================================================================
# Checks
# ======================================================================

def _check_schema(issues: list[Issue], table: str, partition: str,
                  cols: set[str], schema_def: dict[str, str]) -> None:
    expected = set(schema_def)
    missing = sorted(expected - cols)
    if missing:
        issues.append(Issue(table, partition, "missing_columns", "high",
                            f"missing {len(missing)} schema cols: {missing[:5]}",
                            fixable=True, before=missing))
    extra = sorted(cols - expected)
    bad = [c for c in extra if c.endswith(("_new", "_x", "_y"))]
    if bad:
        issues.append(Issue(table, partition, "extra_columns", "medium",
                            f"pollution: {bad[:5]}", fixable=True, before=bad))


def _check_renames(issues: list[Issue], table: str, partition: str,
                   cols: set[str], schema_def: dict[str, str]) -> dict[str, str]:
    renames: dict[str, str] = {}
    for col in cols:
        t = _RENAME_HINTS.get(col)
        if t and t in schema_def:
            renames[col] = t
    if renames:
        issues.append(Issue(table, partition, "column_rename", "high",
                            f"rename {len(renames)}: {dict(list(renames.items())[:3])}",
                            fixable=True, before=renames))
    return renames


def _check_date_type(issues: list[Issue], table: str, partition: str,
                     pf: pq.ParquetFile, schema_def: dict[str, str]) -> None:
    drift: list[tuple[str, str]] = []
    for col in schema_def:
        if schema_def[col] != "date" or col not in pf.schema_arrow.names:
            continue
        idx = pf.schema_arrow.get_field_index(col)
        t = str(pf.schema_arrow.field(idx).type) if idx >= 0 else ""
        if "timestamp" in t:
            drift.append((col, t))
    if drift:
        issues.append(Issue(table, partition, "date_type", "medium",
                            f"{len(drift)} cols timestamp→date32: {drift[:2]}",
                            fixable=True, before=drift))


def _check_source(cols: set[str], schema_def: dict[str, str],
                  issues: list[Issue], table: str, partition: str) -> None:
    if "_source" in cols and "_source" not in schema_def:
        issues.append(Issue(table, partition, "_source_pollution", "low",
                            "pollution column", fixable=True, before=["_source"]))


def _check_symbol(issues: list[Issue], table: str, partition: str, df: pd.DataFrame) -> None:
    if "symbol" not in df.columns: return
    bad: list[str] = []
    for s in df["symbol"].dropna().astype(str).unique():
        try:
            n = _norm_symbol(s)
            if n != s and len(bad) < 5: bad.append(s)
        except (ValueError, TypeError):
            if len(bad) < 5: bad.append(s)
    if bad:
        issues.append(Issue(table, partition, "symbol_format", "high",
                            f"{len(bad)} unnormalised: {bad}",
                            fixable=True, before=bad))


def _check_stale(issues: list[Issue], table: str, partition: str,
                 freq: str, today: datetime) -> None:
    try:
        lag = (today - datetime.strptime(partition, "%Y-%m-%d")).days
    except ValueError: return
    thresh = 30 if freq == "daily" else 90
    if lag > thresh:
        issues.append(Issue(table, partition, "stale_data", "medium",
                            f"latest partition {lag}d old (> {thresh}d)", fixable=False))


def _check_empty(issues: list[Issue], table: str, partition: str, rows: int) -> None:
    if rows == 0:
        issues.append(Issue(table, partition, "empty_partition", "low",
                            "0 rows", fixable=False))


# ======================================================================
# Partition audit
# ======================================================================

def audit_partition(table: str, meta: Any, partition: str,
                    ppath: Path, today: datetime,
                    is_first: bool, is_latest: bool) -> list[Issue]:
    issues: list[Issue] = []
    if not ppath.exists():
        issues.append(Issue(table, partition, "missing_file", "high", "file not found", fixable=False))
        return issues
    try: pf = pq.ParquetFile(ppath)
    except Exception as exc:
        issues.append(Issue(table, partition, "unreadable", "high", f"cannot read: {exc}", fixable=False))
        return issues

    cols = set(pf.schema_arrow.names)
    rows = pf.metadata.num_rows if pf.metadata else 0
    sd: dict[str, str] = meta.schema

    _check_empty(issues, table, partition, rows)
    _check_schema(issues, table, partition, cols, sd)
    _check_renames(issues, table, partition, cols, sd)
    _check_date_type(issues, table, partition, pf, sd)
    _check_source(cols, sd, issues, table, partition)
    if is_latest: _check_stale(issues, table, partition, meta.frequency, today)
    if is_first and rows > 0:
        try:
            df = pf.read(columns=None).to_pandas().head(5000)
            _check_symbol(issues, table, partition, df)
        except Exception: pass
    return issues


# ======================================================================
# Fix partition
# ======================================================================

def fix_partition(issues: list[Issue], table: str, partition: str,
                  ppath: Path, audit_log: list[dict[str, Any]]) -> int:
    if not ppath.exists(): return 0
    try: df = pd.read_parquet(ppath)
    except Exception: return 0
    if df.empty: return 0

    fixes = 0; ts = datetime.now().isoformat()

    # rename
    renames: dict[str, str] = {}
    for i in issues:
        if i.check == "column_rename" and not i.fix_applied and isinstance(i.before, dict):
            renames.update(i.before)
    if renames:
        df = df.rename(columns=renames)
        audit_log.append(dict(table=table, partition=partition, fix_type="column_rename",
                              before=list(renames.keys()), after=list(renames.values()),
                              timestamp=ts, path=str(ppath))); fixes += 1

    # symbol
    if any(i.check == "symbol_format" and not i.fix_applied for i in issues) and "symbol" in df.columns:
        df["symbol"] = df["symbol"].map(lambda s: _norm_symbol(s) if isinstance(s, str) and s.strip() else s)
        audit_log.append(dict(table=table, partition=partition, fix_type="symbol_normalize",
                              before="raw", after="normalized", timestamp=ts, path=str(ppath))); fixes += 1

    # date32
    if any(i.check == "date_type" and not i.fix_applied for i in issues):
        for c in ("date", "trade_date"):
            if c in df.columns and pd.api.types.is_datetime64_any_dtype(df[c]):
                df[c] = df[c].dt.date; fixes += 1
        if fixes: audit_log.append(dict(table=table, partition=partition, fix_type="date_to_date32",
                                        before="timestamp", after="date32", timestamp=ts, path=str(ppath)))

    # drop pollution
    if any(i.check in ("_source_pollution", "extra_columns") and not i.fix_applied for i in issues):
        drop = [c for c in df.columns if c == "_source" or c.endswith(("_new", "_x", "_y"))]
        if drop:
            df = df.drop(columns=drop)
            audit_log.append(dict(table=table, partition=partition, fix_type="drop_pollution",
                                  before=drop, after="[removed]", timestamp=ts, path=str(ppath))); fixes += 1

    # add missing cols
    missing = set()
    for i in issues:
        if i.check == "missing_columns" and not i.fix_applied and isinstance(i.before, list):
            missing.update(i.before)
    if missing:
        sd = TABLES.get(table).schema
        add = [c for c in sd if c not in df.columns]
        for c in add: df[c] = pd.NA
        if add: audit_log.append(dict(table=table, partition=partition, fix_type="add_missing_columns",
                                       before="[missing]", after=add, timestamp=ts, path=str(ppath))); fixes += 1

    if fixes == 0: return 0
    tmp = ppath.with_suffix(ppath.suffix + ".tmp." + uuid.uuid4().hex[:8])
    try:
        df.to_parquet(tmp, index=False, compression="snappy")
        os.replace(tmp, ppath)
    except Exception:
        if tmp.exists(): tmp.unlink()
        raise

    for i in issues:
        if i.check in ("column_rename", "symbol_format", "_source_pollution",
                       "extra_columns", "missing_columns", "date_type"):
            i.fix_applied = True
    return fixes


# ======================================================================
# Top-level
# ======================================================================

_SAMPLE_LIMIT = 50

def _even_sample(total: int, n: int) -> list[int]:
    if n >= total: return list(range(total))
    if n <= 0: return []
    return sorted({round(i * (total - 1) / (n - 1)) for i in range(n)})

def audit_tables(table_names: list[str], *, do_fix: bool = False,
                 sample_limit: int = _SAMPLE_LIMIT) -> tuple[list[TableAudit], list[dict[str, Any]]]:
    today = datetime.now(); audit_log: list[dict[str, Any]] = []; audits: list[TableAudit] = []
    store = _get_store()
    for tbl in table_names:
        meta = TABLES.get_or_none(tbl)
        if meta is None:
            audits.append(TableAudit(table=tbl, skipped=True, skip_reason="unknown_table")); continue
        audit = TableAudit(table=tbl)
        pv_list = store._partition.list_all_partitions(tbl, meta.storage_layer, meta.partition_by)
        if not pv_list:
            audit.skipped = True; audit.skip_reason = "no_partitions"
            audits.append(audit); continue
        audit.partitions_scanned = len(pv_list)
        indices = _even_sample(len(pv_list), min(sample_limit, len(pv_list)))
        for idx, pv_idx in enumerate(indices):
            pv = pv_list[pv_idx]
            files = store._partition.list_partition_files(tbl, meta.storage_layer, meta.partition_by, pv)
            if not files: continue
            pp = Path(files[0]); is_first = idx == 0; is_latest = idx == len(indices) - 1
            audit.issues.extend(audit_partition(tbl, meta, pv, pp, today, is_first, is_latest))
        if do_fix:
            by_part: dict[str, list[Issue]] = {}
            for i in audit.issues:
                if i.fixable: by_part.setdefault(i.partition, []).append(i)
            for pv, pissues in by_part.items():
                files = store._partition.list_partition_files(tbl, meta.storage_layer, meta.partition_by, pv)
                if files: fix_partition(pissues, tbl, pv, Path(files[0]), audit_log)
        audits.append(audit)
    return audits, audit_log

_store: Any = None
def _get_store():
    global _store
    if _store is None:
        from analysis_v2.core.store.manager import StoreManager
        _store = StoreManager(MARKET_DATA_DIR, table_registry=TABLES)
    return _store


# ======================================================================
# Reporting
# ======================================================================

def _write_report(audits: list[TableAudit], path: Path, *, today_str: str,
                  total_registered: int, did_fix: bool) -> None:
    lines = [
        "# Data Audit Report",
        f"- Date: {today_str}",
        f"- Tables scanned: {len(audits)} / {total_registered}",
        f"- Mode: {'FIX' if did_fix else 'DRY-RUN'}",
        "",
        "## Summary",
        "| Table | Partitions | Issues | Fixed | Status |",
        "|---|---|---|---|---|",
    ]
    for a in audits:
        ni = len(a.issues); nf = sum(1 for i in a.issues if i.fix_applied)
        if a.skipped: lines.append(f"| {a.table} | — | — | — | SKIP ({a.skip_reason}) |")
        else: lines.append(f"| {a.table} | {a.partitions_scanned} | {ni} | {nf} | {a.status} |")
    lines.append(""); lines.append("## Detailed Findings")
    for a in audits:
        if a.skipped or not a.issues: continue
        lines.append(f"### {a.table}")
        lines.append(f"- Partitions scanned: {a.partitions_scanned}")
        by_check: dict[str, list[Issue]] = {}
        for i in a.issues: by_check.setdefault(i.check, []).append(i)
        for ck, ilist in by_check.items():
            s = ilist[0]
            lines.append(f"- **{ck}** ({s.severity}): {len(ilist)} [partition={s.partition}] — {s.detail}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ======================================================================
# CLI handler
# ======================================================================

def _cmd_data_audit(args: argparse.Namespace) -> int:
    today = datetime.now(); today_str = today.strftime("%Y-%m-%d")
    tables_val = getattr(args, "tables", None) or ""
    if tables_val.strip():
        table_names = [t.strip() for t in tables_val.split(",") if t.strip()]
        unknown = [t for t in table_names if not TABLES.has(t)]
        if unknown:
            print(f"Error: unknown table(s): {unknown}", file=__import__("sys").stderr); return 1
    else: table_names = sorted(TABLES.list_all().keys())
    do_fix = bool(getattr(args, "fix", False))
    dry_run = bool(getattr(args, "dry_run", False))
    sample_limit = getattr(args, "sample_limit", _SAMPLE_LIMIT)
    if not table_names: print("Error: no tables", file=__import__("sys").stderr); return 1

    print(f"[audit] mode={'FIX' if do_fix and not dry_run else 'DRY-RUN'} "
          f"tables={len(table_names)} sample_limit={sample_limit}", file=__import__("sys").stderr)

    audits, audit_log = audit_tables(table_names, do_fix=do_fix and not dry_run, sample_limit=sample_limit)
    total_issues = sum(len(a.issues) for a in audits)
    total_fixed = sum(sum(1 for i in a.issues if i.fix_applied) for a in audits)

    print(f"\nAudit complete: {len(audits)} tables, {total_issues} issues, {total_fixed} fixes")
    print(f"\n  {'TABLE':<30s} {'STATUS':<10s} {'ISSUES':>7s} {'FIXED':>7s}")
    print(f"  {'-'*30} {'-'*10} {'-'*7} {'-'*7}")
    for a in audits:
        ni = len(a.issues); nf = sum(1 for i in a.issues if i.fix_applied)
        st = a.status if not a.skipped else f"SKIP({a.skip_reason})"
        print(f"  {a.table:<30s} {st:<10s} {ni:>7d} {nf:>7d}")

    if not getattr(args, "quiet", False):
        for a in audits:
            if a.skipped or not a.issues: continue
            print(f"\n  {a.table}:")
            for i in a.issues[:5]:
                m = "+" if i.fix_applied else ("!" if i.fixable else "·")
                print(f"    {m} [{i.check}/{i.severity}] {i.partition}: {i.detail}")
            if len(a.issues) > 5: print(f"    ... and {len(a.issues) - 5} more")

    output = getattr(args, "output", None)
    if output: out_path = Path(output)
    else: out_path = Path("data_cache") / "temp" / "audit" / f"audit_{today_str}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_report(audits, out_path, today_str=today_str,
                  total_registered=len(TABLES.list_all()), did_fix=do_fix and not dry_run)
    print(f"\nReport: {out_path}")

    log_path = out_path.parent / "audit_log.jsonl"
    entries: list[dict[str, Any]] = []
    for a in audits:
        for i in a.issues:
            entries.append(dict(table=i.table, partition=i.partition, check=i.check,
                                severity=i.severity, detail=i.detail, fixable=i.fixable,
                                fix_applied=i.fix_applied, dry_run=not do_fix or dry_run,
                                timestamp=datetime.now().isoformat()))
    entries.extend(audit_log)
    with open(log_path, "w", encoding="utf-8") as f:
        for e in entries: f.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")
    print(f"Log: {log_path}")

    unresolved = sum(1 for a in audits for i in a.issues if i.fixable and not i.fix_applied)
    if dry_run: return 0
    return 0 if unresolved == 0 else 2


# ======================================================================
# Registration (called from data.py register())
# ======================================================================

def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("audit", help="审计 schema/完整性/新鲜度；默认 dry-run，--fix 生效")
    p.add_argument("--tables", type=str, default="", help="逗号分隔的表名（默认全部）")
    p.add_argument("--fix", action="store_true", help="实际修复：rename/normalize/date32/drop _source")
    p.add_argument("--dry-run", action="store_true", help="显式 dry-run（默认即此）")
    p.add_argument("--output", "-o", type=str, default=None, help="report.md 路径")
    p.add_argument("--sample-limit", type=int, default=_SAMPLE_LIMIT,
                   help=f"每表采样分区数（默认{_SAMPLE_LIMIT}）")
    p.add_argument("--quiet", action="store_true", help="只输出汇总")
    p.set_defaults(handler=_cmd_data_audit)
