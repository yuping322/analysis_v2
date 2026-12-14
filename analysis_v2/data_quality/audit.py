"""数据审计 + 自愈：schema/完整性/新鲜度检查与自动修复。

被 `analysis_v2.cli_commands.data_audit` 消费（CLI 只做 argparse/打印/退出码，
所有检查/修复/报告生成逻辑都在这里）。
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core.config import MARKET_DATA_DIR, TEMP_AUDIT_DIR
from analysis_v2.core.field_mapping import normalize_symbol as _norm_symbol
from analysis_v2.schemas import TABLES

logger = logging.getLogger(__name__)

_RENAME_HINTS: dict[str, str] = {
    "pe": "pe_ratio",
    "pe_ttm": "pe_ratio",
    "pb": "pb_ratio",
    "ps": "ps_ratio",
    "pcf": "pcf_ratio",
    "peg": "peg_ratio",
    "turnover": "turnover_rate",
    "turnover_ratio_f": "turnover_ratio",
    "total_share": "total_shares",
    "float_share": "circulating_shares",
    "circ_mv": "circulating_market_cap",
    "total_mv": "market_cap",
    "ts_code": "symbol",
    "trade_date": "date",
    "vol": "volume",
    "pct_chg": "change_pct",
    "prev_close": "pre_close",
}


@dataclass
class Issue:
    table: str
    partition: str
    check: str
    severity: str
    detail: str
    fixable: bool = False
    fix_applied: bool = False
    before: Any = None
    after: Any = None


@dataclass
class TableAudit:
    table: str
    issues: list[Issue] = field(default_factory=list)
    partitions_scanned: int = 0
    skipped: bool = False
    skip_reason: str = ""

    @property
    def status(self) -> str:
        if self.skipped:
            return "SKIP"
        if not self.issues:
            return "OK"
        fixable_issues = [i for i in self.issues if i.fixable]
        unfixable_issues = [i for i in self.issues if not i.fixable]
        if (
            fixable_issues
            and not unfixable_issues
            and all(i.fix_applied for i in fixable_issues)
        ):
            return "FIXED"
        return "ISSUES"


# ======================================================================
# Checks
# ======================================================================


def _check_schema(
    issues: list[Issue],
    table: str,
    partition: str,
    cols: set[str],
    schema_def: dict[str, str],
) -> None:
    expected = set(schema_def)
    missing = sorted(expected - cols)
    if missing:
        issues.append(
            Issue(
                table,
                partition,
                "missing_columns",
                "high",
                f"missing {len(missing)} schema cols: {missing[:5]}",
                fixable=True,
                before=missing,
            )
        )
    extra = sorted(cols - expected)
    bad = [c for c in extra if c.endswith(("_new", "_x", "_y"))]
    if bad:
        issues.append(
            Issue(
                table,
                partition,
                "extra_columns",
                "medium",
                f"pollution: {bad[:5]}",
                fixable=True,
                before=bad,
            )
        )


def _check_renames(
    issues: list[Issue],
    table: str,
    partition: str,
    cols: set[str],
    schema_def: dict[str, str],
) -> dict[str, str]:
    renames: dict[str, str] = {}
    for col in cols:
        t = _RENAME_HINTS.get(col)
        if t and t in schema_def:
            renames[col] = t
    if renames:
        issues.append(
            Issue(
                table,
                partition,
                "column_rename",
                "high",
                f"rename {len(renames)}: {dict(list(renames.items())[:3])}",
                fixable=True,
                before=renames,
            )
        )
    return renames


def _check_date_type(
    issues: list[Issue],
    table: str,
    partition: str,
    pf: pq.ParquetFile,
    schema_def: dict[str, str],
) -> None:
    drift: list[tuple[str, str]] = []
    for col, col_type in schema_def.items():
        if col_type != "date" or col not in pf.schema_arrow.names:
            continue
        idx = pf.schema_arrow.get_field_index(col)
        t = str(pf.schema_arrow.field(idx).type) if idx >= 0 else ""
        if "timestamp" in t:
            drift.append((col, t))
    if drift:
        issues.append(
            Issue(
                table,
                partition,
                "date_type",
                "medium",
                f"{len(drift)} cols timestamp→date32: {drift[:2]}",
                fixable=True,
                before=drift,
            )
        )


def _check_source(
    cols: set[str],
    schema_def: dict[str, str],
    issues: list[Issue],
    table: str,
    partition: str,
) -> None:
    if "_source" in cols and "_source" not in schema_def:
        issues.append(
            Issue(
                table,
                partition,
                "_source_pollution",
                "low",
                "pollution column",
                fixable=True,
                before=["_source"],
            )
        )


def _check_symbol(
    issues: list[Issue], table: str, partition: str, df: pd.DataFrame
) -> None:
    if "symbol" not in df.columns:
        return
    bad: list[str] = []
    for s in df["symbol"].dropna().astype(str).unique():
        try:
            n = _norm_symbol(s)
            if n != s and len(bad) < 5:
                bad.append(s)
        except (ValueError, TypeError):
            if len(bad) < 5:
                bad.append(s)
    if bad:
        issues.append(
            Issue(
                table,
                partition,
                "symbol_format",
                "high",
                f"{len(bad)} unnormalised: {bad}",
                fixable=True,
                before=bad,
            )
        )


def _check_stale(
    issues: list[Issue], table: str, partition: str, freq: str, today: datetime
) -> None:
    raw_part = partition.split("=", 1)[-1].strip()[:10]
    try:
        part_date = datetime.strptime(raw_part, "%Y-%m-%d").replace(
            tzinfo=timezone.utc
        )
    except ValueError:
        return
    today_utc = today if today.tzinfo is not None else today.replace(tzinfo=timezone.utc)
    lag = (today_utc.date() - part_date.date()).days
    thresh = 30 if freq == "daily" else 90
    if lag > thresh:
        issues.append(
            Issue(
                table,
                partition,
                "stale_data",
                "medium",
                f"latest partition {lag}d old (> {thresh}d)",
                fixable=False,
            )
        )


def _check_empty(issues: list[Issue], table: str, partition: str, rows: int) -> None:
    if rows == 0:
        issues.append(
            Issue(table, partition, "empty_partition", "low", "0 rows", fixable=False)
        )


# ======================================================================
# Partition audit
# ======================================================================


def audit_partition(
    table: str,
    meta: Any,
    partition: str,
    ppath: Path,
    today: datetime,
    *,
    is_first: bool = False,
    is_latest: bool = False,
) -> list[Issue]:
    issues: list[Issue] = []
    if not ppath.exists():
        issues.append(
            Issue(
                table,
                partition,
                "missing_file",
                "high",
                "file not found",
                fixable=False,
            )
        )
        return issues
    try:
        pf = pq.ParquetFile(ppath)
    except Exception as exc:
        issues.append(
            Issue(
                table,
                partition,
                "unreadable",
                "high",
                f"cannot read: {exc}",
                fixable=False,
            )
        )
        return issues

    cols = set(pf.schema_arrow.names)
    rows = pf.metadata.num_rows if pf.metadata else 0
    sd: dict[str, str] = meta.schema

    _check_empty(issues, table, partition, rows)
    _check_schema(issues, table, partition, cols, sd)
    _check_renames(issues, table, partition, cols, sd)
    _check_date_type(issues, table, partition, pf, sd)
    _check_source(cols, sd, issues, table, partition)
    if is_latest:
        _check_stale(issues, table, partition, meta.frequency, today)
    if is_first and rows > 0 and "symbol" in cols:
        try:
            tbl_arrow = (
                pf.read_row_group(0, columns=["symbol"])
                if pf.num_row_groups > 0
                else pf.read(columns=["symbol"])
            )
            df = tbl_arrow.to_pandas().head(5000)
            _check_symbol(issues, table, partition, df)
        except Exception as exc:
            logger.debug(
                "Symbol check failed for %s[%s] (%s): %s", table, partition, ppath, exc
            )
    return issues


# ======================================================================
# Fix partition (modular helpers)
# ======================================================================


def _apply_renames(
    df: pd.DataFrame,
    issues: list[Issue],
    ctx: dict[str, Any],
) -> tuple[pd.DataFrame, bool]:
    raw_renames: dict[str, str] = {}
    for i in issues:
        if (
            i.check == "column_rename"
            and not i.fix_applied
            and isinstance(i.before, dict)
        ):
            raw_renames.update(i.before)
    if not raw_renames:
        return df, False

    existing_cols = set(df.columns)
    safe_renames: dict[str, str] = {}
    claimed_targets: set[str] = set()
    for src_col, dst_col in raw_renames.items():
        if src_col not in existing_cols:
            continue
        if dst_col in existing_cols or dst_col in claimed_targets:
            logger.warning(
                "Skipping rename %s -> %s in %s[%s] to avoid duplicate column",
                src_col,
                dst_col,
                ctx["table"],
                ctx["partition"],
            )
            continue
        safe_renames[src_col] = dst_col
        claimed_targets.add(dst_col)

    if not safe_renames:
        return df, False

    df = df.rename(columns=safe_renames)
    ctx["audit_log"].append(
        {
            "table": ctx["table"],
            "partition": ctx["partition"],
            "fix_type": "column_rename",
            "before": list(safe_renames.keys()),
            "after": list(safe_renames.values()),
            "timestamp": ctx["ts"],
            "path": str(ctx["ppath"]),
        }
    )
    return df, True


def _apply_symbol_normalize(
    df: pd.DataFrame,
    issues: list[Issue],
    ctx: dict[str, Any],
) -> tuple[pd.DataFrame, bool]:
    if not (
        any(i.check == "symbol_format" and not i.fix_applied for i in issues)
        and "symbol" in df.columns
    ):
        return df, False
    def _safe_norm(val: Any) -> Any:
        if not (isinstance(val, str) and val.strip()):
            return val
        try:
            return _norm_symbol(val)
        except (ValueError, TypeError):
            return val

    df["symbol"] = df["symbol"].map(_safe_norm)
    ctx["audit_log"].append(
        {
            "table": ctx["table"],
            "partition": ctx["partition"],
            "fix_type": "symbol_normalize",
            "before": "raw",
            "after": "normalized",
            "timestamp": ctx["ts"],
            "path": str(ctx["ppath"]),
        }
    )
    return df, True


def _apply_date32_fix(
    df: pd.DataFrame,
    issues: list[Issue],
    ctx: dict[str, Any],
) -> tuple[pd.DataFrame, bool]:
    date_issues = [i for i in issues if i.check == "date_type" and not i.fix_applied]
    if not date_issues:
        return df, False

    target_cols: set[str] = {"date", "trade_date"}
    meta = TABLES.get_or_none(ctx["table"])
    if meta is not None:
        target_cols.update(c for c, t in meta.schema.items() if t == "date")
    for issue in date_issues:
        if isinstance(issue.before, list):
            for entry in issue.before:
                if isinstance(entry, (tuple, list)) and entry:
                    target_cols.add(str(entry[0]))

    converted: list[str] = []
    for col in sorted(target_cols):
        if col in df.columns and pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.date
            converted.append(col)

    if not converted:
        return df, False

    ctx["audit_log"].append(
        {
            "table": ctx["table"],
            "partition": ctx["partition"],
            "fix_type": "date_to_date32",
            "before": converted,
            "after": "date32",
            "timestamp": ctx["ts"],
            "path": str(ctx["ppath"]),
        }
    )
    return df, True


def _apply_drop_pollution(
    df: pd.DataFrame,
    issues: list[Issue],
    ctx: dict[str, Any],
) -> tuple[pd.DataFrame, set[str]]:
    applied: set[str] = set()
    want_source = any(
        i.check == "_source_pollution" and not i.fix_applied for i in issues
    )
    want_extra = any(i.check == "extra_columns" and not i.fix_applied for i in issues)
    if not (want_source or want_extra):
        return df, applied

    drop: list[str] = []
    if want_source and "_source" in df.columns:
        drop.append("_source")
        applied.add("_source_pollution")
    if want_extra:
        extra_cols = [c for c in df.columns if c.endswith(("_new", "_x", "_y"))]
        if extra_cols:
            drop.extend(extra_cols)
            applied.add("extra_columns")

    if not drop:
        return df, set()

    df = df.drop(columns=drop)
    ctx["audit_log"].append(
        {
            "table": ctx["table"],
            "partition": ctx["partition"],
            "fix_type": "drop_pollution",
            "before": drop,
            "after": "[removed]",
            "timestamp": ctx["ts"],
            "path": str(ctx["ppath"]),
        }
    )
    return df, applied


def _apply_add_missing_columns(
    df: pd.DataFrame,
    issues: list[Issue],
    ctx: dict[str, Any],
) -> tuple[pd.DataFrame, bool]:
    missing: set[str] = set()
    for i in issues:
        if (
            i.check == "missing_columns"
            and not i.fix_applied
            and isinstance(i.before, list)
        ):
            missing.update(i.before)
    if not missing:
        return df, False

    meta = TABLES.get_or_none(ctx["table"])
    if meta is None:
        return df, False

    add = [c for c in meta.schema if c not in df.columns]
    if not add:
        return df, False

    for col in add:
        col_type = meta.schema.get(col, "")
        if col_type in ("float64", "float"):
            df[col] = pd.Series([float("nan")] * len(df), dtype="float64")
        elif col_type in ("int64", "int"):
            df[col] = pd.Series([pd.NA] * len(df), dtype="Int64")
        elif col_type in ("string", "str"):
            df[col] = pd.Series([pd.NA] * len(df), dtype="string")
        else:
            df[col] = pd.NA

    ctx["audit_log"].append(
        {
            "table": ctx["table"],
            "partition": ctx["partition"],
            "fix_type": "add_missing_columns",
            "before": "[missing]",
            "after": add,
            "timestamp": ctx["ts"],
            "path": str(ctx["ppath"]),
        }
    )
    return df, True


def fix_partition(
    issues: list[Issue],
    table: str,
    partition: str,
    ppath: Path,
    audit_log: list[dict[str, Any]],
) -> int:
    if not ppath.exists():
        return 0
    try:
        df = pd.read_parquet(ppath)
    except Exception as exc:
        logger.warning("Cannot read parquet %s for fix: %s", ppath, exc)
        return 0
    if df.empty:
        return 0

    ctx = {
        "table": table,
        "partition": partition,
        "ppath": ppath,
        "audit_log": audit_log,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    applied_checks: set[str] = set()

    df, did_rename = _apply_renames(df, issues, ctx)
    if did_rename:
        applied_checks.add("column_rename")

    df, did_sym = _apply_symbol_normalize(df, issues, ctx)
    if did_sym:
        applied_checks.add("symbol_format")

    df, did_date = _apply_date32_fix(df, issues, ctx)
    if did_date:
        applied_checks.add("date_type")

    df, drop_checks = _apply_drop_pollution(df, issues, ctx)
    applied_checks.update(drop_checks)

    df, did_missing = _apply_add_missing_columns(df, issues, ctx)
    if did_missing:
        applied_checks.add("missing_columns")

    if not applied_checks:
        return 0

    tmp = ppath.with_suffix(ppath.suffix + ".tmp." + uuid.uuid4().hex[:8])
    try:
        df.to_parquet(tmp, index=False, compression="snappy")
        tmp.replace(ppath)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise

    for i in issues:
        if i.check in applied_checks:
            i.fix_applied = True
    return len(applied_checks)


# ======================================================================
# Top-level
# ======================================================================

DEFAULT_SAMPLE_LIMIT = 50


def _even_sample(total: int, n: int) -> list[int]:
    if n <= 0 or total <= 0:
        return []
    if n >= total:
        return list(range(total))
    if n == 1:
        return [total - 1]
    return sorted({round(i * (total - 1) / (n - 1)) for i in range(n)})


def audit_tables(
    table_names: list[str],
    *,
    do_fix: bool = False,
    sample_limit: int = DEFAULT_SAMPLE_LIMIT,
) -> tuple[list[TableAudit], list[dict[str, Any]]]:
    today = datetime.now(timezone.utc)
    audit_log: list[dict[str, Any]] = []
    audits: list[TableAudit] = []
    store = _get_store()
    for tbl in table_names:
        meta = TABLES.get_or_none(tbl)
        if meta is None:
            audits.append(
                TableAudit(table=tbl, skipped=True, skip_reason="unknown_table")
            )
            continue
        audit = TableAudit(table=tbl)
        pv_list = store._partition.list_all_partitions(
            tbl, meta.storage_layer, meta.partition_by
        )
        if not pv_list:
            audit.skipped = True
            audit.skip_reason = "no_partitions"
            audits.append(audit)
            continue
        indices = _even_sample(len(pv_list), min(sample_limit, len(pv_list)))
        audit.partitions_scanned = len(indices)
        for idx, pv_idx in enumerate(indices):
            pv = pv_list[pv_idx]
            files = store._partition.list_partition_files(
                tbl, meta.storage_layer, meta.partition_by, pv
            )
            if not files:
                continue
            is_first = idx == 0
            is_latest = idx == len(indices) - 1
            for f_idx, fpath in enumerate(files):
                audit.issues.extend(
                    audit_partition(
                        tbl,
                        meta,
                        pv,
                        Path(fpath),
                        today,
                        is_first=is_first and f_idx == 0,
                        is_latest=is_latest and f_idx == 0,
                    )
                )
        if do_fix:
            by_part: dict[str, list[Issue]] = {}
            for i in audit.issues:
                if i.fixable:
                    by_part.setdefault(i.partition, []).append(i)
            for pv, pissues in by_part.items():
                files = store._partition.list_partition_files(
                    tbl, meta.storage_layer, meta.partition_by, pv
                )
                for fpath in files:
                    try:
                        fix_partition(pissues, tbl, pv, Path(fpath), audit_log)
                    except Exception as exc:
                        logger.warning("fix_partition failed for %s/%s (%s): %s", tbl, pv, fpath, exc)
                        audit.issues.append(
                            Issue(
                                tbl,
                                pv,
                                "fix_error",
                                "high",
                                f"fix_partition failed ({Path(fpath).name}): {exc}",
                                fixable=False,
                            )
                        )
        audits.append(audit)
    return audits, audit_log


_STORE_HOLDER: dict[str, Any] = {"store": None}


def _get_store():
    if _STORE_HOLDER["store"] is None:
        from analysis_v2.core.store.manager import StoreManager

        _STORE_HOLDER["store"] = StoreManager(MARKET_DATA_DIR, table_registry=TABLES)
    return _STORE_HOLDER["store"]


# ======================================================================
# Reporting
# ======================================================================


def write_report(
    audits: list[TableAudit],
    path: Path,
    *,
    today_str: str,
    total_registered: int,
    did_fix: bool,
) -> None:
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
        ni = len(a.issues)
        nf = sum(1 for i in a.issues if i.fix_applied)
        if a.skipped:
            lines.append(f"| {a.table} | — | — | — | SKIP ({a.skip_reason}) |")
        else:
            lines.append(
                f"| {a.table} | {a.partitions_scanned} | {ni} | {nf} | {a.status} |"
            )
    lines.append("")
    lines.append("## Detailed Findings")
    for a in audits:
        if a.skipped or not a.issues:
            continue
        lines.append(f"### {a.table}")
        lines.append(f"- Partitions scanned: {a.partitions_scanned}")
        by_check: dict[str, list[Issue]] = {}
        for i in a.issues:
            by_check.setdefault(i.check, []).append(i)
        for ck, ilist in by_check.items():
            s = ilist[0]
            lines.append(
                f"- **{ck}** ({s.severity}): {len(ilist)} [partition={s.partition}] — {s.detail}"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_audit_log(
    audits: list[TableAudit],
    audit_log: list[dict[str, Any]],
    log_path: Path,
    *,
    dry_run: bool,
) -> None:
    """把本次 audit 的 issues + fix 记录追加写入 jsonl 日志。"""
    now_iso = datetime.now(timezone.utc).isoformat()
    entries: list[dict[str, Any]] = [
        {
            "table": i.table,
            "partition": i.partition,
            "check": i.check,
            "severity": i.severity,
            "detail": i.detail,
            "fixable": i.fixable,
            "fix_applied": i.fix_applied,
            "dry_run": dry_run,
            "timestamp": now_iso,
        }
        for a in audits
        for i in a.issues
    ]
    entries.extend(audit_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.writelines(
            json.dumps(e, ensure_ascii=False, default=str) + "\n" for e in entries
        )


# ======================================================================
# Weekly gap report
# ======================================================================


def _parse_iso(ts: str) -> datetime | None:
    """解析 ISO 字符串为 aware datetime；失败或空时返回 None。"""
    if not ts:
        return None
    try:
        d = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d


def _collect_sync_manifests(week_ago: datetime) -> list[dict[str, Any]]:
    """扫描 TEMP_AUDIT_DIR 下 sync_*.json，返回过去 7 天内的 manifest。"""
    manifests: list[dict[str, Any]] = []
    if not TEMP_AUDIT_DIR.exists():
        return manifests
    if week_ago.tzinfo is None:
        week_ago = week_ago.replace(tzinfo=timezone.utc)
    for p in sorted(TEMP_AUDIT_DIR.glob("sync_*.json")):
        try:
            with p.open(encoding="utf-8") as f:
                data = json.load(f)
            d = _parse_iso(data.get("started_at", ""))
            if d and d >= week_ago:
                manifests.append(data)
        except Exception as exc:
            logger.debug("Skipping unreadable sync manifest %s: %s", p, exc)
            continue
    return manifests


def _collect_audit_entries(week_ago: datetime) -> list[dict[str, Any]]:
    """读 audit_log.jsonl，返回过去 7 天内的条目。"""
    entries: list[dict[str, Any]] = []
    log_path = TEMP_AUDIT_DIR / "audit_log.jsonl"
    if not log_path.exists():
        return entries
    if week_ago.tzinfo is None:
        week_ago = week_ago.replace(tzinfo=timezone.utc)
    with log_path.open(encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
                d = _parse_iso(e.get("timestamp", ""))
                if d and d >= week_ago:
                    entries.append(e)
            except Exception:
                continue
    return entries


def _compute_missing_sync_dates(
    manifests: list[dict[str, Any]],
    week_ago: datetime,
    today: datetime,
) -> tuple[list[str], list[str]]:
    """返回 (missing_daily, missing_event)：最近 7 个 weekday 中应有但缺 manifest 的日期。"""
    expected_plans: dict[str, set[str]] = {"daily": set(), "event": set()}
    for m in manifests:
        plan = m.get("plan")
        started = str(m.get("started_at") or "")[:10]
        if plan in expected_plans and started:
            expected_plans[plan].add(started)
    weekdays_7d: set[str] = set()
    cur = week_ago
    while cur <= today:
        if cur.weekday() < 5:
            weekdays_7d.add(cur.strftime("%Y-%m-%d"))
        cur = cur + timedelta(days=1)
    missing_daily = sorted(weekdays_7d - expected_plans["daily"])
    missing_event = sorted(weekdays_7d - expected_plans["event"])
    return missing_daily, missing_event


def _extract_sample_error(stages: Any) -> str:
    """从 stages 字典中提取第一条 fail 的 sample error。"""
    if not isinstance(stages, dict):
        return ""
    for s in stages.values():
        if not isinstance(s, dict):
            continue
        fails_in_stage = s.get("fail", [])
        if not fails_in_stage:
            continue
        fe = fails_in_stage[0]
        if isinstance(fe, dict):
            return str(fe.get("error") or "")[:80]
        return str(fe)[:80]
    return ""


def _format_weekly_report(
    *,
    today_str: str,
    week_ago_str: str,
    manifests: list[dict[str, Any]],
    audit_entries: list[dict[str, Any]],
    by_plan: dict[str, list[dict[str, Any]]],
    by_check: dict[str, list[dict[str, Any]]],
    missing_daily: list[str],
    missing_event: list[str],
) -> list[str]:
    """构造 weekly gap report 的全部行。"""
    lines = [
        "# Weekly Data Gap Report",
        f"- Generated: {today_str}",
        f"- Window: last 7 days (since {week_ago_str})",
        f"- Sync manifests in window: {len(manifests)}",
        f"- Audit entries in window: {len(audit_entries)}",
        "",
        "## Sync Summary by Plan",
        "| Plan | Runs | Fail | Total OK | Total Fail | Avg Duration (s) |",
        "|---|---|---|---|---|---|",
    ]
    for plan, items in sorted(by_plan.items(), key=lambda kv: str(kv[0])):
        runs = len(items)
        fails = sum(1 for m in items if (m.get("exit_code") or 0) != 0)
        ok_sum = sum(int(m.get("ok") or 0) for m in items)
        fail_sum = sum(int(m.get("fail") or 0) for m in items)
        durs = [float(m.get("duration_sec") or 0.0) for m in items]
        avg_dur = sum(durs) / len(durs) if durs else 0.0
        lines.append(
            f"| {plan} | {runs} | {fails} | {ok_sum} | {fail_sum} | {avg_dur:.1f} |"
        )
    lines.append("")

    if missing_daily or missing_event:
        lines.append("## Missing Sync Dates (weekdays expected)")
        if missing_daily:
            lines.append(f"- daily: {', '.join(missing_daily)}")
        if missing_event:
            lines.append(f"- event: {', '.join(missing_event)}")
        lines.append("")

    failed_runs = [m for m in manifests if (m.get("exit_code") or 0) != 0]
    if failed_runs:
        lines.append("## Failed Sync Runs")
        lines.append("| Run ID | Plan | Started | OK | Fail | Sample Error |")
        lines.append("|---|---|---|---|---|---|")
        for m in failed_runs[:20]:
            sample_err = _extract_sample_error(m.get("stages") or {})
            started_str = str(m.get("started_at") or "")[:19]
            lines.append(
                f"| {m.get('run_id') or ''} | {m.get('plan') or ''} | "
                f"{started_str} | {m.get('ok') or 0} | "
                f"{m.get('fail') or 0} | {sample_err} |"
            )
        lines.append("")

    if audit_entries:
        lines.append("## Audit Issue Distribution (by check)")
        lines.append("| Check | Severity | Count | Sample Detail |")
        lines.append("|---|---|---|---|")
        for ck, items in sorted(by_check.items(), key=lambda kv: str(kv[0])):
            sev = str(items[0].get("severity") or "")
            sample = str(items[0].get("detail") or "")[:60]
            lines.append(f"| {ck} | {sev} | {len(items)} | {sample} |")
        lines.append("")
    return lines


@dataclass
class WeeklyGapReport:
    lines: list[str]
    today_str: str
    monday_str: str
    manifests_count: int
    audit_entries_count: int
    failed_runs: int
    missing_daily: list[str]
    missing_event: list[str]
    has_gap: bool


def build_weekly_gap_report(now: datetime | None = None) -> WeeklyGapReport:
    """聚合最近 7 天 sync manifest + audit_log，生成 weekly gap report。"""
    today = now or datetime.now(timezone.utc)
    today_str = today.strftime("%Y-%m-%d")
    week_ago = today - timedelta(days=7)

    manifests = _collect_sync_manifests(week_ago)
    audit_entries = _collect_audit_entries(week_ago)

    by_plan: dict[str, list[dict[str, Any]]] = {}
    for m in manifests:
        by_plan.setdefault(str(m.get("plan") or "unknown"), []).append(m)

    missing_daily, missing_event = _compute_missing_sync_dates(
        manifests, week_ago, today
    )

    by_check: dict[str, list[dict[str, Any]]] = {}
    for e in audit_entries:
        ck = e.get("check") or e.get("fix_type") or "unknown"
        by_check.setdefault(str(ck), []).append(e)

    monday_str = (today - timedelta(days=today.weekday())).strftime("%Y-%m-%d")

    lines = _format_weekly_report(
        today_str=today_str,
        week_ago_str=week_ago.strftime("%Y-%m-%d"),
        manifests=manifests,
        audit_entries=audit_entries,
        by_plan=by_plan,
        by_check=by_check,
        missing_daily=missing_daily,
        missing_event=missing_event,
    )

    failed_runs = sum(1 for m in manifests if (m.get("exit_code") or 0) != 0)
    has_gap = bool(missing_daily or missing_event or failed_runs)

    return WeeklyGapReport(
        lines=lines,
        today_str=today_str,
        monday_str=monday_str,
        manifests_count=len(manifests),
        audit_entries_count=len(audit_entries),
        failed_runs=failed_runs,
        missing_daily=missing_daily,
        missing_event=missing_event,
        has_gap=has_gap,
    )
