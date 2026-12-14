"""数据层健康总览：聚合 schema / 字段契约 / 新鲜度 3 项独立体检 → 单条裁决。

退出码契约（与 `quality_gate.severity` 对齐）：
  - 0 = HEALTHY    (无 critical、无 warning)
  - 1 = DEGRADED   (有 warning 但无 critical)
  - 2 = UNHEALTHY  (有 critical)
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

_VERDICT_HEALTHY = "HEALTHY"
_VERDICT_DEGRADED = "DEGRADED"
_VERDICT_UNHEALTHY = "UNHEALTHY"


@dataclass
class CheckResult:
    """单个子检查的聚合结果。"""

    critical: int = 0
    warning: int = 0
    info: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_critical(self) -> bool:
        return self.critical > 0

    @property
    def is_warning(self) -> bool:
        return self.warning > 0


@dataclass
class DoctorReport:
    """完整 doctor 报告。"""

    verdict: str
    exit_code: int
    timestamp: str
    schema_check: CheckResult
    fields_check: CheckResult
    freshness_check: CheckResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            "timestamp": self.timestamp,
            "checks": {
                "schema": self._check_dict(self.schema_check),
                "fields": self._check_dict(self.fields_check),
                "freshness": self._check_dict(self.freshness_check),
            },
        }

    @staticmethod
    def _check_dict(c: CheckResult) -> dict[str, Any]:
        d: dict[str, Any] = {
            "critical": c.critical,
            "warning": c.warning,
            "info": c.info,
        }
        d.update(c.extra)
        return d


# ---------------------------------------------------------------------------
# 子检查调用 — 用 subprocess 调子命令，避免 import 诱发 data 层状态
# ---------------------------------------------------------------------------


def _run_subcmd(*args: str, timeout: int = 300) -> tuple[int, str, str]:
    """调 `python -m analysis_v2.cli <args...>`，返回 (rc, stdout, stderr)。"""
    try:
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-m", "analysis_v2.cli", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return 124, "", f"timeout after {timeout}s: {exc}"
    except OSError as exc:
        return 127, "", f"subprocess error: {exc}"
    return proc.returncode, proc.stdout, proc.stderr


def _parse_error_result(rc: int, out: str, err: str) -> CheckResult:
    """子命令执行失败或输出非 JSON 时必须报 critical，绝不静默返回 HEALTHY。"""
    return CheckResult(
        critical=1,
        extra={
            "parse_error": True,
            "exit_code": rc,
            "stdout_tail": out[-200:],
            "stderr_tail": err[-200:],
        },
    )


def _check_schema() -> CheckResult:
    """`data audit --json --quiet`：扫所有表 partition。"""
    rc, out, err = _run_subcmd("data", "audit", "--json", "--quiet")
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return _parse_error_result(rc, out, err)
    if not isinstance(data, dict):
        return _parse_error_result(rc, out, err)

    issue_tables: dict[str, set[str]] = {"critical": set(), "warning": set()}
    critical = 0
    warning = 0
    info = 0
    for evt in data.get("events", []):
        sev = str(evt.get("severity", "")).lower()
        tbl = evt.get("table", "")
        if sev in {"critical", "high"}:
            critical += 1
            if tbl:
                issue_tables["critical"].add(tbl)
        elif sev in {"warning", "medium"}:
            warning += 1
            if tbl:
                issue_tables["warning"].add(tbl)
        else:
            info += 1

    return CheckResult(
        critical=critical,
        warning=warning,
        info=info,
        extra={
            "issue_tables": {
                "critical": sorted(issue_tables["critical"]),
                "warning": sorted(issue_tables["warning"]),
            },
            "audit_exit_code": rc,
            "tables_scanned": data.get("tables_scanned", 0),
        },
    )


def _check_fields() -> CheckResult:
    """`data field audit --json`：schema ↔ alias 覆盖率。"""
    rc, out, err = _run_subcmd("data", "field", "audit", "--json")
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return _parse_error_result(rc, out, err)
    if not isinstance(data, dict):
        return _parse_error_result(rc, out, err)
    critical = int(data.get("critical_count") or 0)
    warning = int(data.get("warning_count") or 0)
    findings = data.get("findings")
    findings_len = len(findings) if isinstance(findings, list) else 0
    info = max(0, findings_len - critical - warning)
    return CheckResult(
        critical=critical,
        warning=warning,
        info=info,
        extra={
            "audit_exit_code": rc,
            "tables_scanned": data.get("tables_scanned", 0),
            "schema_columns": data.get("schema_columns_total", 0),
        },
    )


def _check_freshness(max_lag_hours: int = 48) -> CheckResult:
    """`data freshness --json`：返回 stale 表列表。"""
    rc, out, err = _run_subcmd(
        "data", "freshness", "--json", "--max-lag-hours", str(max_lag_hours)
    )
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return _parse_error_result(rc, out, err)
    if not isinstance(data, dict):
        return _parse_error_result(rc, out, err)

    stale_tables: set[str] = set()
    no_data_count = 0
    if isinstance(data, dict):
        if isinstance(data.get("no_data"), list):
            no_data_count = len(data["no_data"])
        for key in ("stale", "stale_tables", "lagging_tables"):
            val = data.get(key)
            if isinstance(val, list):
                for entry in val:
                    if isinstance(entry, dict):
                        name = entry.get("table") or entry.get("name", "")
                        if name:
                            stale_tables.add(str(name))
                    elif entry:
                        stale_tables.add(str(entry))
        if "tables" in data and isinstance(data["tables"], list):
            for t in data["tables"]:
                if not isinstance(t, dict):
                    continue
                name = t.get("table") or t.get("name", "")
                status = str(t.get("status", "")).lower()
                hours_behind = (
                    t["hours_behind"]
                    if t.get("hours_behind") is not None
                    else t.get("lag_hours")
                )
                if name and (
                    "stale" in status
                    or (hours_behind is not None and hours_behind > max_lag_hours)
                ):
                    stale_tables.add(str(name))

    sorted_stale = sorted(stale_tables)
    warning_count = len(sorted_stale)
    if rc != 0 and warning_count == 0:
        warning_count = 1
    return CheckResult(
        critical=0,
        warning=warning_count,
        info=no_data_count,
        extra={
            "freshness_exit_code": rc,
            "stale_tables": sorted_stale,
            "no_data_count": no_data_count,
            "max_lag_hours": max_lag_hours,
        },
    )


# ---------------------------------------------------------------------------
# 裁决
# ---------------------------------------------------------------------------


def _decide(report: DoctorReport) -> tuple[str, int]:
    if (
        report.schema_check.is_critical
        or report.fields_check.is_critical
        or report.freshness_check.is_critical
    ):
        return _VERDICT_UNHEALTHY, 2
    if (
        report.schema_check.is_warning
        or report.fields_check.is_warning
        or report.freshness_check.is_warning
    ):
        return _VERDICT_DEGRADED, 1
    return _VERDICT_HEALTHY, 0


def collect_report(max_lag_hours: int = 48) -> DoctorReport:
    schema_check = _check_schema()
    fields_check = _check_fields()
    freshness_check = _check_freshness(max_lag_hours=max_lag_hours)
    now = datetime.now(timezone.utc).isoformat()
    report = DoctorReport(
        verdict=_VERDICT_HEALTHY,
        exit_code=0,
        timestamp=now,
        schema_check=schema_check,
        fields_check=fields_check,
        freshness_check=freshness_check,
    )
    report.verdict, report.exit_code = _decide(report)
    return report
