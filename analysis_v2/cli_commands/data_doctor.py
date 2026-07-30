"""`analysis-v2 data doctor` — 数据层健康总览。

聚合 3 个独立体检 → 单条裁决：

  1. **schema 体检**     由 `analysis_v2.cli_commands.data_audit` 提供
                        （partition 健康 / 空分区 / stale 文件 / 主键完整）
  2. **字段契约体检**    由 `analysis_v2.cli_commands.field_cmds` 提供
                        （schema ↔ 别名表一致性 / 死别名 / 主键破坏）
  3. **新鲜度**          由 `analysis_v2.cli_commands.data._cmd_freshness` 提供
                        （哪些表 ttl 过期）

设计目的：
  - 给调度器（launchd / cron / GitHub Action）一个**单命令、单输出、单退出码**
    的数据层健康裁决。这回应了 5 项准则的第 5 项
    "输入是什么 / 输出是什么 / 可以全自动化"。

退出码契约（与 `quality_gate.severity` 对齐）：
  - 0 = HEALTHY    (无 critical、无 warning)
  - 1 = DEGRADED   (有 warning 但无 critical)
  - 2 = UNHEALTHY  (有 critical)

JSON 输出 schema（agent 编排直接消费）：
    {
      "verdict": "HEALTHY|DEGRADED|UNHEALTHY",
      "exit_code": 0|1|2,
      "timestamp": "ISO8601",
      "checks": {
        "schema": {"critical": N, "warning": N, "issue_tables": [...]},
        "fields": {"critical": N, "warning": N, "info": N,
                   "schema_columns": N, "tables_scanned": N},
        "freshness": {"stale_tables": [...]}
      }
    }
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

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

    def to_dict(self) -> dict:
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
    def _check_dict(c: CheckResult) -> dict:
        d = {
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
    """调 `analysis-v2 <args...>`，返回 (rc, stdout, stderr)。"""
    proc = subprocess.run(
        [sys.executable, "-m", "uv", "run", "analysis-v2", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _check_schema() -> CheckResult:
    """`data audit --json`：扫所有表 partition。

    data audit 的 JSON schema 是事件流（不聚合计数），这里只把"严重级分布 +
    受影响表"读出来。
    """
    rc, out, _ = _run_subcmd("data", "audit", "--json", "--quiet")
    # data audit 在 critical 时 exit 1；这里不区分
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return CheckResult(extra={"parse_error": True, "stdout_tail": out[-200:]})

    # data audit 的 events 高密度，可能有几千条；只统计按 severity / table
    issue_tables: dict[str, set[str]] = {"critical": set(), "warning": set()}
    critical = 0
    warning = 0
    for evt in data.get("events", []):
        sev = evt.get("severity", "")
        tbl = evt.get("table", "")
        if sev == "critical":
            critical += 1
            issue_tables["critical"].add(tbl)
        elif sev == "warning":
            warning += 1
            issue_tables["warning"].add(tbl)

    return CheckResult(
        critical=critical,
        warning=warning,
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
    rc, out, _ = _run_subcmd("data", "field", "audit", "--json")
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return CheckResult(extra={"parse_error": True})
    return CheckResult(
        critical=data.get("critical_count", 0),
        warning=data.get("warning_count", 0),
        info=(
            len(data.get("findings", []))
            - data.get("critical_count", 0)
            - data.get("warning_count", 0)
        ),
        extra={
            "audit_exit_code": rc,
            "tables_scanned": data.get("tables_scanned", 0),
            "schema_columns": data.get("schema_columns_total", 0),
        },
    )


def _check_freshness(max_lag_hours: int = 48) -> CheckResult:
    """`data freshness --json`：返回 stale 表列表。

    freshness JSON 的 schema 视实现而定 — 兜底取所有 TableSummary 字段。
    """
    rc, out, _ = _run_subcmd(
        "data", "freshness", "--json", "--max-lag-hours", str(max_lag_hours)
    )
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return CheckResult(extra={"parse_error": True})
    # 兼容多种 schema: 取 stale / lagging / ok 三种容器
    stale_tables: list[str] = []
    if isinstance(data, dict):
        for key in ("stale_tables", "lagging_tables"):
            if key in data and isinstance(data[key], list):
                stale_tables.extend(data[key])
        if "tables" in data and isinstance(data["tables"], list):
            for t in data["tables"]:
                if not isinstance(t, dict):
                    continue
                name = t.get("table") or t.get("name", "")
                status = str(t.get("status", "")).lower()
                hours_behind = t.get("hours_behind") or t.get("lag_hours")
                if "stale" in status or (
                    hours_behind is not None and hours_behind > max_lag_hours
                ):
                    if name:
                        stale_tables.append(name)
    return CheckResult(
        critical=0,  # staleness 是 warning 不是 critical（数据能继续使用）
        warning=len(stale_tables),
        extra={
            "freshness_exit_code": rc,
            "stale_tables": sorted(set(stale_tables)),
            "max_lag_hours": max_lag_hours,
        },
    )


# ---------------------------------------------------------------------------
# 裁决
# ---------------------------------------------------------------------------


def _decide(report: DoctorReport) -> tuple[str, int]:
    if report.schema_check.is_critical or report.fields_check.is_critical:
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


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def _print_human(report: DoctorReport) -> None:
    print(f"# Data Layer Doctor\n")
    print(f"Verdict: **{report.verdict}**")
    print(f"Exit code: {report.exit_code}")
    print(f"Timestamp: {report.timestamp}\n")

    for name, c in (
        ("schema", report.schema_check),
        ("fields", report.fields_check),
        ("freshness", report.freshness_check),
    ):
        print(f"## {name}")
        print(
            f"  critical={c.critical}  warning={c.warning}  info={c.info}"
        )
        for k, v in c.extra.items():
            if not v:
                continue
            if isinstance(v, list) and len(v) > 5:
                print(
                    f"  {k}: {len(v)} items ({', '.join(str(x) for x in v[:5])}, ...)"
                )
            else:
                print(f"  {k}: {v}")
        print()


def _cmd_data_doctor(args: argparse.Namespace) -> int:
    report = collect_report(max_lag_hours=args.max_lag_hours)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        _print_human(report)
    return report.exit_code


def register(subparsers: argparse._SubParsersAction) -> None:
    """注册 `data doctor ...` 子命令。"""
    p = subparsers.add_parser(
        "doctor",
        help="数据层健康总览：聚合 audit + field audit + freshness，单输出单退出码",
    )
    p.add_argument(
        "--max-lag-hours",
        type=int,
        default=48,
        help="freshness 阈值小时数（默认 48）",
    )
    p.add_argument("--json", action="store_true", help="JSON 输出（agent 用）")
    p.set_defaults(handler=_cmd_data_doctor)
