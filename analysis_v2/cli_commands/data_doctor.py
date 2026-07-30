"""`analysis-v2 data doctor` — 数据层健康总览。

聚合 3 个独立体检 → 单条裁决（argparse/打印/退出码 only — 检查/聚合/裁决逻辑
都在 `analysis_v2.data_quality.doctor`）：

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
"""
from __future__ import annotations

import argparse
import json

from analysis_v2.data_quality.doctor import DoctorReport, collect_report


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
