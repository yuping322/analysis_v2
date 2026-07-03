"""attribution CLI — 记录判断/事后验证/生成报告"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from analysis_v2.attribution.judgment_log import JudgmentLog, JudgmentRecord
from analysis_v2.attribution.matrix import AttributionMatrix
from analysis_v2.attribution.reporting import generate_attribution_report
from analysis_v2.core.run_context import has_run_context, get_run_context

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    """注册 attribution CLI 子命令。

    用法:
        analysis-v2 attribution record --input judgments.json
        analysis-v2 attribution verify --start 2024-01-01 --end 2024-12-31 --horizon 60
        analysis-v2 attribution report --start 2024-01-01 --end 2024-12-31 --output /tmp/report
    """
    p = subparsers.add_parser(
        "attribution", help="成败归因：记录判断 / 事后验证 / 生成报告"
    )
    sub = p.add_subparsers(dest="action", required=True)

    # record
    pr = sub.add_parser("record", help="从 JSON 文件批量导入判断")
    pr.add_argument("--input", required=True, help="JSON 文件路径（list of JudgmentRecord dicts）")
    pr.add_argument("--db", default=None, help="DuckDB 路径（默认 config.JUDGMENT_LOG_PATH）")
    pr.set_defaults(handler=_cmd_record)

    # verify
    pv = sub.add_parser("verify", help="计算事后验证结果")
    pv.add_argument("--horizon", type=int, nargs="+", default=[20, 60, 120], help="验证窗口天数")
    pv.add_argument("--db", default=None, help="DuckDB 路径")
    pv.set_defaults(handler=_cmd_verify)

    # report
    prp = sub.add_parser("report", help="生成归因 Markdown 报告")
    prp.add_argument("--start", default=None, help="起始日期")
    prp.add_argument("--end", default=None, help="结束日期")
    prp.add_argument("--output", default=None, help="输出目录（默认 TEMP_EVALUATION_DIR）")
    prp.add_argument("--db", default=None, help="DuckDB 路径")
    prp.set_defaults(handler=_cmd_report)


def _cmd_record(args: argparse.Namespace) -> int:
    """从 JSON 导入判断记录"""
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("File not found: %s", input_path)
        return 1

    with open(input_path) as f:
        data = json.load(f)

    records = [JudgmentRecord(**item) for item in data]
    with JudgmentLog(args.db) as log:
        ids = log.record(records)

    logger.info("Imported %d / %d judgments (skipped duplicates)", len(ids), len(records))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    """计算事后验证"""
    with JudgmentLog(args.db) as log:
        outcomes = log.compute_outcomes(horizon_days=args.horizon)
    logger.info("Computed outcomes for %d judgments", len(outcomes))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    """生成归因报告"""
    date_range = None
    if args.start and args.end:
        date_range = (args.start, args.end)

    output_dir = args.output
    if output_dir is None and has_run_context():
        from analysis_v2.core.config import TEMP_EVALUATION_DIR
        output_dir = str(get_run_context().output_dir(TEMP_EVALUATION_DIR))

    log = JudgmentLog(args.db)
    report_path = generate_attribution_report(
        log=log,
        date_range=date_range,
        output_dir=output_dir,
    )
    logger.info("Report generated: %s", report_path)
    print(report_path)
    return 0
