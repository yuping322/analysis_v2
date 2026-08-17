"""Research domain — factor research and HTML reporting.

Alias for eval subcommands that are research-oriented.
Matches the same handlers registered in eval_cmds but under 'research' subcommand.
"""

from __future__ import annotations

import argparse
import logging

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    from .research import (
        _cmd_dedup,
        _cmd_factor_pipeline,
        _cmd_html_report,
        _cmd_report_tear_sheet,
    )

    p = subparsers.add_parser(
        "research", help="因子研究：交互式 HTML 报告 / Tear Sheet / 去重"
    )
    sub = p.add_subparsers(dest="action", required=True)

    # ── html-report (交互式 HTML 因子报告) ──
    phr = sub.add_parser(
        "html-report", help="生成交互式 HTML 因子报告（Plotly），支持文件/缓存两种模式"
    )
    phr.add_argument(
        "--factor",
        type=str,
        default=None,
        help="因子名（从缓存加载，如 log_return_1, bbic, amount_ratio）",
    )
    phr.add_argument(
        "--factor-file",
        type=str,
        help="因子数据文件路径（CSV/Parquet），替代 --factor 缓存加载",
    )
    phr.add_argument(
        "--price-file",
        type=str,
        help="价格数据文件路径（CSV/Parquet），配合 --factor-file 使用",
    )
    phr.add_argument("--start", type=str, default=None, help="开始日期")
    phr.add_argument("--end", type=str, default=None, help="结束日期")
    phr.add_argument(
        "--syms", type=int, default=300, help="抽样股票数，仅缓存模式生效（默认 300）"
    )
    phr.add_argument(
        "--no-backtest", action="store_true", help="跳过回测（仅 IC + Gate 评估）"
    )
    phr.add_argument("--output", type=str, help="输出 HTML 路径")
    phr.set_defaults(handler=_cmd_html_report)

    # ── tear-sheet (from research) ──
    pts = sub.add_parser("tear-sheet", help="生成因子 Tear Sheet")
    pts.add_argument("--factor", type=str, required=True)
    pts.add_argument("--start", type=str)
    pts.add_argument("--end", type=str)
    pts.add_argument("--output", type=str)
    pts.set_defaults(handler=_cmd_report_tear_sheet)

    # ── dedup (from research) ──
    pd2 = sub.add_parser("dedup", help="因子去重 (IC相关性)")
    pd2.add_argument(
        "--threshold", type=float, default=0.7, help="相关性阈值 (默认0.7)"
    )
    pd2.add_argument("--date", type=str, help="去重参考日期")
    pd2.add_argument(
        "--factors",
        type=str,
        required=True,
        help="逗号分隔因子名，对指定因子做 IC 去重",
    )
    pd2.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pd2.add_argument("--background", action="store_true", help="作为后台任务提交")
    pd2.add_argument("--timeout", type=int, default=7200, help="后台任务超时秒数")
    pd2.set_defaults(handler=_cmd_dedup)

    # ── pipeline (因子 生成→评测→合成 一条链，CLAUDE.md 速查表步骤 1-5) ──
    ppl = sub.add_parser(
        "pipeline",
        help="因子流水线：IC初筛→逐年稳定→WFO→单因子回测→冗余度→组合对比，输出一页报告",
    )
    ppl.add_argument(
        "--factor",
        type=str,
        required=True,
        help="因子名（缓存中已有，或配合 --formula 的新名字）",
    )
    ppl.add_argument(
        "--formula",
        type=str,
        default=None,
        help="表达式公式（提供则先计算并缓存 = 生成阶段）",
    )
    ppl.add_argument("--start", type=str, required=True, help="开始日期 YYYY-MM-DD")
    ppl.add_argument("--end", type=str, required=True, help="结束日期 YYYY-MM-DD")
    ppl.add_argument(
        "--baseline",
        type=str,
        default="P6_SecondSalaryV1",
        help="基准策略名（ALL_STRATEGIES 注册名，默认 P6）",
    )
    ppl.add_argument(
        "--no-baseline",
        action="store_true",
        help="跳过冗余度/组合对比，只跑评测（步骤 1-4）",
    )
    ppl.add_argument(
        "--thresholds",
        type=str,
        default=None,
        help="阈值覆盖 JSON，如 '{\"ic_min\": 0.02}'",
    )
    ppl.add_argument(
        "--no-save",
        action="store_true",
        help="不写报告文件（默认写入 temp/evaluation/）",
    )
    ppl.add_argument("--json", action="store_true", help="输出 JSON 格式")
    ppl.set_defaults(handler=_cmd_factor_pipeline)
