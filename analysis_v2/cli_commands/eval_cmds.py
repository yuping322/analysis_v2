"""Eval domain — factor evaluation, certification, audit, tear-sheets, dedup.

Aggregates commands from:
  - factor/_eval_cmds.py (_cmd_eval)
  - factor/_report_cmds.py (report)
  - research.py (tear-sheet, dedup)
  - evaluation.py (certify, submit, ledger, batches, scan, baseline)
"""

from __future__ import annotations

import argparse
import logging

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    from .research import _cmd_html_report, _cmd_report_tear_sheet, _cmd_dedup
    from .factor._eval_cmds import _cmd_eval, register_eval_by_index
    from .factor._report_cmds import register as _register_report
    from .evaluation import register as _register_evaluation

    p = subparsers.add_parser("eval", help="因子评估：IC/IR / 报告 / Tear Sheet / 认证 / 去重")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    # ── run (was factor eval) ──
    prun = sub.add_parser("run", help="因子全面评估：校验 + IC + 多空收益 + 稳定性 + 商业对比 + 相关性")
    prun.add_argument("--date", type=str, default=None, help="评估日期 YYYY-MM-DD")
    prun.add_argument("--start", type=str, default=None, help="日期范围起始")
    prun.add_argument("--end", type=str, default=None, help="日期范围结束")
    prun.add_argument("--full", action="store_true", help="完整评估")
    prun.add_argument("--stability", action="store_true", help="多年滚动IC_IR稳定性分析")
    prun.add_argument("--compare", action="store_true", help="商业数据对比")
    prun.add_argument("--correlation", action="store_true", help="因子间相关性分析")
    prun.add_argument("--skip-returns", action="store_true", help="跳过多空收益分析")
    prun.add_argument("--expr-file", type=str, default=None, help="表达式文件路径")
    prun.add_argument("--expr", type=str, default=None, help="逗号分隔的表达式列表")
    prun.add_argument("--quick", action="store_true", help="快速评估模式")
    prun.add_argument("--factor-dir", type=str, default=None, help="因子数据目录")
    prun.add_argument("--factor", "--factors", dest="factors", type=str, help="因子名或逗号分隔因子名")
    prun.add_argument("--periods", type=str, default="1,5,10,20", help="远期收益周期")
    prun.add_argument("--workers", type=int, default=4, help="并行 worker 数")
    prun.add_argument("--chunk-days", type=int, default=0, help="按日期分块评估")
    prun.add_argument("--tolerance", type=float, default=0.01, help="商业数据比对容差")
    prun.add_argument("--output", type=str, help="输出目录")
    prun.add_argument("--background", action="store_true", help="作为后台任务提交")
    prun.add_argument("--timeout", type=int, default=7200, help="后台任务超时秒数")
    prun.set_defaults(handler=_cmd_eval)

    # ── by-index ──
    register_eval_by_index(sub)

    _register_report(sub)

    # ── html-report (交互式 HTML 因子报告) ──
    phr = sub.add_parser("html-report", help="生成交互式 HTML 因子报告（Plotly），支持文件/缓存两种模式")
    phr.add_argument("--factor", type=str, default=None, help="因子名（从缓存加载，如 log_return_1, bbic, amount_ratio）")
    phr.add_argument("--factor-file", type=str, help="因子数据文件路径（CSV/Parquet），替代 --factor 缓存加载")
    phr.add_argument("--price-file", type=str, help="价格数据文件路径（CSV/Parquet），配合 --factor-file 使用")
    phr.add_argument("--start", type=str, default=None, help="开始日期")
    phr.add_argument("--end", type=str, default=None, help="结束日期")
    phr.add_argument("--syms", type=int, default=300, help="抽样股票数，仅缓存模式生效（默认 300）")
    phr.add_argument("--no-backtest", action="store_true", help="跳过回测（仅 IC + Gate 评估）")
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
    pd2.add_argument("--threshold", type=float, default=0.7, help="相关性阈值 (默认0.7)")
    pd2.add_argument("--date", type=str, help="去重参考日期")
    pd2.add_argument("--factors", type=str, required=True, help="逗号分隔因子名，对指定因子做 IC 去重")
    pd2.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pd2.add_argument("--background", action="store_true", help="作为后台任务提交")
    pd2.add_argument("--timeout", type=int, default=7200, help="后台任务超时秒数")
    pd2.set_defaults(handler=_cmd_dedup)

    # ── weekly (moved from mine domain — evaluation-orbit code) ──
    from analysis_v2.core.config import DEFAULT_POOL_START, DEFAULT_POOL_END
    from .research import _cmd_weekly

    pw = sub.add_parser("weekly", help="周度因子研究管道")
    pw.add_argument("--cache-dir", default="data_cache")
    pw.add_argument("--start", default=DEFAULT_POOL_START)
    pw.add_argument("--end", default=DEFAULT_POOL_END)
    pw.add_argument("--background", action="store_true", help="作为后台任务提交")
    pw.add_argument("--timeout", type=int, default=7200)
    pw.set_defaults(handler=_cmd_weekly)

    # ── discover-groups (moved from mine domain — evaluation-orbit code) ──
    from ._discover_groups import _cmd_discover_groups

    pdg = sub.add_parser(
        "discover-groups",
        help="因子组发现6阶段管道: 类别发现→组内去重→组内合成→跨类去重→IC评估→回测",
    )
    pdg.add_argument("--start", default=DEFAULT_POOL_START, help="起始日期 YYYY-MM-DD")
    pdg.add_argument("--end", default=DEFAULT_POOL_END, help="结束日期 YYYY-MM-DD")
    pdg.add_argument(
        "--intra-threshold",
        type=float,
        default=0.7,
        help="组内去重相关性阈值 (默认 0.7)",
    )
    pdg.add_argument(
        "--cross-thresholds",
        type=str,
        default="0.65,0.7,0.75",
        help="跨类去重阈值列表 (逗号分隔, 默认 0.65,0.7,0.75)",
    )
    pdg.add_argument(
        "--categories",
        type=str,
        default=None,
        help="可选分类过滤 (逗号分隔, 如 momentum,volatility)",
    )
    pdg.add_argument(
        "--run-all",
        action="store_true",
        help="运行全部 6 阶段 (默认只跑前 4 阶段)",
    )
    pdg.add_argument(
        "--max-factors",
        type=int,
        default=10,
        help="每类别最多加载因子数 (默认 10)",
    )
    pdg.add_argument(
        "--min-dates",
        type=int,
        default=20,
        help="因子最小覆盖天数 (默认 20)",
    )
    pdg.add_argument(
        "--min-stocks",
        type=int,
        default=100,
        help="截面最少股票数 (默认 100)",
    )
    pdg.add_argument("--factor-dir", type=str, default=None, help="因子目录 (默认 data_cache/factors)")
    pdg.add_argument(
        "--market-dir",
        type=str,
        default=None,
        help="行情目录 (默认 data_cache/market_data/daily/stock_daily)",
    )
    pdg.add_argument("--output", type=str, default=None, help="输出目录 (默认 <TEMP_EVALUATION_DIR>/<run_id>)")
    pdg.add_argument("--json", action="store_true", help="输出 JSON 到 stdout")
    pdg.set_defaults(handler=_cmd_discover_groups)

    _register_evaluation(sub)

    # ── eval comprehensive (direct, not under evaluation/) ──
    from .evaluation import _cmd_comprehensive as _cmd_comprehensive_

    pec = sub.add_parser(
        "comprehensive",
        help="全面因子评估（IC/分组收益/IC衰减），替代 comprehensive_factor_eval_v1..v7",
    )
    pec.add_argument("--factor", "-f", type=str, required=True, help="因子名")
    pec.add_argument("--start", type=str, required=True, help="起始日期 YYYY-MM-DD")
    pec.add_argument("--end", type=str, required=True, help="终止日期 YYYY-MM-DD")
    pec.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["ic", "group", "decay", "all"],
        help="评估模式（默认 all）",
    )
    pec.add_argument("--n-groups", type=int, default=5, help="分组收益组数（默认 5）")
    pec.add_argument("--max-lag", type=int, default=20, help="IC 衰减最大 lag（默认 20）")
    pec.add_argument("--output", type=str, default="", help="输出目录（默认 TEMP_EVALUATION_DIR）")
    pec.set_defaults(handler=_cmd_comprehensive_)
