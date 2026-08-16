"""dim — 13 维 Alpha 维度 z-score CLI.

子命令:
  list       列出 13 个维度
  build      构建 dim_scores 缓存 (全量补算缺失日)
  scores     导出某维度某区间的 z-score CSV
  backtest   跑一个简单回测 (快速验证)
"""
from __future__ import annotations

import argparse
import sys

from analysis_v2.core.dim_score_cache import DimScoreCache, cli_build, cli_export
from analysis_v2.evaluation.statistics.scoring.dimension_mapping import get_all_dims


def register(subparsers) -> None:
    parser = subparsers.add_parser("dim", help="13 维 Alpha 维度 z-score 管理")
    sub = parser.add_subparsers(dest="dim_cmd", required=True)

    # dim list
    p_list = sub.add_parser("list", help="列出 13 个维度")
    p_list.set_defaults(handler=cmd_list)

    # dim build
    p_build = sub.add_parser("build", help="全量构建 dim_scores 缓存")
    p_build.add_argument("--start", default=None, help="起始日期 (YYYY-MM-DD)")
    p_build.add_argument("--end", default=None, help="结束日期 (YYYY-MM-DD)")
    p_build.set_defaults(handler=cmd_build)

    # dim scores
    p_scores = sub.add_parser("scores", help="导出某维度的 z-score 时序")
    p_scores.add_argument("--dim", required=True, help="维度名 (支持模糊匹配)")
    p_scores.add_argument("--start", default="2017-01-01", help="起始日期")
    p_scores.add_argument("--end", default="2026-07-07", help="结束日期")
    p_scores.add_argument("--output", "-o", default=None, help="输出 CSV 路径")
    p_scores.set_defaults(handler=cmd_scores)


def cmd_list(args: argparse.Namespace) -> None:
    dims = get_all_dims()
    print(f"13 个维度 ({len(dims)}):")
    for d in dims:
        print(f"  - {d}")


def cmd_build(args: argparse.Namespace) -> None:
    print("构建 dim_scores 缓存...")
    n = cli_build(start=args.start, end=args.end)
    print(f"完成: 新建 {n} 天缓存")


def cmd_scores(args: argparse.Namespace) -> None:
    cli_export(args.dim, args.start, args.end, output=args.output)
