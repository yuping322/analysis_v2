"""Sentiment cycle (情绪周期) CLI subcommand.

Usage:
    analysis-v2 market sentiment --synthetic
    analysis-v2 market sentiment  # real data
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import logging

logger = logging.getLogger(__name__)

SCRIPT = Path("scripts/sentiment/sentiment_cycle_cross_sectional.py").resolve()


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "sentiment",
        help="情绪周期截面验证实验：regime-conditioned 因子IC分析",
        description=(
            "情绪周期截面验证实验\n\n"
            "验证核心假设：\n"
            "  H1: 不同情绪状态下，因子截面IC方向/强度有显著差异\n"
            "  H2: 按regime条件化的选股模型优于无条件选股模型\n"
            "  H3: 特定因子在特定regime下有突出的选股能力\n\n"
            "数据来源: stock_daily parquet 缓存 (2013-2026)\n"
            "输出: data_cache/temp/research/sentiment_cross_sectional_{timestamp}/"
        ),
    )
    p.add_argument(
        "--synthetic", action="store_true",
        help="使用合成数据（无需数据缓存，测试用）",
    )
    p.add_argument(
        "--no-event-study", action="store_true",
        help="跳过事件研究分析（更快）",
    )
    p.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    """Import and call the sentiment cycle script's main()."""
    if not SCRIPT.exists():
        logger.error("Sentiment cycle script not found: %s", SCRIPT)
        return 1

    spec = importlib.util.spec_from_file_location("sentiment_cycle_cli", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    # Forward CLI args
    cli_args = ["prog"]
    if args.synthetic:
        cli_args.append("--synthetic")
    if getattr(args, "no_event_study", False):
        cli_args.append("--no-event-study")

    sys.argv = cli_args
    return mod.main()
