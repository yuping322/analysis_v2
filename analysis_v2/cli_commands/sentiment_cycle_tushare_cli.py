"""Sentiment cycle Tushare real-data CLI subcommand.

Usage:
    analysis-v2 market sentiment-tushare
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

SCRIPT = Path("analysis_v2/cli_commands/sentiment_debug/tushare.py").resolve()


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "sentiment-tushare",
        help="情绪周期 Tushare 真实数据验证：校准+传导链+截面IC+结论",
        description=(
            "用 Tushare Pro 真实涨停池数据（594天）验证情绪周期截面alpha机会。\n\n"
            "功能：\n"
            "  1. Proxy阈值校准（9.5%/19.5% vs 真实涨停池）\n"
            "  2. S1溢价率传导链\n"
            "  3. Regime条件化截面IC\n"
            "  4. 综合结论\n\n"
            "数据来源: data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet\n"
            "输出: data_cache/temp/reports/sentiment_tushare_{timestamp}/"
        ),
    )
    p.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    if not SCRIPT.exists():
        logger.error("Script not found: %s", SCRIPT)
        return 1
    spec = importlib.util.spec_from_file_location("sentiment_cycle_tushare_cli", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    sys.argv = ["prog"]
    return mod.main()
