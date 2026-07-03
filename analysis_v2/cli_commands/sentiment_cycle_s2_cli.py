"""S2 封板质量因子 CLI subcommand.

Usage:
    analysis-v2 market sentiment-s2
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

SCRIPT = Path("analysis_v2/cli_commands/sentiment_debug/s2_seal_quality.py").resolve()


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "sentiment-s2",
        help="S2 封板质量因子验证：封板质量→次日溢价预测力",
        description=(
            "S2 封板质量因子验证\n\n"
            "构造封板质量评分并验证预测力：\n"
            "  公式: fd_amount/float_mv × (1 - first_minutes/240) × (1 - min(open_times,1)/3)\n\n"
            "验证维度：\n"
            "  A. 个股截面: Rank IC of 封板质量→次日溢价\n"
            "  B. 市场层面: 平均封板质量→次日溢价/涨停数\n"
            "  C. Regime条件化: 不同状态下预测力差异\n\n"
            "数据来源: data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet\n"
            "输出: data_cache/temp/reports/sentiment_s2_{timestamp}/"
        ),
    )
    p.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    if not SCRIPT.exists():
        logger.error("Script not found: %s", SCRIPT)
        return 1
    spec = importlib.util.spec_from_file_location("sentiment_s2_cli", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    sys.argv = ["prog"]
    return mod.main()
