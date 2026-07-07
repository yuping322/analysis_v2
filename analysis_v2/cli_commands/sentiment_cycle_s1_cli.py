"""Sentiment cycle S1 — 溢价率动量传导 CLI wrapper.

Usage:
    analysis-v2 market sentiment-s1
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
import logging

logger = logging.getLogger(__name__)
SCRIPT = Path("scripts/sentiment/sentiment_cycle_s1.py").resolve()


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "sentiment-s1",
        help="情绪周期S1溢价率动量传导验证：溢价率→涨停家数预测力",
        description=(
            "情绪周期S1实验\n\n"
            "检验溢价率传导链：\n"
            "  H1: 今日溢价率 → 明日涨停家数（相关性）\n"
            "  H2: 溢价率加速度 → 明日溢价率\n"
            "  H3: 情绪周期分类（冰点/回暖/发酵/高潮/退潮）\n\n"
            "数据来源: stock_daily parquet 缓存 (2026年)\n"
            "输出: data_cache/temp/research/s1_premium_cycle/"
        ),
    )
    p.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    if not SCRIPT.exists():
        logger.error("S1 script not found: %s", SCRIPT)
        return 1
    spec = importlib.util.spec_from_file_location("sentiment_cycle_s1_cli", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    sys.argv = ["prog"]
    return mod.main()
