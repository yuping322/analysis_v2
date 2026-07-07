"""Sentiment cycle real-data test CLI.

Usage:
    analysis-v2 market sentiment-real
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
import logging

logger = logging.getLogger(__name__)
SCRIPT = Path("scripts/sentiment/sentiment_cycle_real_data_final.py").resolve()


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "sentiment-real",
        help="情绪周期真实数据验证：阈值校准+IC分析+结论",
        description="用akshare涨停池数据验证情绪周期截面alpha机会。",
    )
    p.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    if not SCRIPT.exists():
        logger.error("Script not found: %s", SCRIPT)
        return 1
    spec = importlib.util.spec_from_file_location("sentiment_cycle_real_cli", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    sys.argv = ["prog"]
    return mod.main()
