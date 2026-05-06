#!/usr/bin/env python3
"""
analysis_v2 CLI - Main entry point

Usage:
    # 因子域
    analysis-v2 factor list
    analysis-v2 factor cache --status
    analysis-v2 factor api --symbols 000001.SZ --factors ma_5,rsi_14
    analysis-v2 factor series --name ma_5 --symbol 000001.SZ
    analysis-v2 factor compute --date 2026-05-06
    analysis-v2 factor evaluate --quick
    analysis-v2 factor expr compile "MA(CLOSE,5)"
    analysis-v2 factor validate

    # 信号域
    analysis-v2 signal list
    analysis-v2 signal detect --name MACrossSignal --symbol 000001.SZ
    analysis-v2 signal scan --symbol 000001.SZ

    # 回测域
    analysis-v2 backtest single --factor ma_5 --symbols 000001.SZ
    analysis-v2 backtest batch --factors ma_5,rsi_14
    analysis-v2 backtest compare --factor1 ma_5 --factor2 rsi_14
    analysis-v2 backtest walk-forward --factor ma_5

    # 挖掘域
    analysis-v2 mining run --population 200 --generations 50
    analysis-v2 mining champions --top 20

    # 组合域
    analysis-v2 portfolio optimize --returns returns.csv
    analysis-v2 portfolio analyze --holdings holdings.csv
    analysis-v2 portfolio risk drawdown --returns returns.csv
    analysis-v2 portfolio strategy --list

    # 数据域
    analysis-v2 data list-sources
    analysis-v2 data fetch --type daily --symbols 000001.SZ

    # 可视化域
    analysis-v2 viz tear-sheet --factor rsi_14
    analysis-v2 viz chart equity-curve --input result.csv
    analysis-v2 viz report --input result.json

    # timing_engine (独立入口)
    python -m analysis_v2.timing_engine --mode once --scan-type pre_market
"""

import argparse
import logging
import sys

from .core.config import LOG_FORMAT, LOG_LEVEL
from .cli_commands import DOMAINS


def main() -> int:
    logging.basicConfig(
        level=logging.DEBUG if LOG_LEVEL == "DEBUG" else logging.INFO,
        format=LOG_FORMAT,
    )

    parser = argparse.ArgumentParser(
        prog="analysis-v2",
        description="量化分析与因子研究命令行工具",
    )
    sub = parser.add_subparsers(dest="domain", required=True)

    for mod in DOMAINS:
        mod.register(sub)

    args = parser.parse_args()
    if getattr(args, "verbose", False):
        logging.getLogger().setLevel(logging.DEBUG)

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1

    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
