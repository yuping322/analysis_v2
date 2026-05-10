from __future__ import annotations

#!/usr/bin/env python3
"""
analysis_v2 CLI - Main entry point

7 domains organized by 4-layer architecture:

  data      Layer 0 · 数据管理
    analysis-v2 data meta list-sources
    analysis-v2 data meta list-providers
    analysis-v2 data fetch --type daily --symbols 000001.SZ
    analysis-v2 data fetch --type daily --symbols 000001.SZ --test
    analysis-v2 data qa quality
    analysis-v2 data qa validate
    analysis-v2 data qa compare
    analysis-v2 data qa spot-check
    analysis-v2 data qa scan

  factor    Layer 1 · 因子计算与评估
    analysis-v2 factor compute run --date ...
    analysis-v2 factor eval ic --quick
    analysis-v2 factor compute expr compile "SMA(CLOSE,5)"
    analysis-v2 factor list

  signal    Layer 2 · 信号检测
    analysis-v2 signal list
    analysis-v2 signal detect --name golden_cross --symbol 000001.SZ

  backtest  Layer 2 · 回测+组合+风控
    analysis-v2 backtest run --factor ma_5
    analysis-v2 backtest optimize --method risk_parity
    analysis-v2 backtest risk drawdown

  timing    Layer 2 · 择时引擎
    analysis-v2 timing scan --scan-type pre_market
    analysis-v2 timing live
    analysis-v2 timing calibrate

  research  Layer 3 · 研究挖掘
    analysis-v2 research weekly
    analysis-v2 research mine --generations 50
    analysis-v2 research tear-sheet --factor rsi_14

  viz       Layer 3 · 可视化
    analysis-v2 viz chart equity-curve --input result.csv

"""

import argparse
import logging
import sys

from .cli_commands import DOMAINS
from .core.logging_config import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="analysis-v2",
        description="量化分析与因子研究命令行工具 | 4层架构: data→factor→signal→backtest/timing→research→viz",
    )
    parser.add_argument("--log-dir", type=str, default=None,
                        help="per-run 日志目录路径（默认不写文件）")
    parser.add_argument("--verbose", action="store_true",
                        help="DEBUG 级别日志")
    sub = parser.add_subparsers(dest="domain", required=True)

    for mod in DOMAINS:
        mod.register(sub)

    args = parser.parse_args()

    level = "DEBUG" if args.verbose else "INFO"
    setup_logging(log_dir=args.log_dir, level=level)

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1

    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
