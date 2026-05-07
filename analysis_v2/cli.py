#!/usr/bin/env python3
"""
analysis_v2 CLI - Main entry point

7 domains organized by 4-layer architecture:

  data      Layer 0 · 数据管理
    analysis-v2 data fetch --type daily --symbols 000001.SZ
    analysis-v2 data list-sources

  factor    Layer 1 · 因子计算与评估
    analysis-v2 factor compute --date ...
    analysis-v2 factor evaluate --quick
    analysis-v2 factor expr compile "SMA(CLOSE,5)"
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

Backward compatibility (deprecated):
    analysis-v2 select ...  →  use factor/backtest instead
    analysis-v2 time ...    →  use signal/timing instead
"""

import argparse
import logging
import sys

from .core.config import LOG_FORMAT, LOG_LEVEL
from .cli_commands import DOMAINS


def _register_compat(subparsers: argparse._SubParsersAction) -> None:
    """Register backward-compatible aliases for old 'select' and 'time' domains."""
    import warnings

    # Alias: select -> factor + backtest
    p = subparsers.add_parser("select", help="[已废弃] 请使用 'factor' 或 'backtest'")
    p.add_argument("action", nargs="*")
    p.set_defaults(handler=lambda args: _compat_select(args))

    # Alias: time -> signal + timing
    p2 = subparsers.add_parser("time", help="[已废弃] 请使用 'signal' 或 'timing'")
    p2.add_argument("action", nargs="*")
    p2.set_defaults(handler=lambda args: _compat_time(args))

    # Also directly register old subcommand names
    p3 = subparsers.add_parser("pool", help="[已废弃] 请使用 'factor pool'")
    p3.set_defaults(handler=lambda args: _compat_redirect(args, "factor", "pool"))
    p5 = subparsers.add_parser("mine", help="[已废弃] 请使用 'research mine'")
    p5.set_defaults(handler=lambda args: _compat_redirect(args, "research", "mine"))


def _compat_select(args: argparse.Namespace) -> int:
    print("[WARNING] 'select' 已废弃，请使用 'factor' 或 'backtest'", file=sys.stderr)
    return 1


def _compat_time(args: argparse.Namespace) -> int:
    print("[WARNING] 'time' 已废弃，请使用 'signal' 或 'timing'", file=sys.stderr)
    return 1


def _compat_redirect(args: argparse.Namespace, domain: str, subcommand: str) -> int:
    print(f"[WARNING] 请使用 'analysis-v2 {domain} {subcommand}' 替代", file=sys.stderr)
    return 1


def main() -> int:
    logging.basicConfig(
        level=logging.DEBUG if LOG_LEVEL == "DEBUG" else logging.INFO,
        format=LOG_FORMAT,
    )

    parser = argparse.ArgumentParser(
        prog="analysis-v2",
        description="量化分析与因子研究命令行工具 | 4层架构: data→factor→signal→backtest/timing→research→viz",
    )
    sub = parser.add_subparsers(dest="domain", required=True)

    for mod in DOMAINS:
        mod.register(sub)

    _register_compat(sub)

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
