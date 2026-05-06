#!/usr/bin/env python3
"""
analysis_v2 CLI - Main entry point

5 domains organized by research chain:

  select    因子选股 (因子池/回测/组合/风控/评估)
    analysis-v2 select pool                  # 因子池: 向量化90+因子+IC排名
    analysis-v2 select composite             # 因子组合: 聚类去重+枚举寻优
    analysis-v2 select recompute             # 增量补算缺失因子列
    analysis-v2 select list                  # 列出所有因子
    analysis-v2 select compute --date ...    # 离线批量算因子
    analysis-v2 select evaluate --quick      # 因子评估
    analysis-v2 select expr compile "SMA(CLOSE,5)"  # 公式编译
    analysis-v2 select backtest --factor ma_5   # 单因子回测
    analysis-v2 select optimize --method risk_parity   # 组合优化
    analysis-v2 select risk drawdown         # 风控分析
    analysis-v2 select strategy --list       # 策略管理

  time      信号择时 (信号检测/扫描/实盘/回放)
    analysis-v2 time signal list             # 列出信号
    analysis-v2 time scan --scan-type pre_market  # 单次扫描
    analysis-v2 time live                    # 持续扫描

  research  研究挖掘 (周度管道/GA挖掘/报告)
    analysis-v2 research weekly              # 周度因子研究
    analysis-v2 research mine --generations 50  # GA因子挖掘
    analysis-v2 research tear-sheet --factor rsi_14  # Tear Sheet
    analysis-v2 research report --input result.json  # 回测报告

  data      数据管理
    analysis-v2 data list-sources
    analysis-v2 data fetch --type daily --symbols 000001.SZ

  viz       可视化 (图表)
    analysis-v2 viz chart equity-curve --input result.csv

Shortcut:
    python -m analysis_v2.timing_engine  →  runs 'time' subcommands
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
