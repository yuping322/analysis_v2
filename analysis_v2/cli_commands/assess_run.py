"""Top-level `assess-run` CLI — 市场评估（4d/8d/15d 预设）

包装 `market assess-run` 的子命令逻辑，使其可直达 `analysis-v2 assess-run`。

用法:
    analysis-v2 assess-run --preset 4d --start 2026-06-01 --end 2026-07-03
    analysis-v2 assess-run --preset 8d --avail
    analysis-v2 assess-run --preset 15d
"""

from __future__ import annotations

import argparse
import logging

logger = logging.getLogger(__name__)


def register(subparsers) -> None:
    # (no subparsers to register from market_run_all — _run() delegates directly)

    parser: argparse.ArgumentParser = subparsers.add_parser(
        "assess-run", help="市场评估（4d/8d/15d 预设）：四个维度收益 + 可用性检查"
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="4d",
        choices=["4d", "8d", "15d", "18d", "all", "active"],
        help="预设维度集: 4d/8d/15d/18d/all/active (默认: 4d)",
    )
    parser.add_argument("--start", type=str, default=None, help="起始日期")
    parser.add_argument("--end", type=str, default=None, help="结束日期")
    parser.add_argument(
        "--mode",
        type=str,
        default="assess",
        choices=["assess", "avail"],
        help="运行模式: assess（完整评估）或 avail（仅因子可用性）",
    )
    parser.add_argument(
        "--avail",
        action="store_true",
        help="快捷方式：只输出因子可用性 (同 --mode avail)",
    )
    parser.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    from .market_run_all import run

    return run(args)
