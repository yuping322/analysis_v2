"""Pool subcommand — list stock codes for a named pool."""

from __future__ import annotations

import argparse
import logging
from datetime import date

logger = logging.getLogger(__name__)


def _cmd_list(args: argparse.Namespace) -> int:
    from analysis_v2.core.symbols import get_known_pools, get_stock_pool

    pool = args.pool.upper()
    if pool not in get_known_pools():
        known = ", ".join(get_known_pools())
        print(f"Unknown pool '{args.pool}'. Known pools: {known}")
        return 1

    date_str = args.date or date.today().isoformat()
    symbols = get_stock_pool(pool, date=date_str)
    for s in symbols:
        print(s)
    logger.info("Pool '%s' on %s: %d symbols", pool, date_str, len(symbols))
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser("pool", help="查看股票池：按名称列出成分股代码")
    p.add_argument("pool", type=str, help="股票池名称（如 HS300, ZZ500, SMALL 等）")
    p.add_argument("--date", type=str, default=None, help="日期 YYYY-MM-DD（默认今天）")
    p.set_defaults(handler=_cmd_list)
