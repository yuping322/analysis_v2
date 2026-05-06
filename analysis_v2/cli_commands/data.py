"""Data domain — data source listing, provider listing, data fetching."""

import argparse
import json
import logging
from pathlib import Path

from ._utils import _print_table

logger = logging.getLogger(__name__)


def _cmd_list_sources(args: argparse.Namespace) -> int:
    from analysis_v2.data import list_providers
    from analysis_v2.data.provider_registry import discover_categories

    providers = list_providers()
    categories = set()
    for p in providers:
        try:
            cats = discover_categories(p)
            if cats:
                categories.update(cats)
        except Exception:
            pass

    if args.json:
        out = {
            "providers": providers,
            "available_categories": sorted(categories) if categories else [],
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(f"\nAvailable data sources ({len(providers)}):")
        for p in providers:
            print(f"  - {p}")
        if categories:
            print(f"\nAvailable categories:")
            for c in sorted(categories):
                print(f"  - {c}")
    return 0


def _cmd_list_providers(args: argparse.Namespace) -> int:
    from analysis_v2.data import list_providers
    from analysis_v2.data.provider_registry import discover_methods

    providers = list_providers()
    if args.json:
        out = {}
        for p in providers:
            methods = discover_methods(p)
            out[p] = methods
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        for p in providers:
            print(f"\n{p}:")
            methods = discover_methods(p)
            for m in (methods or [])[:10]:
                print(f"  - {m}")
            if methods and len(methods) > 10:
                print(f"  ... and {len(methods) - 10} more")
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    from analysis_v2.data import _ensure_initialized

    _ensure_initialized()

    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    if args.source and args.source != "auto":
        from analysis_v2.data.abstract_data_source import DataSourceContext
        from analysis_v2.data.provider_registry import auto_build_priority

        sources = auto_build_priority()
        matched = [s for s in sources if s.__class__.__name__.lower().startswith(args.source.lower())]
        if matched:
            DataSourceContext.set_data_source(matched[0])
            logger.info("Set data source to %s", type(matched[0]).__name__)

    dtype = args.type
    symbol = symbols[0] if symbols else None

    try:
        from analysis_v2.data import get_stock_daily, get_valuation, get_financial
        from analysis_v2.data import get_index_daily, get_money_flow

        fetch_map = {
            "daily": lambda: get_stock_daily(symbol, start_date=args.start, end_date=args.end),
            "valuation": lambda: get_valuation(symbol, start_date=args.start, end_date=args.end),
            "financial": lambda: get_financial(symbol, start_date=args.start, end_date=args.end),
            "index": lambda: get_index_daily(symbol, start_date=args.start, end_date=args.end),
            "moneyflow": lambda: get_money_flow(symbol, start_date=args.start, end_date=args.end),
        }
        fetcher = fetch_map.get(dtype)
        if fetcher is None:
            print(f"Error: Unknown data type '{dtype}'")
            return 1

        import pandas as pd
        result = fetcher()

        if result is None or (isinstance(result, pd.DataFrame) and result.empty):
            print(f"No data returned for {symbol} type={dtype}")
            return 0

        if args.json:
            df = result if isinstance(result, pd.DataFrame) else pd.DataFrame(result)
            print(df.to_json(orient="records", indent=2, date_format="iso"))
        else:
            from ._utils import _to_human
            _to_human(result, f"Data: {dtype} @ {symbol}")
        return 0

    except Exception as e:
        logger.error("Data fetch failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


# ═══ Data Quality (P1) ═══════════════════════════════════════

def _cmd_quality(args: argparse.Namespace) -> int:
    """Five-dimension data quality scorecard."""
    import sys, os
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from scripts.data_quality_score import main as run_quality
    run_quality()
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    """Scheduled data quality validation."""
    import os
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from scripts.run_validation import main as run_val
    run_val()
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Multi-source cross-comparison."""
    import sys, os
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from scripts.compare_data_sources import main as run_compare
    run_compare()
    return 0


def _cmd_test(args: argparse.Namespace) -> int:
    """Test all data source adaptors across all interfaces."""
    import sys, os
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from scripts.test_all_data_sources import main as run_test
    run_test()
    return 0


def _cmd_spot_check(args: argparse.Namespace) -> int:
    """Random spot-check of data quality."""
    import sys, os
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from scripts.spot_check import main as run_spot
    run_spot()
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("data", help="数据相关：列出数据源/获取数据/质量评估/跨源对比")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    pl = sub.add_parser("list-sources", help="列出可用数据源")
    pl.set_defaults(handler=_cmd_list_sources)

    pp = sub.add_parser("list-providers", help="列出各数据源提供的方法")
    pp.set_defaults(handler=_cmd_list_providers)

    pf = sub.add_parser("fetch", help="获取数据")
    pf.add_argument("--type", type=str, required=True,
                    choices=["daily", "valuation", "financial", "index", "moneyflow"],
                    help="数据类型")
    pf.add_argument("--symbols", type=str, required=True, help="股票代码，逗号分隔")
    pf.add_argument("--source", type=str, default="auto", help="数据源名称")
    pf.add_argument("--start", type=str, help="起始日期")
    pf.add_argument("--end", type=str, help="截止日期")
    pf.set_defaults(handler=_cmd_fetch)

    # P1: quality
    pq = sub.add_parser("quality", help="五维数据质量评分卡")
    pq.set_defaults(handler=_cmd_quality)

    # P1: validate
    pv = sub.add_parser("validate", help="数据质量定时校验")
    pv.set_defaults(handler=_cmd_validate)

    # P1: compare
    pc = sub.add_parser("compare", help="多源交叉对比")
    pc.set_defaults(handler=_cmd_compare)

    # P1: test
    pt = sub.add_parser("test", help="全适配器健康检测")
    pt.set_defaults(handler=_cmd_test)

    # extra: spot-check
    ps = sub.add_parser("spot-check", help="随机数据抽查")
    ps.set_defaults(handler=_cmd_spot_check)
