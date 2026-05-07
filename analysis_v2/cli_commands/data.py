"""Data domain — data source listing, provider listing, data fetching."""

import argparse
import json
import logging

from ._utils import _print_table

logger = logging.getLogger(__name__)


def _cmd_list_sources(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.data import _ensure_initialized, list_providers
        from analysis_v2.data.provider_registry import discover_categories

        _ensure_initialized()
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
    except ImportError as e:
        print(f"Error: data module not available: {e}")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


def _cmd_list_providers(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.data import _ensure_initialized, list_providers
        from analysis_v2.data.provider_registry import discover_methods

        _ensure_initialized()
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
    except ImportError as e:
        print(f"Error: data module not available: {e}")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


def _cmd_fetch(args: argparse.Namespace) -> int:
    try:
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

    except ImportError as e:
        logger.error("Data fetch failed - import error: %s", e)
        print(f"Error: required module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Data fetch failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


# ═══ Data Quality (P1) ═══════════════════════════════════════

def _cmd_quality(args: argparse.Namespace) -> int:
    """Five-dimension data quality scorecard."""
    try:
        from analysis_v2.data_quality.score import generate_quality_report
        report = generate_quality_report(
            samples=getattr(args, 'samples', 10),
            output_dir=getattr(args, 'output_dir', "output"),
            no_cache=getattr(args, 'no_cache', False),
        )
        print(report)
        return 0
    except ImportError:
        print("Error: data_quality module not available. Install with: pip install analysis-v2[quality]")
        return 1
    except Exception as e:
        print(f"Quality check failed: {e}")
        return 1


def _cmd_validate(args: argparse.Namespace) -> int:
    """Scheduled data quality validation."""
    try:
        from analysis_v2.data_quality.validation import run_validation
        result = run_validation(
            mode=getattr(args, 'mode', "daily"),
            output_dir=getattr(args, 'output_dir', "output/validation"),
            no_cache=getattr(args, 'no_cache', False),
        )
        print(f"Validation done: {result}")
        return 0
    except ImportError:
        print("Error: data_quality module not available")
        return 1
    except Exception as e:
        print(f"Validation failed: {e}")
        return 1


def _cmd_compare(args: argparse.Namespace) -> int:
    """Multi-source cross-comparison."""
    try:
        from analysis_v2.data_quality.compare import compare_sources
        summaries = compare_sources(
            method=getattr(args, 'method', "stock_daily"),
            symbol=getattr(args, 'symbol', "000001.SZ"),
            sources=getattr(args, 'sources', ""),
            start_date=getattr(args, 'start_date', ""),
            end_date=getattr(args, 'end_date', ""),
            count=getattr(args, 'count', None),
            adjust=getattr(args, 'adjust', "qfq"),
            output_dir=getattr(args, 'output_dir', "output"),
        )
        print(f"Compare done: {len(summaries)} symbols checked")
        return 0
    except ImportError:
        print("Error: data_quality module not available")
        return 1
    except Exception as e:
        print(f"Compare failed: {e}")
        return 1


def _cmd_test(args: argparse.Namespace) -> int:
    """Test all data source adaptors across all interfaces."""
    try:
        from analysis_v2.data_quality.test_sources import test_all_sources
        result = test_all_sources()
        print(f"Test done: {result}")
        return 0
    except ImportError:
        print("Error: data_quality module not available")
        return 1
    except Exception as e:
        print(f"Test failed: {e}")
        return 1


def _cmd_spot_check(args: argparse.Namespace) -> int:
    """Random spot-check of data quality."""
    try:
        from analysis_v2.data_quality.spot_check import run_spot_check
        report = run_spot_check(
            mode=getattr(args, 'mode', "quick"),
            date=getattr(args, 'date', None),
            samples=getattr(args, 'samples', 10),
            sources=getattr(args, 'sources', None),
            output_dir=getattr(args, 'output_dir', "output"),
        )
        print(report)
        return 0
    except ImportError:
        print("Error: data_quality module not available")
        return 1
    except Exception as e:
        print(f"Spot check failed: {e}")
        return 1


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("data", help="数据相关：列出数据源/获取数据/质量评估/跨源对比")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    pl = sub.add_parser("list-sources", help="列出可用数据源")
    pl.set_defaults(handler=_cmd_list_sources)

    pp = sub.add_parser("list-providers", help="列出各数据源提供的方法")
    pp.set_defaults(handler=_cmd_list_providers)

    pf = sub.add_parser("fetch", help="获取数据")
    pf.add_argument("--json", action="store_true", help="输出 JSON 格式")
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
    pq.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pq.set_defaults(handler=_cmd_quality)

    # P1: validate
    pv = sub.add_parser("validate", help="数据质量定时校验")
    pv.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pv.set_defaults(handler=_cmd_validate)

    # P1: compare
    pc = sub.add_parser("compare", help="多源交叉对比")
    pc.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pc.set_defaults(handler=_cmd_compare)

    # P1: test
    pt = sub.add_parser("test", help="全适配器健康检测")
    pt.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pt.set_defaults(handler=_cmd_test)

    # extra: spot-check
    ps = sub.add_parser("spot-check", help="随机数据抽查")
    ps.add_argument("--json", action="store_true", help="输出 JSON 格式")
    ps.set_defaults(handler=_cmd_spot_check)
