"""Data domain — data source listing, provider listing, data fetching."""
from __future__ import annotations


import argparse
import json
import logging
import os
from pathlib import Path

from ._utils import _print_table

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
DEFAULT_VALIDATION_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_cache", "temp", "validation")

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
            except Exception as e:
                logger.debug("Category discovery failed for provider %s: %s", p, e)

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

        if hasattr(args, 'timeout') and args.timeout:
            from analysis_v2.data.router import set_default_timeout
            set_default_timeout(float(args.timeout))
            logger.info("Data source timeout set to %.1fs", args.timeout)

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

        from analysis_v2.data import get_stock_daily, get_valuation, get_financial
        from analysis_v2.data import get_index_daily, get_money_flow

        fetch_map = {
            "daily": get_stock_daily,
            "valuation": get_valuation,
            "financial": get_financial,
            "index": get_index_daily,
            "moneyflow": get_money_flow,
        }
        fetcher = fetch_map.get(dtype)
        if fetcher is None:
            print(f"Error: Unknown data type '{dtype}'")
            return 1

        import pandas as pd

        all_results = []
        for symbol in symbols:
            result = fetcher(symbol, start_date=args.start, end_date=args.end)
            if result is not None and not (isinstance(result, pd.DataFrame) and result.empty):
                all_results.append(result)

        if not all_results:
            print(f"No data returned for type={dtype}")
            return 0

        combined = pd.concat(all_results, ignore_index=True) if len(all_results) > 1 else all_results[0]

        if args.json:
            df = combined if isinstance(combined, pd.DataFrame) else pd.DataFrame(combined)
            print(df.to_json(orient="records", indent=2, date_format="iso"))
        else:
            from ._utils import _to_human
            _to_human(combined, f"Data: {dtype} @ {','.join(symbols)}")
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
            samples=args.samples,
            output_dir=args.output_dir,
            no_cache=args.no_cache,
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
            mode=args.mode,
            output_dir=args.output_dir,
            no_cache=args.no_cache,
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
            method=args.method,
            symbol=args.symbol,
            sources=args.sources,
            start_date=args.start_date,
            end_date=args.end_date,
            count=args.count,
            adjust=args.adjust,
            output_dir=args.output_dir,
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
        if hasattr(args, 'timeout') and args.timeout:
            from analysis_v2.data.router import set_default_timeout
            set_default_timeout(float(args.timeout))
            logger.info("Data source timeout set to %.1fs", args.timeout)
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
            mode=args.mode,
            date=args.date,
            samples=args.samples,
            sources=args.sources,
            output_dir=args.output_dir,
        )
        print(report)
        return 0
    except ImportError:
        print("Error: data_quality module not available")
        return 1
    except Exception as e:
        print(f"Spot check failed: {e}")
        return 1


def _cmd_scan(args: argparse.Namespace) -> int:
    """Scan null rates across all tables or a specific table."""
    try:
        from analysis_v2.data_quality.scan import main as scan_main
        import sys
        sys.argv = ["scan"]
        if args.table:
            sys.argv.extend(["--table", args.table])
        if args.layer:
            sys.argv.extend(["--layer", args.layer])
        if args.latest_only:
            sys.argv.append("--latest-only")
        if args.json:
            sys.argv.append("--json")
        return scan_main()
    except ImportError:
        print("Error: data_quality module not available")
        return 1
    except Exception as e:
        print(f"Scan failed: {e}")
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
    pf.add_argument("--timeout", type=float, help="数据源调用超时(秒)，默认10")
    pf.set_defaults(handler=_cmd_fetch)

    # P1: quality
    pq = sub.add_parser("quality", help="五维数据质量评分卡")
    pq.add_argument("--samples", type=int, default=10, help="抽样数量")
    pq.add_argument("--output-dir", type=str, default="output", dest="output_dir", help="输出目录")
    pq.add_argument("--no-cache", action="store_true", help="禁用缓存")
    pq.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pq.set_defaults(handler=_cmd_quality)

    # P1: validate
    pv = sub.add_parser("validate", help="数据质量定时校验")
    pv.add_argument("--mode", type=str, default="daily", choices=["daily", "weekly", "monthly"],
                    help="校验模式")
    pv.add_argument("--output-dir", type=str, default=DEFAULT_VALIDATION_OUTPUT_DIR, dest="output_dir", help="输出目录")
    pv.add_argument("--no-cache", action="store_true", help="禁用缓存")
    pv.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pv.set_defaults(handler=_cmd_validate)

    # P1: compare
    pc = sub.add_parser("compare", help="多源交叉对比")
    pc.add_argument("--method", type=str, default="stock_daily", help="对比方法")
    pc.add_argument("--symbol", type=str, default="000001.SZ", help="股票代码")
    pc.add_argument("--sources", type=str, default="", help="数据源列表")
    pc.add_argument("--start-date", type=str, default="", dest="start_date", help="起始日期")
    pc.add_argument("--end-date", type=str, default="", dest="end_date", help="截止日期")
    pc.add_argument("--count", type=int, help="数量限制")
    pc.add_argument("--adjust", type=str, default="qfq", help="复权方式")
    pc.add_argument("--output-dir", type=str, default="output", dest="output_dir", help="输出目录")
    pc.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pc.set_defaults(handler=_cmd_compare)

    # P1: test
    pt = sub.add_parser("test", help="全适配器健康检测")
    pt.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pt.add_argument("--timeout", type=float, help="数据源调用超时(秒)，默认10，检测时可调大")
    pt.set_defaults(handler=_cmd_test)

    # extra: spot-check
    ps = sub.add_parser("spot-check", help="随机数据抽查")
    ps.add_argument("--mode", type=str, default="quick", choices=["quick", "full"], help="抽查模式")
    ps.add_argument("--date", type=str, help="抽查日期")
    ps.add_argument("--samples", type=int, default=10, help="抽样数量")
    ps.add_argument("--sources", type=str, help="指定数据源")
    ps.add_argument("--output-dir", type=str, default="output", dest="output_dir", help="输出目录")
    ps.add_argument("--json", action="store_true", help="输出 JSON 格式")
    ps.set_defaults(handler=_cmd_spot_check)

    # extra: scan
    psc = sub.add_parser("scan", help="扫描所有表的 null 率")
    psc.add_argument("--table", type=str, default=None, help="扫描指定表")
    psc.add_argument("--latest-only", action="store_true", help="只看最新分区")
    psc.add_argument("--layer", type=str, choices=["daily", "quarterly"], default=None,
                     help="过滤层 (daily 或 quarterly)")
    psc.add_argument("--json", action="store_true", help="输出 JSON 格式")
    psc.set_defaults(handler=_cmd_scan)
