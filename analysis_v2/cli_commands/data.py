"""Data domain — data source listing, provider listing, data fetching."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_VALIDATION_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_cache", "temp", "validation")

logger = logging.getLogger(__name__)


def _get_all_adapter_classes():
    """Discover all available data adapter classes without initializing them."""
    from importlib import import_module

    adapters = {}
    pkg_path = Path(__file__).parent.parent / "data"
    for py_file in pkg_path.glob("*_adapter.py"):
        module_name = py_file.stem
        try:
            mod = import_module(f"analysis_v2.data.{module_name}")
            for attr_name in dir(mod):
                cls = getattr(mod, attr_name, None)
                if (
                    isinstance(cls, type)
                    and cls.__name__.endswith("DataSource")
                    and not cls.__name__.startswith("_")
                    and cls.__name__ != "AbstractDataSource"
                    and hasattr(cls, "get_stock_daily")
                ):
                    adapters[cls.__name__] = cls
        except ImportError:
            pass
    return adapters


def _cmd_list_sources(args: argparse.Namespace) -> int:
    try:

        all_adapters = _get_all_adapter_classes()
        if not all_adapters:
            print("No data adapters found.")
            return 0

        providers = sorted(all_adapters.keys())
        if args.json:
            out = {"adapters": providers}
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            print(f"\nAvailable data adapters ({len(providers)}):")
            for name in providers:
                print(f"  - {name}")
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 1


def _cmd_list_providers(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.data.provider_registry import discover_methods

        all_adapters = _get_all_adapter_classes()
        if not all_adapters:
            print("No data adapters found.")
            return 0

        if args.json:
            out = {}
            for name, cls in sorted(all_adapters.items()):
                try:
                    instance = cls()
                    methods = discover_methods(instance)
                    out[name] = sorted(methods)
                except Exception as e:
                    out[name] = {"error": str(e)}
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            for name, cls in sorted(all_adapters.items()):
                print(f"\n{name}:")
                try:
                    instance = cls()
                    methods = discover_methods(instance)
                    for m in sorted(methods)[:10]:
                        print(f"  - {m}")
                    if len(methods) > 10:
                        print(f"  ... and {len(methods) - 10} more")
                except Exception as e:
                    print(f"  (failed to load: {e})")
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 1


def _cmd_fetch(args: argparse.Namespace) -> int:
    if getattr(args, "test", False):
        return _cmd_test_common(args)

    if not args.type or not args.symbols:
        print("Error: --type and --symbols are required (unless using --test)")
        return 1

    try:
        from analysis_v2.data import _ensure_initialized

        _ensure_initialized()

        if hasattr(args, "timeout") and args.timeout:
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

        from analysis_v2.data import (
            get_financial,
            get_index_daily,
            get_money_flow,
            get_stock_daily,
            get_valuation,
        )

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


def _cmd_test_common(args: argparse.Namespace) -> int:
    """Run connectivity test for all data adapters."""
    try:
        if hasattr(args, "timeout") and args.timeout:
            from analysis_v2.data.router import set_default_timeout
            set_default_timeout(float(args.timeout))
            logger.info("Data source timeout set to %.1fs", args.timeout)

        all_adapters = _get_all_adapter_classes()
        results = []

        for name, cls in sorted(all_adapters.items()):
            status = "unknown"
            error_msg = ""
            try:
                instance = cls()
                if hasattr(instance, "get_stock_daily"):
                    result = instance.get_stock_daily("000001.SZ", count=1)
                    if result is not None and not result.empty:
                        status = "ok"
                    else:
                        status = "empty"
                else:
                    status = "no_stock_daily"
            except Exception as e:
                status = "error"
                error_msg = str(e)

            results.append({"adapter": name, "status": status, "error": error_msg})

        if getattr(args, "json", False):
            print(json.dumps(results, indent=2, ensure_ascii=False))
        else:
            print(f"\nAdapter connectivity test ({len(results)} adapters):")
            for r in results:
                icon = "✓" if r["status"] == "ok" else "✗"
                print(f"  {icon} {r['adapter']}: {r['status']}" + (f" ({r['error']})" if r["error"] else ""))

        return 0
    except ImportError as e:
        print(f"Error: data module not available: {e}")
        return 1
    except Exception as e:
        print(f"Test failed: {e}")
        return 1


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
        from analysis_v2.data_quality.compare import compare_sources_cli

        summaries = compare_sources_cli(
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
        import sys

        from analysis_v2.data_quality.scan import main as scan_main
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


def _cmd_staged(args: argparse.Namespace) -> int:
    """分阶段下载数据：每阶段独立配置 table/symbols/workers/日期范围"""
    try:
        from analysis_v2.data_download.fetcher import DataFetcher, _default_staged_plan
    except ImportError:
        print("Error: data_download module not available")
        return 1

    from datetime import datetime as _dt

    today = _dt.now().strftime("%Y-%m-%d")
    fetcher = DataFetcher()
    plan = _default_staged_plan(today)

    if args.dry_run:
        print("=== Staged Download Plan (dry run) ===")
        for si, stage in enumerate(plan):
            syms = stage.get("symbols", "all")
            if isinstance(syms, int):
                syms_display = "all" if syms == -1 else f"first {syms}"
            else:
                syms_display = "all"
            end_date = stage.get("end_date", today)
            print(f"\nStage {si + 1}/{len(plan)}:")
            print(f"  Tables: {stage['tables']}")
            print(f"  Symbols: {syms_display}")
            print(f"  Dates: {stage.get('start_date', 'N/A')} ~ {end_date}")
            print(f"  Workers: {stage.get('workers', 2)}")
        print(f"\nTotal stages: {len(plan)}, total tables: {sum(len(s['tables']) for s in plan)}")
        return 0

    result = fetcher.fetch_staged(plan)
    ok = sum(len(r["ok"]) for r in result.values())
    fail = sum(len(r["fail"]) for r in result.values())
    print(f"\nStaged download complete: {ok} ok, {fail} fail")
    return 0 if fail == 0 else 1


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "data",
        help="数据相关命令：[meta] 发现 | [fetch] 拉数 | [qa] 质量 | [--test] 连通"
    )
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    # ── meta (discovery) ────────────────────────────────────────
    pm = sub.add_parser("meta", help="发现：列出数据源/方法")
    pm.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pm_sub = pm.add_subparsers(dest="meta_action")

    def _cmd_meta(args: argparse.Namespace) -> int:
        _cmd_list_sources(args)
        print()
        _cmd_list_providers(args)
        return 0

    pm.set_defaults(handler=_cmd_meta)

    pl = pm_sub.add_parser("list-sources", help="列出所有可用数据适配器")
    pl.set_defaults(handler=_cmd_list_sources)

    pp = pm_sub.add_parser("list-providers", help="列出各数据适配器提供的方法")
    pp.set_defaults(handler=_cmd_list_providers)

    # ── fetch ────────────────────────────────────────────────────
    pf = sub.add_parser("fetch", help="获取数据")
    pf.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pf.add_argument("--type", type=str,
                     choices=["daily", "valuation", "financial", "index", "moneyflow"],
                     help="数据类型")
    pf.add_argument("--symbols", type=str, help="股票代码，逗号分隔")
    pf.add_argument("--source", type=str, default="auto", help="数据源名称")
    pf.add_argument("--start", type=str, help="起始日期")
    pf.add_argument("--end", type=str, help="截止日期")
    pf.add_argument("--timeout", type=float, help="数据源调用超时(秒)，默认10")
    pf.add_argument("--test", action="store_true",
                    help="测试所有适配器连通性（无需其他参数）")
    pf.set_defaults(handler=_cmd_fetch)

    # ── staged ────────────────────────────────────────────────────
    ps = sub.add_parser("staged", help="分阶段下载数据（覆盖所有主要表）")
    ps.add_argument("--dry-run", action="store_true", help="仅预览下载计划")
    ps.set_defaults(handler=_cmd_staged)

    # ── qa (quality) ─────────────────────────────────────────────
    pq = sub.add_parser("qa", help="质量：评分/校验/对比/抽查/扫描")
    pq.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pq_sub = pq.add_subparsers(dest="qa_action")

    def _cmd_qa(args: argparse.Namespace) -> int:
        print("\nQA commands (use --json for machine-readable output):")
        for cmd, help_text in [
            ("quality", "五维数据质量评分卡"),
            ("validate", "数据质量定时校验"),
            ("compare", "多源交叉对比"),
            ("spot-check", "随机数据抽查"),
            ("scan", "扫描表的 null 率"),
        ]:
            print(f"  analysis-v2 data qa {cmd:<12} # {help_text}")
        return 0

    pq.set_defaults(handler=_cmd_qa)

    p_quality = pq_sub.add_parser("quality", help="五维数据质量评分卡")
    p_quality.add_argument("--samples", type=int, default=10, help="抽样数量")
    p_quality.add_argument("--output-dir", type=str, default="output", dest="output_dir", help="输出目录")
    p_quality.add_argument("--no-cache", action="store_true", help="禁用缓存")
    p_quality.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p_quality.set_defaults(handler=_cmd_quality)

    p_validate = pq_sub.add_parser("validate", help="数据质量定时校验")
    p_validate.add_argument("--mode", type=str, default="daily", choices=["daily", "weekly", "monthly"],
                            help="校验模式")
    p_validate.add_argument("--output-dir", type=str, default=DEFAULT_VALIDATION_OUTPUT_DIR, dest="output_dir", help="输出目录")
    p_validate.add_argument("--no-cache", action="store_true", help="禁用缓存")
    p_validate.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p_validate.set_defaults(handler=_cmd_validate)

    p_compare = pq_sub.add_parser("compare", help="多源交叉对比")
    p_compare.add_argument("--method", type=str, default="stock_daily", help="对比方法")
    p_compare.add_argument("--symbol", type=str, default="000001.SZ", help="股票代码")
    p_compare.add_argument("--sources", type=str, default="", help="数据源列表")
    p_compare.add_argument("--start-date", type=str, default="", dest="start_date", help="起始日期")
    p_compare.add_argument("--end-date", type=str, default="", dest="end_date", help="截止日期")
    p_compare.add_argument("--count", type=int, help="数量限制")
    p_compare.add_argument("--adjust", type=str, default="qfq", help="复权方式")
    p_compare.add_argument("--output-dir", type=str, default="output", dest="output_dir", help="输出目录")
    p_compare.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p_compare.set_defaults(handler=_cmd_compare)

    p_spot = pq_sub.add_parser("spot-check", help="随机数据抽查")
    p_spot.add_argument("--mode", type=str, default="quick", choices=["quick", "full"], help="抽查模式")
    p_spot.add_argument("--date", type=str, help="抽查日期")
    p_spot.add_argument("--samples", type=int, default=10, help="抽样数量")
    p_spot.add_argument("--sources", type=str, help="指定数据源")
    p_spot.add_argument("--output-dir", type=str, default="output", dest="output_dir", help="输出目录")
    p_spot.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p_spot.set_defaults(handler=_cmd_spot_check)

    p_scan = pq_sub.add_parser("scan", help="扫描所有表的 null 率")
    p_scan.add_argument("--table", type=str, default=None, help="扫描指定表")
    p_scan.add_argument("--latest-only", action="store_true", help="只看最新分区")
    p_scan.add_argument("--layer", type=str, choices=["daily", "quarterly"], default=None,
                        help="过滤层 (daily 或 quarterly)")
    p_scan.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p_scan.set_defaults(handler=_cmd_scan)
