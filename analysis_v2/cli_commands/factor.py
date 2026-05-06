"""Factor domain — discovery, query, cache, computation, evaluation, expression, validation."""

import argparse
import json
import logging
from typing import Any, List, Optional

import pandas as pd

from analysis_v2.core.config import DEFAULT_COUNT

from ._utils import (
    _to_human,
    _to_json,
    _display_width,
    _print_table,
    get_cache_status,
    list_available_factors,
    list_categories,
    read_cached_factors,
    read_cached_range,
    read_factors_by_api,
    read_single_factor,
)

logger = logging.getLogger(__name__)

DISPATCH = {}


def _cmd_list(args: argparse.Namespace) -> int:
    if args.categories:
        cats = list_categories()
        if args.json:
            out = []
            for c in cats:
                from analysis_v2.factors import FactorRegistry
                out.append({"category": c, "count": len(FactorRegistry.list_factors(category=c))})
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            print(f"\nFactor categories ({len(cats)}):")
            max_w = max(_display_width(c) for c in cats) if cats else 20
            for c in cats:
                from analysis_v2.factors import FactorRegistry
                n = len(FactorRegistry.list_factors(category=c))
                padding = max(0, max_w - _display_width(c))
                print(f"  {c}{' ' * padding}  {n} factors")
        return 0

    df = list_available_factors(category=args.category)
    if df.empty:
        print("No factors found")
        return 0
    if args.json:
        print(df.to_json(orient="records", indent=2, force_ascii=False))
    else:
        print(f"\nAvailable factors ({len(df)}):")
        _print_table(df[["factor", "factor_intro", "category"]])
    return 0


def _cmd_cache(args: argparse.Namespace) -> int:
    if args.status or (not args.date and not args.start and not args.end):
        return _cmd_cache_status(args)

    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    factors = [f.strip() for f in args.factors.split(",")] if args.factors else None

    if args.date:
        result = read_cached_factors(args.date, symbols=symbols, factors=factors)
    elif args.start and args.end:
        result = read_cached_range(args.start, args.end, symbols=symbols)
    else:
        print("Error: specify --date or --start + --end")
        return 1

    if args.json:
        print(_to_json(result))
    else:
        _to_human(result, "Cached Factors")
    return 0


def _cmd_cache_status(args: argparse.Namespace) -> int:
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    df = get_cache_status(date=args.date if args.date else None)

    if df.empty:
        print("No cached data available")
        return 0

    if args.json:
        out = {
            "cache_dir": str(FACTOR_CACHE_DIR),
            "total_dates": len(df),
            "total_symbols": int(df["symbols"].sum()),
            "dates": df.to_dict(orient="records"),
        }
        latest_date = df.iloc[-1]["date"]
        store = FactorStore(FACTOR_CACHE_DIR)
        meta = store.read_meta(latest_date)
        if meta and "columns" in meta:
            out["factors"] = [c for c in meta["columns"] if c not in ("date", "symbol")]
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(f"\nCache directory: {FACTOR_CACHE_DIR}")
        print(f"Total cached dates: {len(df)}")
        print(f"Date range: {df.iloc[0]['date']} ~ {df.iloc[-1]['date']}")
        print()
        _print_table(df)

        latest_date = df.iloc[-1]["date"]
        store = FactorStore(FACTOR_CACHE_DIR)
        meta = store.read_meta(latest_date)
        if meta and "columns" in meta:
            factors = [c for c in meta["columns"] if c not in ("date", "symbol")]
            print(f"\nFactors (from {latest_date}, {len(factors)} total):")
            print(", ".join(factors))
    return 0


def _cmd_api(args: argparse.Namespace) -> int:
    symbols = [s.strip() for s in args.symbols.split(",")]
    factors = [f.strip() for f in args.factors.split(",")]
    if not symbols or not factors:
        print("Error: --symbols and --factors are required")
        return 1

    result = read_factors_by_api(
        securities=symbols,
        factors=factors,
        start_date=args.start,
        end_date=args.end,
        count=args.count if not args.start else None,
        winsorize=args.winsorize,
        standardize=args.standardize,
    )
    if args.json:
        print(_to_json(result))
    else:
        _to_human(result, "FactorAPI Result")
    return 0


def _cmd_series(args: argparse.Namespace) -> int:
    result = read_single_factor(
        factor_name=args.name,
        symbol=args.symbol,
        end_date=args.end,
        count=args.count,
    )
    if args.json:
        print(_to_json(result))
    else:
        _to_human(result, f"Series: {args.name} @ {args.symbol}")
    return 0


def _cmd_compute(args: argparse.Namespace) -> int:
    from analysis_v2.factor_compute.runner import compute_factors, _get_symbols_with_data
    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.core.config import CACHE_DIR

    data_dir = str(args.data_dir or CACHE_DIR / "market_data")
    init_data_source(data_dir)

    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",")]
    else:
        available = _get_symbols_with_data(data_dir, min_days=args.min_days or 60)
        symbols = [s["symbol"] for s in available] if available else []

    if not symbols:
        logger.error("No symbols available")
        return 1

    if args.date:
        result = compute_factors(args.date, symbols, force=args.force, data_dir=data_dir, hot_update=args.hot_update)
        logger.info("Result: %s", result)
        return 0 if result["status"] == "success" else 1

    elif args.start and args.end:
        from analysis_v2.factor_compute.runner import _generate_date_range
        dates = _generate_date_range(args.start, args.end)
        success = 0
        for date in dates:
            result = compute_factors(date, symbols, force=args.force, data_dir=data_dir, hot_update=args.hot_update)
            if result["status"] == "success":
                success += 1
            logger.info("Date %s: %s", date, result)
        logger.info("Done: total=%d, success=%d", len(dates), success)
        return 0 if success > 0 else 1

    print("Error: specify --date or --start + --end")
    return 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    if args.factors:
        args.factors = [f.strip() for f in args.factors.split(",")]
    if args.periods:
        args.periods = [int(p.strip()) for p in args.periods.split(",")]
    if args.workers == 0:
        args.workers = "auto"
    from analysis_v2.evaluation.cli.cmd_evaluate import cmd_evaluate
    return cmd_evaluate(args)


def _cmd_expr(args: argparse.Namespace) -> int:
    from analysis_v2.factors.expression import (
        validate_formula, compile_formula, compute_formula, get_available_functions,
    )

    if args.action == "compile":
        if not args.formula:
            print("Error: --formula is required")
            return 1
        errors = validate_formula(args.formula)
        if errors:
            print(f"Validation errors: {errors}")
            return 1
        result = compile_formula(args.formula)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    elif args.action == "compute":
        if not args.formula or not args.symbol:
            print("Error: --formula and --symbol are required")
            return 1
        from analysis_v2.data import _ensure_initialized
        _ensure_initialized()
        result = compute_formula(
            formula_str=args.formula,
            symbol=args.symbol,
            end_date=args.end,
            count=args.count,
        )
        if args.json:
            print(_to_json(result))
        else:
            _to_human(result, f"Expression: {args.formula}")
        return 0

    elif args.action == "functions":
        funcs = get_available_functions()
        if isinstance(funcs, set):
            print(f"\nAvailable functions ({len(funcs)}):")
            for name in sorted(funcs):
                print(f"  {name}")
        elif isinstance(funcs, dict):
            print(f"\nAvailable functions ({len(funcs)}):")
            for name, sig in sorted(funcs.items()):
                print(f"  {name}{sig}")
        else:
            print(f"\nAvailable functions:")
            for item in sorted(funcs):
                print(f"  {item}")
        return 0

    print("Unknown action. Use: compile, compute, functions")
    return 1


def _cmd_validate(args: argparse.Namespace) -> int:
    if args.stability:
        from analysis_v2.factor_compute.validation.stability_audit import run_stability_audit
        report = run_stability_audit()
        print(report)
        return 0

    if args.api:
        from analysis_v2.factor_compute.validation.api_audit import run_api_audit
        report = run_api_audit()
        print(report)
        return 0

    from analysis_v2.factor_compute.validation.factor_validator import run_validation
    report = run_validation(random_count=args.random or 20, date_count=args.dates or 3)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(report)
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("factor", help="因子相关：查询/计算/评估/表达式/校验")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p.add_argument("--verbose", action="store_true", help="详细日志")
    sub = p.add_subparsers(dest="action", required=True)

    # list
    pl = sub.add_parser("list", help="列出可用因子或类别")
    pl.add_argument("--categories", action="store_true", help="仅列出类别")
    pl.add_argument("--category", type=str, help="按类别筛选")
    pl.set_defaults(handler=_cmd_list)

    # cache
    pc = sub.add_parser("cache", help="读取/查看缓存因子数据")
    pc.add_argument("--date", type=str, help="日期 YYYY-MM-DD")
    pc.add_argument("--start", type=str, help="起始日期")
    pc.add_argument("--end", type=str, help="截止日期")
    pc.add_argument("--symbols", type=str, help="股票代码，逗号分隔")
    pc.add_argument("--factors", type=str, help="因子名称，逗号分隔")
    pc.add_argument("--status", action="store_true", help="查看缓存数据概览")
    pc.set_defaults(handler=_cmd_cache)

    # api
    pa = sub.add_parser("api", help="FactorAPI 实时查询")
    pa.add_argument("--symbols", type=str, required=True, help="股票代码，逗号分隔")
    pa.add_argument("--factors", type=str, required=True, help="因子名称，逗号分隔")
    pa.add_argument("--start", type=str, help="起始日期")
    pa.add_argument("--end", type=str, help="截止日期")
    pa.add_argument("--count", type=int, default=DEFAULT_COUNT, help="回溯天数")
    pa.add_argument("--winsorize", action="store_true", help="去极值")
    pa.add_argument("--standardize", action="store_true", help="标准化")
    pa.set_defaults(handler=_cmd_api)

    # series
    ps = sub.add_parser("series", help="读取单因子历史时序")
    ps.add_argument("--name", type=str, required=True, help="因子名称")
    ps.add_argument("--symbol", type=str, required=True, help="股票代码")
    ps.add_argument("--end", type=str, help="截止日期")
    ps.add_argument("--count", type=int, default=DEFAULT_COUNT, help="回溯天数")
    ps.set_defaults(handler=_cmd_series)

    # compute
    pco = sub.add_parser("compute", help="离线因子计算 (替代 run_all*.py)")
    pco.add_argument("--date", type=str, help="日期 YYYY-MM-DD")
    pco.add_argument("--start", type=str, help="起始日期")
    pco.add_argument("--end", type=str, help="截止日期")
    pco.add_argument("--symbols", type=str, help="股票代码，逗号分隔")
    pco.add_argument("--data-dir", type=str, help="市场数据目录")
    pco.add_argument("--min-days", type=int, default=60, help="最少数据天数")
    pco.add_argument("--force", action="store_true", help="完整覆盖（默认增量合并）")
    pco.add_argument("--hot-update", action="store_true", help="热更新模式")
    pco.set_defaults(handler=_cmd_compute)

    # evaluate
    pe = sub.add_parser("evaluate", help="因子评估 (替代 run_factor_evaluation.py)")
    pe.add_argument("--factors", type=str, help="因子名称，逗号分隔 (默认全部)")
    pe.add_argument("--periods", type=str, help="持有期，逗号分隔 (默认 1,5,10,20)")
    pe.add_argument("--workers", type=int, default=0, help="并行worker数 (默认 auto=cpu-1)")
    pe.add_argument("--output", type=str, choices=["csv", "json", "html", "all"], default="csv", help="输出格式")
    pe.add_argument("--start", type=str, help="起始日期 YYYY-MM-DD")
    pe.add_argument("--end", type=str, help="截止日期 YYYY-MM-DD")
    pe.add_argument("--quick", action="store_true", help="快速模式 (仅IC+分组收益)")
    pe.add_argument("--top", type=int, help="只保留排名前N个因子")
    pe.add_argument("--config", type=str, help="YAML 配置文件路径")
    pe.set_defaults(handler=_cmd_evaluate)

    # expr
    px = sub.add_parser("expr", help="表达式引擎")
    px.add_argument("action", choices=["compile", "compute", "functions"], help="操作")
    px.add_argument("--formula", type=str, help="公式字符串")
    px.add_argument("--symbol", type=str, help="股票代码")
    px.add_argument("--end", type=str, help="截止日期")
    px.add_argument("--count", type=int, default=DEFAULT_COUNT, help="回溯天数")
    px.set_defaults(handler=_cmd_expr)

    # validate
    pv = sub.add_parser("validate", help="因子校验 (替代 validate_*.py)")
    pv.add_argument("--random", type=int, default=20, help="随机抽样的因子数量")
    pv.add_argument("--dates", type=int, default=3, help="测试的日期数量")
    pv.add_argument("--stability", action="store_true", help="数值稳定性审计")
    pv.add_argument("--api", action="store_true", help="API 契约审计")
    pv.set_defaults(handler=_cmd_validate)
