"""[DEPRECATED] Select domain has been split into cli_commands/factor.py and cli_commands/backtest.py.
This file is kept for backward compatibility only. Use `analysis-v2 factor ...` or `analysis-v2 backtest ...` instead.
"""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import DEFAULT_COUNT

from ._utils import _to_human, _to_json, _display_width, _print_table, get_cache_status, \
    list_available_factors, list_categories, read_cached_factors, read_cached_range, \
    read_factors_by_api, read_single_factor

logger = logging.getLogger(__name__)


# ═══ Factor Pool (P0) ═══════════════════════════════════════

def _cmd_pool(args: argparse.Namespace) -> int:
    """Vectorized compute 90+ factors + IC evaluation."""
    from analysis_v2.factor_compute.pool import run_factor_pool
    result = run_factor_pool(args.cache_dir, args.start, args.end, args.min_dates, args.min_stocks)
    print(f"\nFactor pool done: {len(result)} factors evaluated")
    print(f"  Positive IC_IR: {(result.ic_ir > 0).sum()}")
    print(f"  |IC_IR|>0.05:   {(result.ic_ir.abs() > 0.05).sum()}")
    return 0


def _cmd_composite(args: argparse.Namespace) -> int:
    """Cluster factors + brute-force composite enumeration."""
    from analysis_v2.evaluation.composite import run_composite_research
    run_composite_research(args.cache_dir, args.start, args.end,
                           args.icir_threshold, args.corr_threshold)
    print("\nComposite research complete.")
    return 0


def _cmd_recompute(args: argparse.Namespace) -> int:
    """Incremental recomputation of missing factor columns."""
    from analysis_v2.factor_compute.recompute import run_recompute
    result = run_recompute(
        start_date=args.start_date, end_date=args.end_date,
        workers=args.workers, force=args.force, min_days=args.min_days,
        symbols=args.symbols, limit_dates=args.limit_dates,
        skip_alpha=args.skip_alpha, max_symbols=args.max_symbols,
    )
    print(f"Recompute done: {result.get('success', 0)} dates ok, {result.get('error', 0)} errors")
    return 0


# ═══ Factor List ════════════════════════════════════════════

def _cmd_list(args: argparse.Namespace) -> int:
    if args.categories:
        cats = list_categories()
        if args.json:
            from analysis_v2.factors import FactorRegistry
            out = [{"category": c, "count": len(FactorRegistry.list_factors(category=c))} for c in cats]
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            print(f"\nFactor categories ({len(cats)}):")
            for c in cats:
                from analysis_v2.factors import FactorRegistry
                n = len(FactorRegistry.list_factors(category=c))
                print(f"  {c}{' ' * max(0, max(_display_width(c) for c in cats) - _display_width(c))}  {n} factors")
        return 0
    df = list_available_factors(category=args.category)
    if df.empty: print("No factors found"); return 0
    if args.json: print(df.to_json(orient="records", indent=2, force_ascii=False))
    else: print(f"\nAvailable factors ({len(df)}):"); _print_table(df[["factor", "factor_intro", "category"]])
    return 0


# ═══ Cache ══════════════════════════════════════════════════

def _cmd_cache(args: argparse.Namespace) -> int:
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    if args.status or (not args.date and not args.start and not args.end):
        df = get_cache_status(date=args.date)
        if df.empty: print("No cached data"); return 0
        if args.json:
            out = {"cache_dir": str(FACTOR_CACHE_DIR), "total_dates": len(df),
                   "total_symbols": int(df["symbols"].sum()), "dates": df.to_dict(orient="records")}
            print(json.dumps(out, indent=2))
        else:
            print(f"\nCache: {FACTOR_CACHE_DIR}  Dates: {len(df)}  Range: {df.iloc[0]['date']} ~ {df.iloc[-1]['date']}")
            _print_table(df)
        return 0

    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    factors = [f.strip() for f in args.factors.split(",")] if args.factors else None
    result = read_cached_factors(args.date, symbols=symbols, factors=factors) if args.date \
        else read_cached_range(args.start, args.end, symbols=symbols) if args.start and args.end \
        else (print("Error: specify --date or --start + --end"), 1)
    if isinstance(result, int): return result
    if args.json: print(_to_json(result))
    else: _to_human(result, "Cached Factors")
    return 0


# ═══ FactorAPI ══════════════════════════════════════════════

def _cmd_api(args: argparse.Namespace) -> int:
    symbols = [s.strip() for s in args.symbols.split(",")]
    factors = [f.strip() for f in args.factors.split(",")]
    if not symbols or not factors: print("Error: --symbols and --factors required"); return 1
    result = read_factors_by_api(securities=symbols, factors=factors, start_date=args.start,
                                  end_date=args.end, count=args.count if not args.start else None,
                                  winsorize=args.winsorize, standardize=args.standardize)
    if args.json: print(_to_json(result))
    else: _to_human(result, "FactorAPI Result")
    return 0


def _cmd_series(args: argparse.Namespace) -> int:
    result = read_single_factor(args.name, args.symbol, args.end, args.count)
    if args.json: print(_to_json(result))
    else: _to_human(result, f"Series: {args.name} @ {args.symbol}")
    return 0


# ═══ Factor Compute ════════════════════════════════════════

def _cmd_compute(args: argparse.Namespace) -> int:
    from analysis_v2.factor_compute.runner import compute_factors, _get_symbols_with_data, _generate_date_range
    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.core.config import CACHE_DIR

    data_dir = str(args.data_dir or CACHE_DIR / "market_data")
    init_data_source(data_dir)
    if args.symbols: symbols = [s.strip() for s in args.symbols.split(",")]
    else:
        available = _get_symbols_with_data(data_dir, min_days=args.min_days or 60)
        symbols = [s["symbol"] for s in available] if available else []
    if not symbols: logger.error("No symbols"); return 1

    if args.date:
        result = compute_factors(args.date, symbols, force=args.force, data_dir=data_dir, hot_update=args.hot_update)
        logger.info("Result: %s", result); return 0 if result["status"] == "success" else 1
    elif args.start and args.end:
        success = 0
        for date in _generate_date_range(args.start, args.end):
            result = compute_factors(date, symbols, force=args.force, data_dir=data_dir, hot_update=args.hot_update)
            if result["status"] == "success": success += 1
        logger.info("Done: total OK, success=%d", success)
        return 0 if success > 0 else 1
    print("Error: specify --date or --start + --end"); return 1


# ═══ Evaluate ═══════════════════════════════════════════════

def _cmd_evaluate(args: argparse.Namespace) -> int:
    if args.factors: args.factors = [f.strip() for f in args.factors.split(",")]
    if args.periods: args.periods = [int(p.strip()) for p in args.periods.split(",")]
    if args.workers == 0: args.workers = "auto"
    from analysis_v2.evaluation.cli.cmd_evaluate import cmd_evaluate
    return cmd_evaluate(args)


# ═══ Expression ═════════════════════════════════════════════

def _cmd_expr(args: argparse.Namespace) -> int:
    from analysis_v2.factors.expression import validate_formula, compile_formula, compute_formula, get_available_functions

    if args.action == "compile":
        if not args.formula: print("Error: formula required"); return 1
        valid, errors, _ = validate_formula(args.formula)
        if not valid: print(f"Errors: {errors}"); return 1
        ast = compile_formula(args.formula)
        print(f"OK: {ast}"); return 0
    elif args.action == "compute":
        if not args.formula or not args.symbol: print("Error: --formula and --symbol required"); return 1
        from analysis_v2.data import _ensure_initialized; _ensure_initialized()
        result = compute_formula(formula_str=args.formula, symbol=args.symbol, end_date=args.end, count=args.count)
        if args.json: print(_to_json(result))
        else: _to_human(result, f"Expr: {args.formula}")
        return 0
    elif args.action == "functions":
        funcs = get_available_functions()
        print(f"\nFunctions ({len(funcs)}):")
        for name in sorted(funcs): print(f"  {name}")
        return 0
    print("Use: compile, compute, functions"); return 1


# ═══ Validate ═══════════════════════════════════════════════

def _cmd_validate(args: argparse.Namespace) -> int:
    if args.stability:
        from analysis_v2.factor_compute.validation.stability_audit import run_stability_audit
        print(run_stability_audit()); return 0
    if args.api:
        from analysis_v2.factor_compute.validation.api_audit import run_api_audit
        print(run_api_audit()); return 0
    from analysis_v2.factor_compute.validation.factor_validator import run_validation
    report = run_validation(random_count=args.random or 20, date_count=args.dates or 3)
    if args.json: print(json.dumps(report, indent=2))
    else: print(report)
    return 0


# ═══ Backtest ═══════════════════════════════════════════════

def _cmd_backtest_single(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.factors import FactorAPI
    from analysis_v2.data import get_stock_daily, get_index_daily

    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    try:
        api = FactorAPI()
        if not args.symbols:
            print("Error: --symbols required (e.g. --symbols 000001.SZ,600519.SH)"); return 1
        symbols = [s.strip() for s in args.symbols.split(",")]
        start, end = args.start or "2024-01-01", args.end or "2025-12-31"
        factor_data = api.get_factors(securities=symbols, factors=[args.factor], start_date=start, end_date=end).data[args.factor]
        close_dfs = []
        for sym in (symbols or []):
            df = get_stock_daily(sym, start_date=start, end_date=end)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = pd.concat(close_dfs, axis=1).dropna(how="all") if close_dfs else pd.DataFrame()
        benchmark = None
        if args.benchmark and args.benchmark.lower() != "none":
            bm = get_index_daily(args.benchmark, start, end)
            if bm is not None and not bm.empty and "close" in bm.columns:
                benchmark = bm["close"].pct_change().dropna()
        result = single_factor_backtest(ohlcv=ohlcv, factor=factor_data, factor_name=args.factor,
                                         initial_capital=args.capital, commission=args.commission,
                                         n_quantiles=args.n_quantiles, direction=args.direction, benchmark=benchmark)
        result.save(str(output_dir / f"{args.factor}_result.json"))
        from analysis_v2.visualization.markdown_report import MarkdownReportGenerator
        report = MarkdownReportGenerator(result)
        report.add_overview().add_benchmark_comparison().add_period_breakdown().add_risk_metrics()
        if result.trade_analysis: report.add_trade_analysis()
        report.save(str(output_dir / f"{args.factor}_report.md"))
        if args.json: print(json.dumps(result.to_dict(), indent=2))
        else: print(f"\n=== {args.factor} ===\n  Return: {result.total_return:.2%}  Sharpe: {result.sharpe_ratio:.3f}  DD: {result.max_drawdown:.2%}\n  Output: {output_dir}/")
        return 0
    except Exception as e: logger.error("Backtest failed: %s", e, exc_info=True); print(f"Error: {e}"); return 1


def _cmd_backtest_batch(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.factors import FactorAPI
    from analysis_v2.data import get_stock_daily

    factors = [f.strip() for f in args.factors.split(",")]
    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    start, end = args.start or "2024-01-01", args.end or "2025-12-31"
    try:
        api = FactorAPI()
        result = api.get_factors(securities=symbols, factors=factors, start_date=start, end_date=end)
        close_dfs = []
        for sym in (symbols or []):
            df = get_stock_daily(sym, start_date=start, end_date=end)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = pd.concat(close_dfs, axis=1).dropna(how="all") if close_dfs else pd.DataFrame()
        results = {}
        for f in factors:
            if f in result.data:
                r = single_factor_backtest(ohlcv=ohlcv, factor=result.data[f], factor_name=f,
                                            n_quantiles=args.n_quantiles, direction=args.direction)
                results[f] = r
        if args.json:
            print(json.dumps({k: v.to_dict() for k, v in results.items()}, indent=2))
        else:
            for name, r in results.items():
                print(f"\n=== {name} ===  Return: {r.total_return:.2%}  Sharpe: {r.sharpe_ratio:.3f}  DD: {r.max_drawdown:.2%}")
        return 0
    except Exception as e: logger.error("Batch backtest failed: %s", e, exc_info=True); print(f"Error: {e}"); return 1


def _cmd_backtest_compare(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import compare_strategies, strategies_to_dataframe
    from analysis_v2.factors import FactorAPI
    from analysis_v2.data import get_stock_daily

    factor_names = [args.factor1, args.factor2]
    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    start, end = args.start or "2024-01-01", args.end or "2025-12-31"
    try:
        api = FactorAPI()
        result = api.get_factors(securities=symbols, factors=factor_names, start_date=start, end_date=end)
        close_dfs = []
        for sym in (symbols or []):
            df = get_stock_daily(sym, start_date=start, end_date=end)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = pd.concat(close_dfs, axis=1).dropna(how="all") if close_dfs else pd.DataFrame()
        factors_dict = {name: result.data[name] for name in factor_names if name in result.data}
        strategies = {name: {"factor_names": [name], "direction": "long"} for name in factors_dict}
        results = compare_strategies(ohlcv=ohlcv, factors=factors_dict, strategies=strategies)
        df = strategies_to_dataframe(results)
        if args.json: print(df.to_json(orient="records", indent=2))
        else: print("\n=== Comparison ==="); _print_table(df)
        return 0
    except Exception as e: logger.error("Compare backtest failed: %s", e, exc_info=True); print(f"Error: {e}"); return 1


def _cmd_backtest_walk_forward(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting.walk_forward import walk_forward_backtest, WalkForwardConfig
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.factors import FactorAPI
    from analysis_v2.data import get_stock_daily

    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    start, end = args.start or "2020-01-01", args.end or "2025-12-31"
    try:
        api = FactorAPI()
        result = api.get_factors(securities=symbols, factors=[args.factor], start_date=start, end_date=end)
        factor_data = result.data[args.factor]
        close_dfs = []
        for sym in (symbols or []):
            df = get_stock_daily(sym, start_date=start, end_date=end)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = pd.concat(close_dfs, axis=1).dropna(how="all") if close_dfs else pd.DataFrame()
        total_months = args.train + args.test
        config = WalkForwardConfig(
            n_windows=5,
            train_ratio=args.train / total_months,
            min_train_days=args.train * 21,
            min_test_days=args.test * 21,
            expanding=True,
        )
        wf_result = walk_forward_backtest(ohlcv, factor_data, config, single_factor_backtest,
                                           factor_name=args.factor, n_quantiles=5, direction="long")
        if args.json: print(json.dumps(wf_result.__dict__, indent=2, default=str))
        else: print(f"\nWalk-Forward: {args.factor}  OOS Sharpe: {wf_result.avg_oos_sharpe:.3f}  OOS Return: {wf_result.avg_oos_return:.2%}  Stability: {wf_result.stability_score:.3f}")
        return 0
    except Exception as e: logger.error("Walk-forward failed: %s", e, exc_info=True); print(f"Error: {e}"); return 1


# ═══ Portfolio ══════════════════════════════════════════════

def _cmd_optimize(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import mean_variance_optimization, risk_parity_optimization, \
        black_litterman_optimization, compute_efficient_frontier, OptimizationConstraints

    if not args.returns:
        print("Error: --returns required (path to returns CSV)"); return 1
    returns = pd.read_csv(args.returns)
    constraints = OptimizationConstraints() if not args.constraints else OptimizationConstraints.from_dict(json.loads(args.constraints))

    method = args.method
    if method == "mean_variance":
        result = mean_variance_optimization(returns=returns, constraints=constraints)
    elif method == "risk_parity":
        result = risk_parity_optimization(returns=returns, constraints=constraints)
    elif method == "black_litterman":
        print("Error: black_litterman requires --views and --view-confidences (via JSON or config)"); return 1
    else:
        result = mean_variance_optimization(returns=returns, constraints=constraints)
    if args.json: print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
    else:
        if hasattr(result, "weights"): _print_table(pd.DataFrame([{"asset": k, "weight": v} for k, v in result.weights.items()]))
        else: print(result)
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import calculate_industry_exposure, calculate_factor_exposure, \
        calculate_concentration, calculate_diversification_metrics
    holdings = pd.read_csv(args.holdings)
    if args.industry: result = calculate_industry_exposure(holdings)
    elif args.factor: result = calculate_factor_exposure(holdings)
    elif args.concentration: result = calculate_concentration(holdings)
    else: result = calculate_diversification_metrics(holdings)
    if args.json: print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
    else: print(f"\n=== Analysis ==="); _print_table(result) if isinstance(result, pd.DataFrame) else print(result)
    return 0


def _cmd_risk(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import compute_volatility_summary, compute_drawdown, compute_max_drawdown, \
        kelly_criterion, calculate_benchmark_comparison
    from analysis_v2.backtesting.risk_drawdown import calculate_ulcer_index

    if args.type in ("volatility", "drawdown", "benchmark"):
        if not args.returns:
            print(f"Error: --returns required for risk type '{args.type}'"); return 1
    if args.type == "benchmark" and not args.benchmark:
        print("Error: --benchmark-csv required for 'benchmark' risk type"); return 1

    if args.type == "volatility":
        result = compute_volatility_summary(pd.read_csv(args.returns))
    elif args.type == "drawdown":
        returns = pd.read_csv(args.returns)
        result = compute_max_drawdown(returns)
        print(f"  Ulcer Index: {calculate_ulcer_index(returns):.4f}")
    elif args.type == "size":
        if args.win_rate is None or args.avg_win is None or args.avg_loss is None:
            print("Error: --win-rate, --avg-win, --avg-loss required for 'size' risk type"); return 1
        result = kelly_criterion(win_rate=args.win_rate, avg_win=args.avg_win, avg_loss=args.avg_loss)
    elif args.type == "benchmark":
        result = calculate_benchmark_comparison(pd.read_csv(args.returns), pd.read_csv(args.benchmark))
    else:
        result = compute_volatility_summary(pd.read_csv(args.returns) if args.returns else pd.DataFrame())
    if args.json: print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
    else:
        if isinstance(result, dict):
            for k, v in result.items(): print(f"  {k}: {v}")
        else: print(result)
    return 0


def _cmd_strategy(args: argparse.Namespace) -> int:
    from analysis_v2.mining import strategy_registry
    from analysis_v2.data import _ensure_initialized

    if args.list:
        strategies = strategy_registry.list()
        if args.json: print(json.dumps([s.to_dict() if hasattr(s, "to_dict") else {"name": s} for s in strategies], indent=2))
        else:
            print(f"\nStrategies ({len(strategies)}):")
            for s in strategies: print(f"  - {s.name if hasattr(s, 'name') else s}")
        return 0
    if args.run:
        _ensure_initialized()
        symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
        strategy = strategy_registry.get(args.name)(symbols=symbols, start=args.start, end=args.end)
        result = strategy.run()
        if args.json: print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
        else:
            if hasattr(result, "metrics"):
                for k, v in result.metrics.items(): print(f"  {k}: {v}")
            else: print(result)
        return 0
    return 0


# ═══ Register ═══════════════════════════════════════════════

def _cmd_stability(args: argparse.Namespace) -> int:
    """Multi-year rolling IC_IR stability analysis."""
    from analysis_v2.evaluation.ic_stability import run_ic_stability_analysis
    result = run_ic_stability_analysis()
    print(f"IC stability analysis done: {len(result.get('ensemble', result))} candidates")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("select", help="因子选股：因子池/回测/组合/风控/评估")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p.add_argument("--verbose", action="store_true", help="详细日志")
    sub = p.add_subparsers(dest="action", required=True)

    # ── P0: pool ──
    pp = sub.add_parser("pool", help="因子池：向量化算90+因子+IC评估")
    pp.add_argument("--cache-dir", default="data_cache")
    pp.add_argument("--start", default="2025-05-01")
    pp.add_argument("--end", default="2026-04-30")
    pp.add_argument("--min-dates", type=int, default=20)
    pp.add_argument("--min-stocks", type=int, default=50)
    pp.set_defaults(handler=_cmd_pool)

    # ── P0: composite ──
    pc = sub.add_parser("composite", help="因子组合：聚类去重+枚举寻优")
    pc.add_argument("--cache-dir", default="data_cache")
    pc.add_argument("--start", default="2025-05-01")
    pc.add_argument("--end", default="2026-04-30")
    pc.add_argument("--icir-threshold", type=float, default=0.1)
    pc.add_argument("--corr-threshold", type=float, default=0.5)
    pc.add_argument("--max-factors", type=int, default=30)
    pc.set_defaults(handler=_cmd_composite)

    # ── P0: recompute ──
    prc = sub.add_parser("recompute", help="增量补算缺失因子列")
    prc.add_argument("--start-date", default="2022-06-01")
    prc.add_argument("--end-date", default="2026-05-04")
    prc.add_argument("--workers", type=int, default=4)
    prc.add_argument("--force", action="store_true")
    prc.add_argument("--min-days", type=int, default=300)
    prc.add_argument("--symbols", nargs="*")
    prc.add_argument("--limit-dates", type=int, default=0)
    prc.add_argument("--skip-alpha", action="store_true")
    prc.add_argument("--max-symbols", type=int, default=0)
    prc.set_defaults(handler=_cmd_recompute)

    # ── list ──
    pl = sub.add_parser("list", help="列出因子")
    pl.add_argument("--categories", action="store_true")
    pl.add_argument("--category", type=str)
    pl.set_defaults(handler=_cmd_list)

    # ── cache ──
    pch = sub.add_parser("cache", help="查看缓存因子")
    pch.add_argument("--date", type=str)
    pch.add_argument("--start", type=str)
    pch.add_argument("--end", type=str)
    pch.add_argument("--symbols", type=str)
    pch.add_argument("--factors", type=str)
    pch.add_argument("--status", action="store_true")
    pch.set_defaults(handler=_cmd_cache)

    # ── api ──
    pa = sub.add_parser("api", help="FactorAPI实时查询")
    pa.add_argument("--symbols", type=str, required=True)
    pa.add_argument("--factors", type=str, required=True)
    pa.add_argument("--start", type=str)
    pa.add_argument("--end", type=str)
    pa.add_argument("--count", type=int, default=DEFAULT_COUNT)
    pa.add_argument("--winsorize", action="store_true")
    pa.add_argument("--standardize", action="store_true")
    pa.set_defaults(handler=_cmd_api)

    # ── series ──
    ps = sub.add_parser("series", help="单因子时序")
    ps.add_argument("--name", type=str, required=True)
    ps.add_argument("--symbol", type=str, required=True)
    ps.add_argument("--end", type=str)
    ps.add_argument("--count", type=int, default=DEFAULT_COUNT)
    ps.set_defaults(handler=_cmd_series)

    # ── compute ──
    pco = sub.add_parser("compute", help="离线批量算因子")
    pco.add_argument("--date", type=str)
    pco.add_argument("--start", type=str)
    pco.add_argument("--end", type=str)
    pco.add_argument("--symbols", type=str)
    pco.add_argument("--data-dir", type=str)
    pco.add_argument("--min-days", type=int, default=60)
    pco.add_argument("--force", action="store_true")
    pco.add_argument("--hot-update", action="store_true")
    pco.set_defaults(handler=_cmd_compute)

    # ── evaluate ──
    pe = sub.add_parser("evaluate", help="因子评估打分")
    pe.add_argument("--factors", type=str)
    pe.add_argument("--periods", type=str)
    pe.add_argument("--workers", type=int, default=0)
    pe.add_argument("--output", type=str, choices=["csv", "json", "html", "all"], default="csv")
    pe.add_argument("--start", type=str)
    pe.add_argument("--end", type=str)
    pe.add_argument("--quick", action="store_true")
    pe.add_argument("--top", type=int)
    pe.add_argument("--config", type=str)
    pe.set_defaults(handler=_cmd_evaluate)

    # ── expr ──
    px = sub.add_parser("expr", help="表达式引擎")
    px.add_argument("action", choices=["compile", "compute", "functions"])
    px.add_argument("formula", type=str, nargs="?", default=None, help="公式表达式")
    px.add_argument("--symbol", type=str)
    px.add_argument("--end", type=str)
    px.add_argument("--count", type=int, default=DEFAULT_COUNT)
    px.set_defaults(handler=_cmd_expr)

    # ── validate ──
    pv = sub.add_parser("validate", help="因子校验")
    pv.add_argument("--random", type=int, default=20)
    pv.add_argument("--dates", type=int, default=3)
    pv.add_argument("--stability", action="store_true")
    pv.add_argument("--api", action="store_true")
    pv.set_defaults(handler=_cmd_validate)

    # ── backtest: single ──
    pbs = sub.add_parser("backtest", help="单因子回测")
    pbs.add_argument("--factor", type=str, required=True)
    pbs.add_argument("--symbols", type=str)
    pbs.add_argument("--start", type=str)
    pbs.add_argument("--end", type=str)
    pbs.add_argument("--benchmark", type=str, default="000300.SH")
    pbs.add_argument("--n-quantiles", type=int, default=5)
    pbs.add_argument("--direction", type=str, default="long", choices=["long", "short", "both"])
    pbs.add_argument("--commission", type=float, default=0.0003)
    pbs.add_argument("--capital", type=float, default=1_000_000)
    pbs.add_argument("--output-dir", type=str, default="backtest_results")
    pbs.set_defaults(handler=_cmd_backtest_single)

    # ── backtest: batch ──
    pbb = sub.add_parser("batch", help="批量回测")
    pbb.add_argument("--factors", type=str, required=True)
    pbb.add_argument("--symbols", type=str)
    pbb.add_argument("--start", type=str)
    pbb.add_argument("--end", type=str)
    pbb.add_argument("--n-quantiles", type=int, default=5)
    pbb.add_argument("--direction", type=str, default="long", choices=["long", "short", "both"])
    pbb.set_defaults(handler=_cmd_backtest_batch)

    # ── backtest: compare ──
    pcomp = sub.add_parser("compare", help="因子对比")
    pcomp.add_argument("--factor1", type=str, required=True)
    pcomp.add_argument("--factor2", type=str, required=True)
    pcomp.add_argument("--symbols", type=str)
    pcomp.add_argument("--start", type=str)
    pcomp.add_argument("--end", type=str)
    pcomp.set_defaults(handler=_cmd_backtest_compare)

    # ── backtest: walk-forward ──
    pwf = sub.add_parser("walk-forward", help="步进优化回测")
    pwf.add_argument("--factor", type=str, required=True)
    pwf.add_argument("--symbols", type=str)
    pwf.add_argument("--train", type=int, default=24)
    pwf.add_argument("--test", type=int, default=6)
    pwf.add_argument("--start", type=str)
    pwf.add_argument("--end", type=str)
    pwf.set_defaults(handler=_cmd_backtest_walk_forward)

    # ── optimize ──
    po = sub.add_parser("optimize", help="组合优化")
    po.add_argument("--method", default="mean_variance", choices=["mean_variance", "risk_parity", "black_litterman"])
    po.add_argument("--returns", type=str)
    po.add_argument("--covariance", type=str)
    po.add_argument("--constraints", type=str)
    po.set_defaults(handler=_cmd_optimize)

    # ── analyze ──
    pan = sub.add_parser("analyze", help="组合分析")
    pan.add_argument("--holdings", type=str, required=True)
    pan.add_argument("--industry", action="store_true")
    pan.add_argument("--factor", action="store_true")
    pan.add_argument("--concentration", action="store_true")
    pan.add_argument("--diversification", action="store_true")
    pan.set_defaults(handler=_cmd_analyze)

    # ── risk ──
    pri = sub.add_parser("risk", help="风控分析")
    pri.add_argument("type", choices=["volatility", "drawdown", "size", "benchmark"])
    pri.add_argument("--returns", type=str)
    pri.add_argument("--benchmark-csv", dest="benchmark", type=str)
    pri.add_argument("--win-rate", type=float)
    pri.add_argument("--avg-win", type=float)
    pri.add_argument("--avg-loss", type=float)
    pri.set_defaults(handler=_cmd_risk)

    # ── strategy ──
    pst = sub.add_parser("strategy", help="策略管理")
    pst.add_argument("--list", action="store_true")
    pst.add_argument("--run", type=str)
    pst.add_argument("--name", type=str)
    pst.add_argument("--symbols", type=str)
    pst.add_argument("--start", type=str)
    pst.add_argument("--end", type=str)
    pst.set_defaults(handler=_cmd_strategy)

    # ── stability (P2) ──
    pstb = sub.add_parser("stability", help="多年滚动IC_IR稳定性分析")
    pstb.set_defaults(handler=_cmd_stability)
