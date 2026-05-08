"""Backtest domain — backtesting, portfolio optimization, risk analysis, strategy management."""
from __future__ import annotations


import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from ._utils import _print_table

logger = logging.getLogger(__name__)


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
    if not args.symbols:
        print("Error: --symbols required (e.g. --symbols 000001.SZ,600519.SH)"); return 1
    symbols = [s.strip() for s in args.symbols.split(",")]
    start, end = args.start or "2024-01-01", args.end or "2025-12-31"
    try:
        api = FactorAPI()
        result = api.get_factors(securities=symbols, factors=factors, start_date=start, end_date=end)
        close_dfs = []
        for sym in symbols:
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

    if not args.symbols:
        print("Error: --symbols required (e.g. --symbols 000001.SZ,600519.SH)"); return 1
    symbols = [s.strip() for s in args.symbols.split(",")]
    factor_names = [args.factor1, args.factor2]
    start, end = args.start or "2024-01-01", args.end or "2025-12-31"
    try:
        api = FactorAPI()
        result = api.get_factors(securities=symbols, factors=factor_names, start_date=start, end_date=end)
        close_dfs = []
        for sym in symbols:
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

    if not args.symbols:
        print("Error: --symbols required (e.g. --symbols 000001.SZ,600519.SH)"); return 1
    symbols = [s.strip() for s in args.symbols.split(",")]
    start, end = args.start or "2020-01-01", args.end or "2025-12-31"
    try:
        api = FactorAPI()
        result = api.get_factors(securities=symbols, factors=[args.factor], start_date=start, end_date=end)
        factor_data = result.data[args.factor]
        close_dfs = []
        for sym in symbols:
            df = get_stock_daily(sym, start_date=start, end_date=end)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = pd.concat(close_dfs, axis=1).dropna(how="all") if close_dfs else pd.DataFrame()
        total_months = args.train + args.test
        if total_months <= 0:
            print("Error: --train + --test must be > 0"); return 1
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
    try:
        from analysis_v2.backtesting import mean_variance_optimization, risk_parity_optimization, \
            black_litterman_optimization, compute_efficient_frontier, OptimizationConstraints

        if not args.returns:
            print("Error: --returns required (path to returns CSV, not factor name)")
            print("  Hint: Did you mean 'backtest' instead of 'backtest optimize'?")
            print("    backtest --factor <name> --symbols <syms> --output-dir <dir>")
            return 1
        try:
            returns = pd.read_csv(args.returns)
        except FileNotFoundError:
            print(f"Error: returns file not found: {args.returns}"); return 1

        try:
            constraints = OptimizationConstraints() if not args.constraints else OptimizationConstraints.from_dict(json.loads(args.constraints))
        except json.JSONDecodeError as e:
            print(f"Error parsing constraints JSON: {e}"); return 1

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
    except ImportError as e:
        print(f"Error: backtesting module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Optimization failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_analyze(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.backtesting import calculate_industry_exposure, calculate_factor_exposure, \
            calculate_concentration, calculate_diversification_metrics
        try:
            holdings = pd.read_csv(args.holdings)
        except FileNotFoundError:
            print(f"Error: holdings file not found: {args.holdings}"); return 1
        if args.industry: result = calculate_industry_exposure(holdings)
        elif args.factor: result = calculate_factor_exposure(holdings)
        elif args.concentration: result = calculate_concentration(holdings)
        else: result = calculate_diversification_metrics(holdings)
        if args.json: print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
        else: print(f"\n=== Analysis ==="); _print_table(result) if isinstance(result, pd.DataFrame) else print(result)
        return 0
    except ImportError as e:
        print(f"Error: backtesting module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Analysis failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_risk(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import compute_volatility_summary, compute_drawdown, compute_max_drawdown, \
        kelly_criterion, calculate_benchmark_comparison
    from analysis_v2.backtesting.risk_drawdown import calculate_ulcer_index

    def _load_csv(path, label="file"):
        try:
            return pd.read_csv(path)
        except FileNotFoundError:
            print(f"Error: {label} not found: {path}")
            print(f"  Hint: Use 'backtest' command to generate returns, e.g.:")
            print(f"    analysis-v2 backtest --factor rsi_14 --symbols 000001.SZ --output-dir backtest_results/")
            print(f"  Then export returns with: analysis-v2 backtest result --extract-returns ...")
            return None

    if args.type in ("volatility", "drawdown", "benchmark"):
        if not args.returns:
            print(f"Error: --returns required for risk type '{args.type}'"); return 1
    if args.type == "benchmark" and not args.benchmark:
        print("Error: --benchmark-csv required for 'benchmark' risk type"); return 1

    if args.type == "volatility":
        returns = _load_csv(args.returns, "returns file")
        if returns is None: return 1
        result = compute_volatility_summary(returns)
    elif args.type == "drawdown":
        returns = _load_csv(args.returns, "returns file")
        if returns is None: return 1
        result = compute_max_drawdown(returns)
        print(f"  Ulcer Index: {calculate_ulcer_index(returns):.4f}")
    elif args.type == "size":
        if args.win_rate is None or args.avg_win is None or args.avg_loss is None:
            print("Error: --win-rate, --avg-win, --avg-loss required for 'size' risk type"); return 1
        result = kelly_criterion(win_rate=args.win_rate, avg_win=args.avg_win, avg_loss=args.avg_loss)
    elif args.type == "benchmark":
        returns = _load_csv(args.returns, "returns file")
        if returns is None: return 1
        benchmark = _load_csv(args.benchmark, "benchmark file")
        if benchmark is None: return 1
        result = calculate_benchmark_comparison(returns, benchmark)
    else:
        returns = _load_csv(args.returns, "returns file") if args.returns else pd.DataFrame()
        if returns is None: return 1
        result = compute_volatility_summary(returns)
    if args.json: print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
    else:
        if isinstance(result, dict):
            for k, v in result.items(): print(f"  {k}: {v}")
        else: print(result)
    return 0


def _cmd_strategy(args: argparse.Namespace) -> int:
    try:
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
    except ImportError as e:
        print(f"Error: strategy module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Strategy failed: %s", e)
        print(f"Error: {e}")
        return 1


# ═══ Register ═══════════════════════════════════════════════

def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("backtest", help="回测/组合/风控/策略")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p.add_argument("--verbose", action="store_true", help="详细日志")
    sub = p.add_subparsers(dest="action", required=True)

    # ── run ──
    pr = sub.add_parser("run", help="单因子回测")
    pr.add_argument("--factor", type=str, required=True)
    pr.add_argument("--symbols", type=str, required=True)
    pr.add_argument("--start", type=str)
    pr.add_argument("--end", type=str)
    pr.add_argument("--benchmark", type=str, default="000300.SH")
    pr.add_argument("--n-quantiles", type=int, default=5)
    pr.add_argument("--direction", type=str, default="long", choices=["long", "short", "both"])
    pr.add_argument("--commission", type=float, default=0.0003)
    pr.add_argument("--capital", type=float, default=1_000_000)
    pr.add_argument("--output-dir", type=str, default="backtest_results")
    pr.set_defaults(handler=_cmd_backtest_single)

    # ── batch ──
    pb = sub.add_parser("batch", help="批量回测")
    pb.add_argument("--factors", type=str, required=True)
    pb.add_argument("--symbols", type=str, required=True)
    pb.add_argument("--start", type=str)
    pb.add_argument("--end", type=str)
    pb.add_argument("--n-quantiles", type=int, default=5)
    pb.add_argument("--direction", type=str, default="long", choices=["long", "short", "both"])
    pb.set_defaults(handler=_cmd_backtest_batch)

    # ── compare ──
    pc = sub.add_parser("compare", help="因子对比")
    pc.add_argument("--factor1", type=str, required=True)
    pc.add_argument("--factor2", type=str, required=True)
    pc.add_argument("--symbols", type=str, required=True)
    pc.add_argument("--start", type=str)
    pc.add_argument("--end", type=str)
    pc.set_defaults(handler=_cmd_backtest_compare)

    # ── walk-forward ──
    pw = sub.add_parser("walk-forward", help="步进优化回测")
    pw.add_argument("--factor", type=str, required=True)
    pw.add_argument("--symbols", type=str, required=True)
    pw.add_argument("--train", type=int, default=24)
    pw.add_argument("--test", type=int, default=6)
    pw.add_argument("--start", type=str)
    pw.add_argument("--end", type=str)
    pw.set_defaults(handler=_cmd_backtest_walk_forward)

    # ── optimize ──
    po = sub.add_parser("optimize", help="组合优化")
    po.add_argument("--method", default="mean_variance", choices=["mean_variance", "risk_parity", "black_litterman"])
    po.add_argument("--returns", type=str, required=True)
    po.add_argument("--constraints", type=str)
    po.set_defaults(handler=_cmd_optimize)

    # ── analyze ──
    pa = sub.add_parser("analyze", help="组合分析")
    pa.add_argument("--holdings", type=str, required=True)
    pa.add_argument("--industry", action="store_true")
    pa.add_argument("--factor", action="store_true")
    pa.add_argument("--concentration", action="store_true")
    pa.add_argument("--diversification", action="store_true")
    pa.set_defaults(handler=_cmd_analyze)

    # ── risk ──
    prisk = sub.add_parser("risk", help="风控分析")
    prisk.add_argument("type", choices=["volatility", "drawdown", "size", "benchmark"])
    prisk.add_argument("--returns", type=str)
    prisk.add_argument("--benchmark-csv", dest="benchmark", type=str)
    prisk.add_argument("--win-rate", type=float)
    prisk.add_argument("--avg-win", type=float)
    prisk.add_argument("--avg-loss", type=float)
    prisk.set_defaults(handler=_cmd_risk)

    # ── strategy ──
    pst = sub.add_parser("strategy", help="策略管理")
    pst.add_argument("--list", action="store_true")
    pst.add_argument("--run", action="store_true")
    pst.add_argument("--name", type=str)
    pst.add_argument("--symbols", type=str)
    pst.add_argument("--start", type=str)
    pst.add_argument("--end", type=str)
    pst.set_defaults(handler=_cmd_strategy)
