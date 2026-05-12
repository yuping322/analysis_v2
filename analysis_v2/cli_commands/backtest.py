"""Backtest domain — backtesting, portfolio optimization, risk analysis, strategy management."""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import pandas as pd

from analysis_v2.data import get_index_components  # noqa: E402, PLC0415

from analysis_v2.core.config import (
    DEFAULT_BACKTEST_END,
    DEFAULT_EARLIEST_DATE,
    DEFAULT_RECOMPUTE_START,
    TEMP_BACKTEST_DIR,
)

from ._utils import _print_table

logger = logging.getLogger(__name__)

# ── Symbol loading helpers ────────────────────────────────────────────────────


# Index codes: 000xxx.SH (CSI series) or 399xxx.SZ (SZSE indices)
_INDEX_CODE_RE = re.compile(r"^(000\d{3}\.SH|399\d{3}\.SZ)$")


def _load_symbols_from_source(
    source: str | None,
    project_root: Path,
    date: str | None = None,
) -> list[str] | None:
    """Resolve a --pool / --symbols argument into a list of stock symbols.

    Resolution order:
      1. ``source is None``               → ``all_symbols.txt`` (default universe)
      2. ``source matches index pattern`` → ``get_index_components(index_code, date)``
         (matches: ``000xxx.SH`` or ``399xxx.SZ``)
      3. ``source is an existing file``   → one symbol per line, stripped
      4. ``source is a comma-list``       → split by comma
      5. Otherwise                       → treat as bare single stock symbol

    Returns None only when no symbols could be resolved at all.
    """
    symbols: list[str] | None = None
    reason = ""

    # None → default all_symbols.txt
    if source is None:
        path = project_root / "analysis_v2" / "core" / "all_symbols.txt"
        if not path.exists():
            path = project_root / "core" / "all_symbols.txt"
        if path.exists():
            symbols = [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            reason = f"all_symbols.txt ({len(symbols)} symbols)"
        else:
            print(f"Warning: all_symbols.txt not found at {path}")
            return None

    # Index code (e.g. 000300.SH, 000905.SH) — try to fetch constituents
    elif _INDEX_CODE_RE.match(source):
        try:
            raw = get_index_components(source, date or "")  # type: ignore[name-defined]
            if raw:
                # Raw codes have no market suffix; 6xxxxx → .SH, rest → .SZ
                symbols = [
                    f"{sym}.SH" if sym.startswith("6") else f"{sym}.SZ" for sym in raw
                ]
                reason = f"index {source} constituents ({len(symbols)} symbols)"
            else:
                # Index lookup empty → fall back to single-stock bare symbol
                symbols = [source]
                reason = f"single symbol ({source})"
        except (ImportError, LookupError, OSError) as exc:
            print(f"Warning: get_index_components('{source}') failed: {exc}")
            symbols = [source]
            reason = f"single symbol ({source})"

    # Comma-separated list
    elif "," in source:
        symbols = [s.strip() for s in source.split(",") if s.strip()]
        reason = f"--symbols comma-list ({len(symbols)} symbols)"

    # File path
    else:
        p = Path(source)
        if p.exists() and p.is_file():
            symbols = [
                line.strip()
                for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            reason = f"{p} ({len(symbols)} symbols)"
        else:
            # Bare single stock symbol
            symbols = [source]
            reason = f"single symbol ({source})"

    if symbols:
        print(f"Universe: {reason}")
    return symbols


# ═══ Backtest ═══════════════════════════════════════════════


def _cmd_backtest_single(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.data import get_index_daily, get_stock_daily
    from analysis_v2.factors import FactorAPI

    proj_root = Path(__file__).parent.parent.parent
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = proj_root / "data_cache" / "temp" / "backtest"
    if not output_dir.is_absolute():
        output_dir = proj_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        api = FactorAPI()

        # Resolve universe: explicit --symbols > --pool > all_symbols.txt
        end = args.end or DEFAULT_BACKTEST_END
        if not args.symbols and not args.pool:
            # Use default universe (all_symbols.txt)
            symbols = _load_symbols_from_source(None, proj_root)
        elif args.symbols and not args.pool:
            symbols = _load_symbols_from_source(args.symbols, proj_root)
        else:
            # --pool takes precedence when explicitly set
            symbols = _load_symbols_from_source(args.pool, proj_root, date=end)

        if not symbols:
            print("Error: no symbols in universe (check --pool / --symbols)")
            return 1

        start, end = (
            args.start or DEFAULT_EARLIEST_DATE,
            args.end or DEFAULT_BACKTEST_END,
        )
        factor_data = api.get_factors(
            securities=symbols, factors=[args.factor], start_date=start, end_date=end
        ).data[args.factor]
        close_dfs = []
        for sym in symbols:
            df = get_stock_daily(sym, start_date=start, end_date=end)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        benchmark = None
        if args.benchmark and args.benchmark.lower() != "none":
            bm = get_index_daily(args.benchmark, start, end)
            if bm is not None and not bm.empty and "close" in bm.columns:
                benchmark = bm["close"].pct_change().dropna()
        result = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor_data,
            factor_name=args.factor,
            initial_capital=args.capital,
            commission=args.commission,
            n_quantiles=args.n_quantiles,
            direction=args.direction,
            benchmark=benchmark,
        )
        result.save(str(output_dir / f"{args.factor}_result.json"))
        returns_csv_path = output_dir / f"{args.factor}_returns.csv"
        equity = pd.Series(result.equity_curve)
        if len(equity) > 1:
            rets = equity.pct_change().dropna()
            rets.to_csv(str(returns_csv_path), index=True, header=["return"])
            print(f"  Saved returns: {returns_csv_path}")
        from analysis_v2.visualization.markdown_report import MarkdownReportGenerator

        report = MarkdownReportGenerator(result)
        report.add_overview().add_benchmark_comparison().add_period_breakdown().add_risk_metrics()
        if result.trade_analysis:
            report.add_trade_analysis()
        report.save(str(output_dir / f"{args.factor}_report.md"))
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(
                f"\n=== {args.factor} ===\n  Return: {result.total_return:.2%}  Sharpe: {result.sharpe_ratio:.3f}  DD: {result.max_drawdown:.2%}\n  Output: {output_dir}/"
            )
        return 0
    except Exception as e:
        logger.error("Backtest failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _cmd_backtest_batch(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.data import get_stock_daily
    from analysis_v2.factors import FactorAPI

    proj_root = Path(__file__).parent.parent.parent
    factors = [f.strip() for f in args.factors.split(",")]

    # Resolve universe: explicit --symbols > --pool > all_symbols.txt
    end = args.end or DEFAULT_BACKTEST_END
    if not args.symbols and not args.pool:
        symbols = _load_symbols_from_source(None, proj_root)
    elif args.symbols and not args.pool:
        symbols = _load_symbols_from_source(args.symbols, proj_root)
    else:
        symbols = _load_symbols_from_source(args.pool, proj_root, date=end)

    if not symbols:
        print("Error: no symbols in universe (check --pool / --symbols)")
        return 1

    start = args.start or DEFAULT_EARLIEST_DATE
    try:
        api = FactorAPI()
        result = api.get_factors(
            securities=symbols, factors=factors, start_date=start, end_date=end
        )
        ohlcv_cache: dict[str, pd.DataFrame] = {}
        close_dfs = []
        for sym in symbols:
            if sym in ohlcv_cache:
                df = ohlcv_cache[sym]
            else:
                df = get_stock_daily(sym, start_date=start, end_date=end)
                ohlcv_cache[sym] = df
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        results = {}
        for f in factors:
            if f in result.data:
                r = single_factor_backtest(
                    ohlcv=ohlcv,
                    factor=result.data[f],
                    factor_name=f,
                    n_quantiles=args.n_quantiles,
                    direction=args.direction,
                    bootstrap_samples=100,
                )
                results[f] = r
        if args.json:
            print(json.dumps({k: v.to_dict() for k, v in results.items()}, indent=2))
        else:
            for name, r in results.items():
                print(
                    f"\n=== {name} ===  Return: {r.total_return:.2%}  Sharpe: {r.sharpe_ratio:.3f}  DD: {r.max_drawdown:.2%}"
                )
        return 0
    except Exception as e:
        logger.error("Batch backtest failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _cmd_backtest_compare(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import compare_strategies, strategies_to_dataframe
    from analysis_v2.data import get_stock_daily
    from analysis_v2.factors import FactorAPI

    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    factor_names = [args.factor1, args.factor2]
    start, end = args.start or DEFAULT_EARLIEST_DATE, args.end or DEFAULT_BACKTEST_END
    try:
        api = FactorAPI()
        result = api.get_factors(
            securities=symbols, factors=factor_names, start_date=start, end_date=end
        )
        close_dfs = []
        for sym in symbols or []:
            df = get_stock_daily(sym, start_date=start, end_date=end)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        factors_dict = {
            name: result.data[name] for name in factor_names if name in result.data
        }
        strategies = {
            name: {"factor_names": [name], "direction": "long"} for name in factors_dict
        }
        results = compare_strategies(
            ohlcv=ohlcv,
            factors=factors_dict,
            strategies=strategies,
            bootstrap_samples=100,
        )
        df = strategies_to_dataframe(results)
        if args.json:
            print(df.to_json(orient="records", indent=2))
        else:
            print("\n=== Comparison ===")
            _print_table(df)
        return 0
    except Exception as e:
        logger.error("Compare backtest failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _cmd_backtest_walk_forward(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.backtesting.walk_forward import (
        WalkForwardConfig,
        walk_forward_backtest,
    )
    from analysis_v2.data import get_stock_daily
    from analysis_v2.factors import FactorAPI

    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    start, end = args.start or DEFAULT_RECOMPUTE_START, args.end or DEFAULT_BACKTEST_END
    try:
        api = FactorAPI()
        result = api.get_factors(
            securities=symbols, factors=[args.factor], start_date=start, end_date=end
        )
        factor_data = result.data[args.factor]
        close_dfs = []
        for sym in symbols or []:
            df = get_stock_daily(sym, start_date=start, end_date=end)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        total_months = args.train + args.test
        if total_months <= 0:
            print("Error: --train + --test must be > 0")
            return 1
        config = WalkForwardConfig(
            n_windows=5,
            train_ratio=args.train / total_months,
            min_train_days=args.train * 21,
            min_test_days=args.test * 21,
            expanding=True,
        )
        wf_result = walk_forward_backtest(
            ohlcv,
            factor_data,
            config,
            single_factor_backtest,
            factor_name=args.factor,
            n_quantiles=5,
            direction="long",
        )
        if args.json:
            print(json.dumps(wf_result.__dict__, indent=2, default=str))
        else:
            print(
                f"\nWalk-Forward: {args.factor}  OOS Sharpe: {wf_result.avg_oos_sharpe:.3f}  OOS Return: {wf_result.avg_oos_return:.2%}  Stability: {wf_result.stability_score:.3f}"
            )
        return 0
    except Exception as e:
        logger.error("Walk-forward failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


# ═══ Portfolio ══════════════════════════════════════════════


def _cmd_optimize(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.backtesting import (
            OptimizationConstraints,
            black_litterman_optimization,
            compute_efficient_frontier,
            mean_variance_optimization,
            risk_parity_optimization,
        )

        if not args.returns:
            print("Error: --returns required (path to returns CSV, not factor name)")
            print("  Hint: Did you mean 'backtest' instead of 'backtest optimize'?")
            print("    backtest --factor <name> --symbols <syms> --output-dir <dir>")
            return 1
        try:
            returns = pd.read_csv(args.returns)
        except FileNotFoundError:
            print(f"Error: returns file not found: {args.returns}")
            return 1

        try:
            constraints = (
                OptimizationConstraints()
                if not args.constraints
                else OptimizationConstraints.from_dict(json.loads(args.constraints))
            )
        except json.JSONDecodeError as e:
            print(f"Error parsing constraints JSON: {e}")
            return 1

        method = args.method
        if method == "mean_variance":
            result = mean_variance_optimization(
                returns=returns, constraints=constraints
            )
        elif method == "risk_parity":
            result = risk_parity_optimization(returns=returns, constraints=constraints)
        elif method == "black_litterman":
            print(
                "Error: black_litterman requires --views and --view-confidences (via JSON or config)"
            )
            return 1
        else:
            result = mean_variance_optimization(
                returns=returns, constraints=constraints
            )
        if args.json:
            print(
                json.dumps(
                    result.to_dict() if hasattr(result, "to_dict") else result, indent=2
                )
            )
        elif hasattr(result, "weights"):
            _print_table(
                pd.DataFrame(
                    [{"asset": k, "weight": v} for k, v in result.weights.items()]
                )
            )
        else:
            print(result)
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
        from analysis_v2.backtesting import (
            calculate_concentration,
            calculate_diversification_metrics,
            calculate_factor_exposure,
            calculate_industry_exposure,
        )

        try:
            holdings = pd.read_csv(args.holdings)
        except FileNotFoundError:
            print(f"Error: holdings file not found: {args.holdings}")
            return 1
        if args.industry:
            result = calculate_industry_exposure(holdings)
        elif args.factor:
            result = calculate_factor_exposure(holdings)
        elif args.concentration:
            result = calculate_concentration(holdings)
        else:
            result = calculate_diversification_metrics(holdings)
        if args.json:
            print(
                json.dumps(
                    result.to_dict() if hasattr(result, "to_dict") else result, indent=2
                )
            )
        else:
            print("\n=== Analysis ===")
            _print_table(result) if isinstance(result, pd.DataFrame) else print(result)
        return 0
    except ImportError as e:
        print(f"Error: backtesting module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Analysis failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_risk(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import (
        calculate_benchmark_comparison,
        compute_max_drawdown,
        compute_volatility_from_prices,
        kelly_criterion,
    )
    from analysis_v2.backtesting.risk_drawdown import calculate_ulcer_index

    def _load_csv(path, label="file"):
        try:
            return pd.read_csv(path)
        except FileNotFoundError:
            print(f"Error: {label} not found: {path}")
            return None
        except Exception as e:
            print(f"Error loading {label} from {path}: {e}")
            return None

    def _load_returns(path):
        p = Path(path)
        if not p.exists():
            print(f"Error: returns file not found: {path}")
            return None
        suffix = p.suffix.lower()
        if suffix == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                eq = pd.Series(data.get("equity_curve", []))
                if len(eq) > 1:
                    rets = eq.pct_change().dropna()
                    rets.index.name = "date"
                    return rets.reset_index(drop=True)
                print("Error: JSON file has no usable equity_curve data")
                return None
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Error reading JSON returns from {path}: {e}")
                return None
        elif suffix == ".csv":
            rets = _load_csv(path, "returns file")
            if rets is None:
                return None
            col = rets.columns[0] if len(rets.columns) == 1 else "return"
            if col in rets.columns:
                return pd.Series(rets[col].dropna().values)
            return pd.Series(rets.iloc[:, 0].dropna().values)
        else:
            print(f"Error: unsupported returns file format: {suffix}")
            print("  Supported formats: .csv, .json")
            print(
                "  Hint: Run 'backtest run' first to generate a result JSON/returns CSV"
            )
            return None

    if args.type in ("volatility", "drawdown", "benchmark"):
        if not args.returns:
            print(f"Error: --returns required for risk type '{args.type}'")
            print("  Hint: Use 'backtest run --factor <name> --symbols <syms>' first")
            print(
                f"  Then pass the result JSON file: --returns {str(TEMP_BACKTEST_DIR / '<factor>_result.json')}"
            )
            print(
                f"  Or pass a returns CSV: --returns {str(TEMP_BACKTEST_DIR / '<factor>_returns.csv')}"
            )
            return 1
    if args.type == "benchmark" and not args.benchmark:
        print("Error: --benchmark-csv required for 'benchmark' risk type")
        return 1

    if args.type == "volatility":
        returns = _load_returns(args.returns)
        if returns is None:
            return 1
        prices = (1 + returns).cumprod()
        result = compute_volatility_from_prices(prices)
    elif args.type == "drawdown":
        returns = _load_returns(args.returns)
        if returns is None:
            return 1
        prices = (1 + returns).cumprod()
        result = compute_max_drawdown(prices)
        print(f"  Ulcer Index: {calculate_ulcer_index(prices):.4f}")
    elif args.type == "size":
        if args.win_rate is None or args.avg_win is None or args.avg_loss is None:
            print(
                "Error: --win-rate, --avg-win, --avg-loss required for 'size' risk type"
            )
            return 1
        result = kelly_criterion(
            win_rate=args.win_rate, avg_win=args.avg_win, avg_loss=args.avg_loss
        )
    elif args.type == "benchmark":
        returns = _load_returns(args.returns)
        if returns is None:
            return 1
        benchmark = _load_csv(args.benchmark, "benchmark file")
        if benchmark is None:
            return 1
        bench_col = benchmark.columns[0] if len(benchmark.columns) == 1 else "return"
        bench_series = pd.Series(benchmark[bench_col].dropna().values)
        result = calculate_benchmark_comparison(returns, bench_series)
    else:
        if args.returns:
            returns = _load_returns(args.returns)
        else:
            returns = pd.Series(dtype=float)
        if returns is None:
            return 1
        prices = (1 + returns).cumprod()
        result = compute_volatility_from_prices(prices)
    if args.json:
        print(
            json.dumps(
                result.to_dict() if hasattr(result, "to_dict") else result, indent=2
            )
        )
    elif isinstance(result, dict):
        for k, v in result.items():
            print(f"  {k}: {v}")
    else:
        print(result)
    return 0


def _cmd_strategy(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.data import _ensure_initialized
        from analysis_v2.mining import strategy_registry

        if args.list:
            strategies = strategy_registry.list()
            if args.json:
                print(
                    json.dumps(
                        [
                            s.to_dict() if hasattr(s, "to_dict") else {"name": s}
                            for s in strategies
                        ],
                        indent=2,
                    )
                )
            else:
                print(f"\nStrategies ({len(strategies)}):")
                for s in strategies:
                    print(f"  - {s.name if hasattr(s, 'name') else s}")
            return 0
        if args.run:
            _ensure_initialized()
            symbols = (
                [s.strip() for s in args.symbols.split(",")] if args.symbols else None
            )
            strategy = strategy_registry.get(args.name)(
                symbols=symbols, start=args.start, end=args.end
            )
            result = strategy.run()
            if args.json:
                print(
                    json.dumps(
                        result.to_dict() if hasattr(result, "to_dict") else result,
                        indent=2,
                    )
                )
            elif hasattr(result, "metrics"):
                for k, v in result.metrics.items():
                    print(f"  {k}: {v}")
            else:
                print(result)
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
    pr.add_argument(
        "--symbols", type=str, help="逗号分隔的股票代码，如 000001.SZ,600519.SH"
    )
    pr.add_argument(
        "--pool",
        type=str,
        help=(
            "股票池来源（省略则默认 all_symbols.txt）：\n"
            "  指数代码如 000300.SH → 自动获取成分股\n"
            "  文件路径 → 从文件加载（一行一个代码）\n"
            "  注：若 index_components 数据未就绪，降级为单symbol处理"
        ),
    )
    pr.add_argument("--start", type=str)
    pr.add_argument("--end", type=str)
    pr.add_argument("--benchmark", type=str, default="000300.SH")
    pr.add_argument("--n-quantiles", type=int, default=5)
    pr.add_argument(
        "--direction", type=str, default="long", choices=["long", "short", "both"]
    )
    pr.add_argument("--commission", type=float, default=0.0003)
    pr.add_argument("--capital", type=float, default=1_000_000)
    pr.add_argument("--output-dir", type=str, default=str(TEMP_BACKTEST_DIR))
    pr.set_defaults(handler=_cmd_backtest_single)

    # ── batch ──
    pb = sub.add_parser("batch", help="批量回测")
    pb.add_argument("--factors", type=str, required=True)
    pb.add_argument("--symbols", type=str, help="逗号分隔的股票代码")
    pb.add_argument(
        "--pool",
        type=str,
        help="股票池来源（省略则默认 all_symbols.txt，或直接传入指数代码如 000300.SH）",
    )
    pb.add_argument("--start", type=str)
    pb.add_argument("--end", type=str)
    pb.add_argument("--n-quantiles", type=int, default=5)
    pb.add_argument(
        "--direction", type=str, default="long", choices=["long", "short", "both"]
    )
    pb.set_defaults(handler=_cmd_backtest_batch)

    # ── compare ──
    pc = sub.add_parser("compare", help="因子对比")
    pc.add_argument("--factor1", type=str, required=True)
    pc.add_argument("--factor2", type=str, required=True)
    pc.add_argument("--symbols", type=str)
    pc.add_argument("--start", type=str)
    pc.add_argument("--end", type=str)
    pc.set_defaults(handler=_cmd_backtest_compare)

    # ── walk-forward ──
    pw = sub.add_parser("walk-forward", help="步进优化回测")
    pw.add_argument("--factor", type=str, required=True)
    pw.add_argument("--symbols", type=str)
    pw.add_argument("--train", type=int, default=24)
    pw.add_argument("--test", type=int, default=6)
    pw.add_argument("--start", type=str)
    pw.add_argument("--end", type=str)
    pw.set_defaults(handler=_cmd_backtest_walk_forward)

    # ── optimize ──
    po = sub.add_parser("optimize", help="组合优化")
    po.add_argument(
        "--method",
        default="mean_variance",
        choices=["mean_variance", "risk_parity", "black_litterman"],
    )
    po.add_argument("--returns", type=str)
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
    pst.add_argument("--run", type=str)
    pst.add_argument("--name", type=str)
    pst.add_argument("--symbols", type=str)
    pst.add_argument("--start", type=str)
    pst.add_argument("--end", type=str)
    pst.set_defaults(handler=_cmd_strategy)
