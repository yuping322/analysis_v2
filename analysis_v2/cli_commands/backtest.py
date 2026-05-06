"""Backtest domain — single factor, batch, compare, walk-forward."""

import argparse
import json
import logging
from pathlib import Path

from ._utils import _print_table

logger = logging.getLogger(__name__)


def _cmd_single(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.factors import FactorAPI
    from analysis_v2.data import get_stock_daily
    import pandas as pd

    factor_name = args.factor
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        api = FactorAPI()
        symbols_list = None
        if args.symbols:
            symbols_list = [s.strip() for s in args.symbols.split(",")]
        start = args.start or "2024-01-01"
        end = args.end or "2025-12-31"

        logger.info("Loading factor '%s' from %s to %s", factor_name, start, end)
        factor_result = api.get_factors(
            securities=symbols_list,
            factors=[factor_name],
            start_date=start,
            end_date=end,
        )
        factor_data = factor_result.get(factor_name)

        logger.info("Loading OHLCV data")
        symbols = symbols_list or []
        close_dfs = []
        for sym in symbols:
            df = get_stock_daily(sym, start_date=start, end_date=end)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))

        ohlcv = pd.concat(close_dfs, axis=1).dropna(how="all") if close_dfs else pd.DataFrame()

        benchmark = None
        if args.benchmark and args.benchmark.lower() != "none":
            try:
                from analysis_v2.data import get_index_daily

                bm = get_index_daily(args.benchmark, start, end)
                if bm is not None and not bm.empty and "close" in bm.columns:
                    benchmark = bm["close"].pct_change().dropna()
            except Exception as e:
                logger.warning("Failed to load benchmark %s: %s", args.benchmark, e)

        logger.info("Running backtest...")
        result = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor_data,
            factor_name=factor_name,
            initial_capital=args.capital,
            commission=args.commission,
            n_quantiles=args.n_quantiles,
            direction=args.direction,
            benchmark=benchmark,
        )

        json_path = output_dir / f"{factor_name}_result.json"
        result.save(str(json_path))
        logger.info("Saved result to %s", json_path)

        md_path = output_dir / f"{factor_name}_report.md"
        from analysis_v2.visualization.markdown_report import MarkdownReportGenerator

        report = MarkdownReportGenerator(result)
        report.add_overview()
        report.add_benchmark_comparison()
        report.add_period_breakdown()
        report.add_risk_metrics()
        if result.trade_analysis:
            report.add_trade_analysis()
        report.save(str(md_path))
        logger.info("Saved report to %s", md_path)

        if args.json:
            print(result.to_json() if hasattr(result, "to_json") else json.dumps(result.to_dict(), indent=2))
        else:
            print(f"\n=== Backtest Result: {factor_name} ===")
            print(f"  Total Return:    {result.total_return:.2%}")
            print(f"  Annual Return:   {result.annual_return:.2%}")
            print(f"  Sharpe Ratio:    {result.sharpe_ratio:.3f}")
            print(f"  Max Drawdown:    {result.max_drawdown:.2%}")
            print(f"  Win Rate:        {result.win_rate:.2%}")
            print(f"  Total Trades:    {result.trades}")
            if result.benchmark_returns is not None:
                print(f"  Alpha:           {result.alpha:.4f}")
                print(f"  Beta:            {result.beta:.3f}")
                print(f"  Info Ratio:      {result.information_ratio:.3f}")
            if result.trade_analysis:
                print(f"  Avg Holding:     {result.trade_analysis.get('avg_holding_days', 0):.1f} days")
            print(f"  Output:          {output_dir}/")
        return 0

    except Exception as e:
        logger.error("Backtest failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _cmd_batch(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import run_batch_backtest

    factors = [f.strip() for f in args.factors.split(",")]
    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None

    result = run_batch_backtest(
        factors=factors,
        symbols=symbols,
        start=args.start or "2024-01-01",
        end=args.end or "2025-12-31",
        n_quantiles=args.n_quantiles,
        direction=args.direction,
    )

    if args.json:
        print(result.to_json() if hasattr(result, "to_json") else json.dumps(result.to_dict(), indent=2))
    else:
        for name, bt_result in result.items():
            print(f"\n=== {name} ===")
            print(f"  Total Return:  {bt_result.total_return:.2%}")
            print(f"  Sharpe Ratio:  {bt_result.sharpe_ratio:.3f}")
            print(f"  Max Drawdown:  {bt_result.max_drawdown:.2%}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import compare_strategies, strategies_to_dataframe

    results = compare_strategies(
        factor_names=[args.factor1, args.factor2],
        symbols=[s.strip() for s in args.symbols.split(",")] if args.symbols else None,
        start=args.start or "2024-01-01",
        end=args.end or "2025-12-31",
    )

    df = strategies_to_dataframe(results)
    if args.json:
        print(df.to_json(orient="records", indent=2))
    else:
        print("\n=== Strategy Comparison ===")
        _print_table(df)
    return 0


def _cmd_walk_forward(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting.walk_forward import run_walk_forward

    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None

    result = run_walk_forward(
        factor_name=args.factor,
        symbols=symbols,
        train_months=args.train,
        test_months=args.test,
        start=args.start or "2020-01-01",
        end=args.end or "2025-12-31",
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(f"\n=== Walk-Forward: {args.factor} ===")
        print(f"  Avg Train Sharpe: {result.avg_train_sharpe:.3f}")
        print(f"  Avg Test Sharpe:  {result.avg_test_sharpe:.3f}")
        print(f"  IC Mean:          {result.ic_mean:.4f}")
        print(f"  IC IR:            {result.ic_ir:.3f}")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("backtest", help="回测相关：单因子/批量/对比/步进优化")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    # single
    ps = sub.add_parser("single", help="单因子回测")
    ps.add_argument("--factor", type=str, required=True, help="因子名称")
    ps.add_argument("--symbols", type=str, help="股票代码文件或逗号分隔列表")
    ps.add_argument("--start", type=str, help="起始日期 YYYY-MM-DD")
    ps.add_argument("--end", type=str, help="截止日期 YYYY-MM-DD")
    ps.add_argument("--benchmark", type=str, default="000300.SH", help="基准指数代码")
    ps.add_argument("--n-quantiles", type=int, default=5, help="分位数数量")
    ps.add_argument("--direction", type=str, default="long", choices=["long", "short", "both"], help="交易方向")
    ps.add_argument("--commission", type=float, default=0.0003, help="手续费率")
    ps.add_argument("--capital", type=float, default=1_000_000, help="初始资金")
    ps.add_argument("--output-dir", type=str, default="backtest_results", help="输出目录")
    ps.set_defaults(handler=_cmd_single)

    # batch
    pb = sub.add_parser("batch", help="批量回测多个因子")
    pb.add_argument("--factors", type=str, required=True, help="因子名称，逗号分隔")
    pb.add_argument("--symbols", type=str, help="股票代码，逗号分隔")
    pb.add_argument("--start", type=str, help="起始日期")
    pb.add_argument("--end", type=str, help="截止日期")
    pb.add_argument("--n-quantiles", type=int, default=5)
    pb.add_argument("--direction", type=str, default="long", choices=["long", "short", "both"])
    pb.set_defaults(handler=_cmd_batch)

    # compare
    pcomp = sub.add_parser("compare", help="因子回测结果对比")
    pcomp.add_argument("--factor1", type=str, required=True, help="因子1")
    pcomp.add_argument("--factor2", type=str, required=True, help="因子2")
    pcomp.add_argument("--symbols", type=str, help="股票代码，逗号分隔")
    pcomp.add_argument("--start", type=str, help="起始日期")
    pcomp.add_argument("--end", type=str, help="截止日期")
    pcomp.set_defaults(handler=_cmd_compare)

    # walk-forward
    pw = sub.add_parser("walk-forward", help="步进优化回测")
    pw.add_argument("--factor", type=str, required=True, help="因子名称")
    pw.add_argument("--symbols", type=str, help="股票代码，逗号分隔")
    pw.add_argument("--train", type=int, default=24, help="训练窗口月数")
    pw.add_argument("--test", type=int, default=6, help="测试窗口月数")
    pw.add_argument("--start", type=str, help="起始日期")
    pw.add_argument("--end", type=str, help="截止日期")
    pw.set_defaults(handler=_cmd_walk_forward)
