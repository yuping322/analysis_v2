"""Portfolio domain — portfolio analysis, optimization, risk management, strategy."""

import argparse
import json
import logging

import pandas as pd

from ._utils import _print_table

logger = logging.getLogger(__name__)


def _cmd_optimize(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import (
        mean_variance_optimization,
        risk_parity_optimization,
        black_litterman_optimization,
        compute_efficient_frontier,
        OptimizationConstraints,
    )

    import pandas as pd

    returns = pd.read_csv(args.returns) if args.returns else None
    cov = pd.read_csv(args.covariance) if args.covariance else None

    constraints = OptimizationConstraints() if not args.constraints else OptimizationConstraints.from_dict(
        json.loads(args.constraints)
    )

    method_map = {
        "mean_variance": mean_variance_optimization,
        "risk_parity": risk_parity_optimization,
        "black_litterman": black_litterman_optimization,
    }
    func = method_map.get(args.method, mean_variance_optimization)
    result = func(returns=returns, cov=cov, constraints=constraints)

    if args.json:
        print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
    else:
        print(f"\n=== Optimization Result ({args.method}) ===")
        if hasattr(result, "weights"):
            df = pd.DataFrame(
                [{"asset": k, "weight": v} for k, v in result.weights.items()]
            )
            _print_table(df)
        print(result)
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import (
        calculate_industry_exposure,
        calculate_factor_exposure,
        calculate_concentration,
        calculate_diversification_metrics,
    )

    import pandas as pd

    holdings = pd.read_csv(args.holdings)

    if args.industry:
        result = calculate_industry_exposure(holdings)
    elif args.factor:
        result = calculate_factor_exposure(holdings)
    elif args.concentration:
        result = calculate_concentration(holdings)
    elif args.diversification:
        result = calculate_diversification_metrics(holdings)
    else:
        result = calculate_diversification_metrics(holdings)

    if args.json:
        print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
    else:
        print(f"\n=== Portfolio Analysis ===")
        if isinstance(result, pd.DataFrame):
            _print_table(result)
        else:
            print(result)
    return 0


def _cmd_decompose(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import decompose_risk, factor_risk_decomposition, run_stress_test

    import pandas as pd

    holdings = pd.read_csv(args.holdings)

    if args.stress:
        result = run_stress_test(holdings, scenario=args.scenario)
    elif args.factor:
        result = factor_risk_decomposition(holdings)
    else:
        result = decompose_risk(holdings)

    if args.json:
        print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
    else:
        print(f"\n=== Risk Decomposition ===")
        print(result)
    return 0


def _cmd_risk(args: argparse.Namespace) -> int:
    from analysis_v2.risk import (
        compute_volatility_summary,
        compute_drawdown,
        compute_max_drawdown,
        kelly_criterion,
        calculate_benchmark_comparison,
    )
    from analysis_v2.backtesting.risk_drawdown import calculate_ulcer_index

    import pandas as pd

    if args.type == "volatility":
        returns = pd.read_csv(args.returns)
        result = compute_volatility_summary(returns)
    elif args.type == "drawdown":
        returns = pd.read_csv(args.returns)
        result = compute_max_drawdown(returns)
        ulcer = calculate_ulcer_index(returns)
        print(f"  Ulcer Index: {ulcer:.4f}")
    elif args.type == "size":
        result = kelly_criterion(
            win_rate=args.win_rate, avg_win=args.avg_win, avg_loss=args.avg_loss
        )
    elif args.type == "benchmark":
        returns = pd.read_csv(args.returns)
        benchmark = pd.read_csv(args.benchmark)
        result = calculate_benchmark_comparison(returns, benchmark)
    else:
        returns = pd.read_csv(args.returns)
        result = compute_volatility_summary(returns)

    if args.json:
        print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
    else:
        print(f"\n=== Risk Analysis ({args.type}) ===")
        if isinstance(result, dict):
            for k, v in result.items():
                print(f"  {k}: {v}")
        else:
            print(result)
    return 0


def _cmd_strategy(args: argparse.Namespace) -> int:
    if args.list:
        from analysis_v2.strategies import StrategyRegistry

        strategies = StrategyRegistry.list_all()
        if args.json:
            print(json.dumps([s.to_dict() if hasattr(s, "to_dict") else {"name": s} for s in strategies], indent=2))
        else:
            print(f"\nAvailable strategies ({len(strategies)}):")
            for s in strategies:
                name = s.name if hasattr(s, "name") else str(s)
                desc = getattr(s, "description", "")
                print(f"  - {name}: {desc}")
        return 0

    if args.run:
        from analysis_v2.strategies import StrategyRegistry
        from analysis_v2.data import _ensure_initialized

        _ensure_initialized()
        symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None

        strategy_cls = StrategyRegistry.get(args.name)
        strategy = strategy_cls(symbols=symbols, start=args.start, end=args.end)
        result = strategy.run()

        if args.json:
            print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
        else:
            print(f"\n=== Strategy: {args.name} ===")
            if hasattr(result, "metrics"):
                for k, v in result.metrics.items():
                    print(f"  {k}: {v}")
            else:
                print(result)
        return 0

    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("portfolio", help="组合域：组合优化/分析/风控/策略")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    # optimize
    po = sub.add_parser("optimize", help="组合权重优化")
    po.add_argument("--method", type=str, default="mean_variance",
                    choices=["mean_variance", "risk_parity", "black_litterman"],
                    help="优化方法")
    po.add_argument("--returns", type=str, help="收益率 CSV 文件路径")
    po.add_argument("--covariance", type=str, help="协方差 CSV 文件路径")
    po.add_argument("--constraints", type=str, help="约束条件 JSON")
    po.set_defaults(handler=_cmd_optimize)

    # analyze
    pa = sub.add_parser("analyze", help="组合分析")
    pa.add_argument("--holdings", type=str, required=True, help="持仓 CSV 文件路径")
    pa.add_argument("--industry", action="store_true", help="行业暴露分析")
    pa.add_argument("--factor", action="store_true", help="因子暴露分析")
    pa.add_argument("--concentration", action="store_true", help="集中度分析")
    pa.add_argument("--diversification", action="store_true", help="分散度分析")
    pa.set_defaults(handler=_cmd_analyze)

    # decompose
    pdec = sub.add_parser("decompose", help="风险分解")
    pdec.add_argument("--holdings", type=str, required=True, help="持仓 CSV 文件路径")
    pdec.add_argument("--factor", action="store_true", help="因子风险分解")
    pdec.add_argument("--stress", action="store_true", help="压力测试")
    pdec.add_argument("--scenario", type=str, default="crash", help="压力场景")
    pdec.set_defaults(handler=_cmd_decompose)

    # risk
    pr = sub.add_parser("risk", help="风险管理")
    pr.add_argument("type", choices=["volatility", "drawdown", "size", "benchmark"], help="风险分析类型")
    pr.add_argument("--returns", type=str, help="收益率 CSV 文件路径")
    pr.add_argument("--benchmark", type=str, help="基准收益率 CSV 文件路径")
    pr.add_argument("--win-rate", type=float, help="胜率 (for Kelly)")
    pr.add_argument("--avg-win", type=float, help="平均盈利 (for Kelly)")
    pr.add_argument("--avg-loss", type=float, help="平均亏损 (for Kelly)")
    pr.set_defaults(handler=_cmd_risk)

    # strategy
    pst = sub.add_parser("strategy", help="策略管理")
    pst.add_argument("--list", action="store_true", help="列出可用策略")
    pst.add_argument("--run", type=str, help="运行策略 (策略名称)")
    pst.add_argument("--name", type=str, help="策略名称")
    pst.add_argument("--symbols", type=str, help="股票代码，逗号分隔")
    pst.add_argument("--start", type=str, help="起始日期")
    pst.add_argument("--end", type=str, help="截止日期")
    pst.set_defaults(handler=_cmd_strategy)
