#!/usr/bin/env python3
"""
analysis_v2 CLI - 因子读取与分析命令行工具

Usage:
    python -m analysis_v2.cli list
    python -m analysis_v2.cli cache --status          # 查看缓存概览
    python -m analysis_v2.cli cache --status --date 2026-04-25
    python -m analysis_v2.cli cache --date 2026-04-25
    python -m analysis_v2.cli api --symbols 000001.SZ --factors ma_5,rsi_14
    python -m analysis_v2.cli series --name ma_5 --symbol 000001.SZ

    # 添加 --json 获取大模型友好格式
    python -m analysis_v2.cli cache --status --json
    python -m analysis_v2.cli list --json
    python -m analysis_v2.cli cache --date 2026-04-25 --json

    # evaluate - 因子评估 (替代 run_factor_evaluation.py)
    python -m analysis_v2.cli evaluate                          # 全量评估
    python -m analysis_v2.cli evaluate --factors ma_5,rsi_14   # 指定因子
    python -m analysis_v2.cli evaluate --output html --workers 8
    python -m analysis_v2.cli evaluate --quick                  # 快速模式
"""

import argparse
import json
import logging
import sys
import unicodedata
from typing import Any, List, Optional

import pandas as pd

from .core.config import DEFAULT_COUNT, FACTOR_CACHE_DIR, LOG_FORMAT, LOG_LEVEL
from .evaluation.cli.cmd_evaluate import cmd_evaluate


def _display_width(s: str) -> int:
    """计算字符串在终端中的显示宽度（CJK字符算2格）"""
    width = 0
    for ch in s:
        if unicodedata.east_asian_width(ch) in ("F", "W", "A"):
            width += 2
        else:
            width += 1
    return width


def _print_table(df: pd.DataFrame) -> None:
    """打印对齐的表格（正确处理CJK字符宽度）"""
    cols = list(df.columns)
    col_widths = [_display_width(c) for c in cols]
    rows = [[str(v) for v in row] for row in df.values]
    for row in rows:
        for i, cell in enumerate(row):
            w = _display_width(cell)
            if w > col_widths[i]:
                col_widths[i] = w

    def _pad(s: str, width: int) -> str:
        dw = _display_width(s)
        return s + " " * max(0, width - dw)

    header = "  ".join(_pad(cols[i], col_widths[i]) for i in range(len(cols)))
    print(header)
    print("  ".join("-" * col_widths[i] for i in range(len(cols))))
    for row in rows:
        print("  ".join(_pad(row[i], col_widths[i]) for i in range(len(cols))))

logger = logging.getLogger("cli")


def _init() -> None:
    """初始化数据源"""
    try:
        from analysis_v2.data import init_data_source
        init_data_source()
        logger.info("Data source initialized")
    except Exception as e:
        logger.warning("Failed to init data source: %s", e)


def list_available_factors(category: Optional[str] = None) -> pd.DataFrame:
    from analysis_v2.factors.api.core import FactorAPI
    api = FactorAPI()
    df = api.get_all_factors()
    if category and not df.empty:
        df = df[df["category"] == category]
        df = df.reset_index(drop=True)
    return df


def list_categories() -> List[str]:
    from analysis_v2.factors import FactorRegistry
    return FactorRegistry.list_categories()


def read_cached_factors(
    date: str,
    symbols: Optional[List[str]] = None,
    factors: Optional[List[str]] = None,
) -> pd.DataFrame:
    from analysis_v2.core.cache import FactorStore
    store = FactorStore(FACTOR_CACHE_DIR)
    if not store.exists(date):
        logger.warning("No cached factors for date=%s", date)
        return pd.DataFrame()
    meta = store.read_meta(date)
    logger.info("Cache meta for %s: %s", date, meta)
    return store.read(date, "factors", symbols=symbols, factors=factors)


def get_cache_status(date: Optional[str] = None) -> pd.DataFrame:
    """获取缓存数据概览
    
    Args:
        date: 可选，指定日期筛选
        
    Returns:
        DataFrame with columns: date, symbols, factors, size_kb, status
    """
    from analysis_v2.core.cache import FactorStore
    store = FactorStore(FACTOR_CACHE_DIR)
    dates = store.list_dates()
    if not dates:
        return pd.DataFrame()
    
    if date:
        dates = [d for d in dates if d == date]
    
    records = []
    for d in dates:
        meta = store.read_meta(d)
        parquet_path = store._date_dir(d) / "factors.parquet"
        size_kb = parquet_path.stat().st_size / 1024 if parquet_path.exists() else 0
        
        records.append({
            "date": d,
            "symbols": meta.get("symbol_count", 0) if meta else 0,
            "factors": meta.get("factor_count", 0) if meta else 0,
            "size_kb": round(size_kb, 1),
            "status": meta.get("status", "unknown") if meta else "unknown",
        })
    
    return pd.DataFrame(records)


def read_cached_range(
    start: str,
    end: str,
    symbols: Optional[List[str]] = None,
) -> pd.DataFrame:
    from analysis_v2.core.cache import FactorStore
    store = FactorStore(FACTOR_CACHE_DIR)
    dates = store.list_dates()
    if not dates:
        logger.warning("No cached data available")
        return pd.DataFrame()
    available = [d for d in dates if start <= d <= end]
    if not available:
        logger.warning("No data in range %s ~ %s", start, end)
        return pd.DataFrame()
    return store.read_range(start, end, "factors", symbols=symbols)


def read_single_factor(
    factor_name: str,
    symbol: str,
    end_date: Optional[str] = None,
    count: int = DEFAULT_COUNT,
) -> pd.DataFrame:
    from analysis_v2.factors import FactorRegistry
    _init()
    factor = FactorRegistry.get(factor_name)
    if factor is None:
        logger.error("Factor '%s' not found", factor_name)
        similar = [f for f in FactorRegistry.list_factors() if factor_name.lower() in f.lower()]
        if similar:
            logger.info("Similar factors: %s", similar)
        return pd.DataFrame()
    logger.info("Factor: %s | Category: %s | Description: %s", factor.name, factor.category, factor.description)
    try:
        result = factor.compute(symbol=symbol, end_date=end_date, count=count)
    except Exception as e:
        logger.error("Compute failed: %s", e)
        return pd.DataFrame()
    if isinstance(result, pd.Series):
        result = result.to_frame(factor.name)
    return result


def read_factors_by_api(
    securities: List[str],
    factors: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    count: Optional[int] = None,
    winsorize: bool = False,
    standardize: bool = False,
) -> Any:
    from analysis_v2.factors import FactorAPI
    _init()
    api = FactorAPI()
    return api.get_factors(
        securities=securities,
        factors=factors,
        start_date=start_date,
        end_date=end_date,
        count=count,
        winsorize=winsorize,
        standardize=standardize,
    )


def _to_json(result: Any) -> str:
    """转换为大模型友好的 JSON 格式"""
    from analysis_v2.factors.api.result import FactorResult
    if isinstance(result, pd.DataFrame):
        return result.reset_index().to_json(orient="records", indent=2, date_format="iso")
    if isinstance(result, FactorResult):
        out = {}
        df_wide = result.to_wide()
        if not df_wide.empty:
            out["wide"] = df_wide.reset_index().to_dict(orient="records")
        df_long = result.to_long()
        if not df_long.empty:
            out["long"] = df_long.to_dict(orient="records")
        summary = result.summary()
        if summary is not None and not summary.empty:
            out["summary"] = summary.to_dict(orient="records")
        return json.dumps(out, indent=2, ensure_ascii=False)
    if isinstance(result, pd.Series):
        return result.to_frame().reset_index().to_json(orient="records", indent=2, date_format="iso")
    return json.dumps(result, indent=2, ensure_ascii=False, default=str)


def _to_human(result: Any, title: str = "Result") -> None:
    """格式化打印人可读结果"""
    from analysis_v2.factors.api.result import FactorResult
    print(f"\n{'=' * 60}")
    print(f" {title}")
    print(f"{'=' * 60}")
    if isinstance(result, pd.DataFrame):
        if result.empty:
            print("No data")
            return
        print(f"Shape: {result.shape}  |  Columns: {len(result.columns)}")
        _print_table(result.head(20))
    elif isinstance(result, FactorResult):
        df_wide = result.to_wide()
        if not df_wide.empty:
            print(f"\n[Wide] Shape: {df_wide.shape}")
            _print_table(df_wide.tail(10))
        df_long = result.to_long()
        if not df_long.empty:
            print(f"\n[Long] Shape: {df_long.shape}")
            _print_table(df_long.head(20))
        summary = result.summary()
        if summary is not None and not summary.empty:
            print(f"\n[Summary]")
            _print_table(summary)
    elif isinstance(result, pd.Series):
        _print_table(result.tail(20).to_frame())
    else:
        print(result)
    print(f"{'=' * 60}\n")


def cmd_backtest(args: argparse.Namespace) -> int:
    """Run backtest for a factor and generate report."""
    from pathlib import Path
    from analysis_v2.factors import FactorAPI
    from analysis_v2.data import init_data_source

    _init()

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
        factor_data = api.get_factors(
            securities=symbols_list,
            factors=[factor_name],
            start_date=start,
            end_date=end,
        )

        logger.info("Loading OHLCV data")
        from analysis_v2.data import get_ohlcv
        symbols = symbols_list or []
        ohlcv = get_ohlcv(symbols, start, end)

        benchmark = None
        if args.benchmark:
            try:
                from analysis_v2.data import get_index_daily
                bm = get_index_daily(args.benchmark, start, end)
                if bm is not None and not bm.empty:
                    benchmark = bm["close"].pct_change().dropna() if "close" in bm.columns else None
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
        from analysis_v2.reporting.markdown_report import MarkdownReportGenerator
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
            print(result.to_json() if hasattr(result, 'to_json') else json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"\n=== Backtest Result: {factor_name} ===")
            print(f"  Total Return:    {result.total_return:.2%}")
            print(f"  Annual Return:   {result.annual_return:.2%}")
            print(f"  Sharpe Ratio:    {result.sharpe_ratio:.3f}")
            print(f"  Max Drawdown:    {result.max_drawdown:.2%}")
            print(f"  Win Rate:        {result.win_rate:.2%}")
            print(f"  Volatility:      {result.volatility:.2%}")
            print(f"  Total Trades:    {result.trades}")
            if result.benchmark_returns:
                print(f"  Alpha:           {result.alpha:.4f}")
                print(f"  Beta:            {result.beta:.3f}")
                print(f"  Info Ratio:      {result.information_ratio:.3f}")
            if result.trade_analysis:
                ta = result.trade_analysis
                print(f"  Avg Holding:     {ta.get('avg_holding_days', 0):.1f} days")
            print(f"  Output:          {output_dir}/")

        return 0

    except Exception as e:
        logger.error("Backtest failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def cmd_list(args: argparse.Namespace) -> int:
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


def cmd_cache_status(args: argparse.Namespace) -> int:
    """处理 cache --status 命令，显示缓存数据概览"""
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
        # 添加最新日期的因子列表
        latest_date = df.iloc[-1]["date"]
        from analysis_v2.core.cache import FactorStore
        store = FactorStore(FACTOR_CACHE_DIR)
        meta = store.read_meta(latest_date)
        if meta and "columns" in meta:
            factors = [c for c in meta["columns"] if c not in ("date", "symbol")]
            out["factors"] = factors
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(f"\nCache directory: {FACTOR_CACHE_DIR}")
        print(f"Total cached dates: {len(df)}")
        print(f"Date range: {df.iloc[0]['date']} ~ {df.iloc[-1]['date']}")
        print()
        _print_table(df)
        
        # 显示最新日期的因子列表
        latest_date = df.iloc[-1]["date"]
        from analysis_v2.core.cache import FactorStore
        store = FactorStore(FACTOR_CACHE_DIR)
        meta = store.read_meta(latest_date)
        if meta and "columns" in meta:
            factors = [c for c in meta["columns"] if c not in ("date", "symbol")]
            print(f"\nFactors (from {latest_date}, {len(factors)} total):")
            print(", ".join(factors))
    
    return 0


def cmd_cache(args: argparse.Namespace) -> int:
    if args.status or (not args.date and not args.start and not args.end):
        return cmd_cache_status(args)
    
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


def cmd_api(args: argparse.Namespace) -> int:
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


def cmd_series(args: argparse.Namespace) -> int:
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


def cmd_ml_train(args: argparse.Namespace) -> int:
    if args.json:
        print(json.dumps({"command": "ml-train", "model_type": args.model_type, "start": args.start, "end": args.end}))
    else:
        print(f"ML Train: model={args.model_type} from {args.start} to {args.end}")
        print("  Use analysis_v2.ml.bridge.export_factors_to_csv() for data preparation")
    return 0


def cmd_ml_backtest(args: argparse.Namespace) -> int:
    if args.json:
        print(json.dumps({"command": "ml-backtest", "model_type": args.model_type, "start": args.start, "end": args.end}))
    else:
        print(f"ML Backtest: model={args.model_type} from {args.start} to {args.end}, top_k={args.top_k}")
    return 0


def cmd_ml_predict(args: argparse.Namespace) -> int:
    if args.json:
        print(json.dumps({"command": "ml-predict", "date": args.date, "model": args.model}))
    else:
        print(f"ML Predict: date={args.date}, model={args.model}")
    return 0


def main() -> int:
    logging.basicConfig(
        level=logging.DEBUG if LOG_LEVEL == "DEBUG" else logging.INFO,
        format=LOG_FORMAT,
    )

    parser = argparse.ArgumentParser(
        prog="analysis_v2.cli",
        description="因子读取与分析命令行工具",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="详细日志")

    sub = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = sub.add_parser("list", help="列出可用因子或类别")
    p_list.add_argument("--categories", action="store_true", help="仅列出类别")
    p_list.add_argument("--category", type=str, help="按类别筛选")
    p_list.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # cache
    p_cache = sub.add_parser("cache", help="读取缓存因子数据")
    p_cache.add_argument("--date", type=str, help="日期 YYYY-MM-DD")
    p_cache.add_argument("--start", type=str, help="起始日期")
    p_cache.add_argument("--end", type=str, help="截止日期")
    p_cache.add_argument("--symbols", type=str, help="股票代码，逗号分隔")
    p_cache.add_argument("--factors", type=str, help="因子名称，逗号分隔")
    p_cache.add_argument("--status", action="store_true", help="查看缓存数据概览")
    p_cache.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # api
    p_api = sub.add_parser("api", help="FactorAPI 实时查询")
    p_api.add_argument("--symbols", type=str, required=True, help="股票代码，逗号分隔")
    p_api.add_argument("--factors", type=str, required=True, help="因子名称，逗号分隔")
    p_api.add_argument("--start", type=str, help="起始日期")
    p_api.add_argument("--end", type=str, help="截止日期")
    p_api.add_argument("--count", type=int, default=DEFAULT_COUNT, help="回溯天数")
    p_api.add_argument("--winsorize", action="store_true", help="去极值")
    p_api.add_argument("--standardize", action="store_true", help="标准化")
    p_api.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # series
    p_series = sub.add_parser("series", help="读取单因子历史时序")
    p_series.add_argument("--name", type=str, required=True, help="因子名称")
    p_series.add_argument("--symbol", type=str, required=True, help="股票代码")
    p_series.add_argument("--end", type=str, help="截止日期")
    p_series.add_argument("--count", type=int, default=DEFAULT_COUNT, help="回溯天数")
    p_series.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # ml-train
    p_ml_train = sub.add_parser("ml-train", help="ML 模型训练")
    p_ml_train.add_argument("--model-type", default="ridge", choices=["ridge", "gbm"], help="模型类型")
    p_ml_train.add_argument("--start", default="2024-01-01", help="训练起始日期")
    p_ml_train.add_argument("--end", default="2025-12-31", help="训练截止日期")
    p_ml_train.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # ml-backtest
    p_ml_bt = sub.add_parser("ml-backtest", help="ML 滚动回测")
    p_ml_bt.add_argument("--model-type", default="ridge", choices=["ridge", "gbm"], help="模型类型")
    p_ml_bt.add_argument("--start", default="2024-01-01", help="回测起始日期")
    p_ml_bt.add_argument("--end", default="2025-12-31", help="回测截止日期")
    p_ml_bt.add_argument("--top-k", type=int, default=50, help="选股数量")
    p_ml_bt.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # ml-predict
    p_ml_pred = sub.add_parser("ml-predict", help="ML 实时预测")
    p_ml_pred.add_argument("--date", type=str, help="预测日期 YYYY-MM-DD")
    p_ml_pred.add_argument("--model", default="best", help="模型名称")
    p_ml_pred.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # backtest
    p_bt = sub.add_parser("backtest", help="因子回测")
    p_bt.add_argument("--factor", type=str, required=True, help="因子名称")
    p_bt.add_argument("--symbols", type=str, help="股票代码文件或逗号分隔列表")
    p_bt.add_argument("--start", type=str, help="起始日期 YYYY-MM-DD")
    p_bt.add_argument("--end", type=str, help="截止日期 YYYY-MM-DD")
    p_bt.add_argument("--benchmark", type=str, default="000300.SH", help="基准指数代码")
    p_bt.add_argument("--n-quantiles", type=int, default=5, help="分位数数量")
    p_bt.add_argument("--direction", type=str, default="long", choices=["long", "short", "both"], help="交易方向")
    p_bt.add_argument("--commission", type=float, default=0.0003, help="手续费率")
    p_bt.add_argument("--capital", type=float, default=1_000_000, help="初始资金")
    p_bt.add_argument("--output-dir", type=str, default="backtest_results", help="输出目录")
    p_bt.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="因子评估 (替代 run_factor_evaluation.py)")
    p_eval.add_argument("--factors", type=str, help="因子名称，逗号分隔 (默认全部)")
    p_eval.add_argument("--periods", type=str, help="持有期，逗号分隔 (默认 1,5,10,20)")
    p_eval.add_argument("--workers", type=int, default=0, help="并行worker数 (默认 auto=cpu-1)")
    p_eval.add_argument("--output", type=str, choices=["csv", "json", "html", "all"],
                        default="csv", help="输出格式 (默认 csv)")
    p_eval.add_argument("--start", type=str, help="起始日期 YYYY-MM-DD")
    p_eval.add_argument("--end", type=str, help="截止日期 YYYY-MM-DD")
    p_eval.add_argument("--quick", action="store_true", help="快速模式 (仅IC+分组收益)")
    p_eval.add_argument("--top", type=int, help="只保留排名前N个因子")
    p_eval.add_argument("--config", type=str, help="YAML 配置文件路径")

    args = parser.parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    dispatch = {"list": cmd_list, "cache": cmd_cache, "api": cmd_api, "series": cmd_series,
                 "ml-train": cmd_ml_train, "ml-backtest": cmd_ml_backtest, "ml-predict": cmd_ml_predict,
                 "backtest": cmd_backtest}

    # evaluate: 预处理逗号分隔参数
    if args.command == "evaluate":
        if args.factors:
            args.factors = [f.strip() for f in args.factors.split(",")]
        if args.periods:
            args.periods = [int(p.strip()) for p in args.periods.split(",")]
        if args.workers == 0:
            args.workers = "auto"
        return cmd_evaluate(args)

    return dispatch[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
