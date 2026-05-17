"""Backtest domain — backtesting, portfolio optimization, risk analysis, strategy management."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import (
    DEFAULT_BACKTEST_END,
    DEFAULT_EARLIEST_DATE,
    DEFAULT_RECOMPUTE_START,
    TEMP_BACKTEST_DIR,
)
from analysis_v2.core.logging_config import setup_logging
from analysis_v2.data import get_index_components
from analysis_v2.core.cli_utils import _print_table

logger = logging.getLogger(__name__)

# ── Symbol loading helpers ────────────────────────────────────────────────────


# Index codes: 000xxx.SH (CSI series) or 399xxx.SZ (SZSE indices)
_INDEX_CODE_RE = re.compile(r"^(000\d{3}\.SH|399\d{3}\.SZ)$")


def _get_pool_names() -> frozenset[str]:
    """Lazily load known stock pool names (cached after first call)."""
    try:
        from analysis_v2.core.symbols import get_known_pools

        return frozenset(get_known_pools())
    except ImportError:
        return frozenset()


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
    from analysis_v2.core.field_mapping import normalize_symbol

    symbols: list[str] | None = None
    reason = ""

    # None → default all_symbols.txt
    if source is None:
        path = project_root / "analysis_v2" / "core" / "all_symbols.txt"
        if not path.exists():
            path = project_root / "core" / "all_symbols.txt"
        if path.exists():
            symbols = [
                normalize_symbol(line.strip())
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            reason = f"all_symbols.txt ({len(symbols)} symbols)"
        else:
            print(f"Warning: all_symbols.txt not found at {path}")
            return None

    # Named pool (e.g. HS300, ZZ500, A, small_25) — resolved dynamically
    elif source.upper() in _get_pool_names():
        from analysis_v2.core.symbols import get_stock_pool

        symbols = [
            normalize_symbol(s) for s in get_stock_pool(source.upper(), date=date)
        ]
        reason = f"stock pool {source.upper()} ({len(symbols)} symbols)"

    # Index code (e.g. 000300.SH, 000905.SH) — try to fetch constituents
    elif _INDEX_CODE_RE.match(source):
        try:
            raw = get_index_components(source, date or "")  # type: ignore[name-defined]
            if raw:
                symbols = [normalize_symbol(sym) for sym in raw]
                reason = f"index {source} constituents ({len(symbols)} symbols)"
            else:
                symbols = [normalize_symbol(source)]
                reason = f"single symbol ({source})"
        except (ImportError, LookupError, OSError) as exc:
            print(f"Warning: get_index_components('{source}') failed: {exc}")
            symbols = [normalize_symbol(source)]
            reason = f"single symbol ({source})"

    # Comma-separated list
    elif "," in source:
        symbols = [normalize_symbol(s.strip()) for s in source.split(",") if s.strip()]
        reason = f"--symbols comma-list ({len(symbols)} symbols)"

    # File path
    else:
        p = Path(source)
        if p.exists() and p.is_file():
            symbols = [
                normalize_symbol(line.strip())
                for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            reason = f"{p} ({len(symbols)} symbols)"
        else:
            # Bare single stock symbol
            symbols = [normalize_symbol(source)]
            reason = f"single symbol ({source})"

    if symbols:
        print(f"Universe: {reason}")
    return symbols


# ═══ Backtest ═══════════════════════════════════════════════


def _run_backtest_single_impl(
    factor: str,
    symbols: str | None = None,
    pool: str | None = None,
    start: str | None = None,
    end: str | None = None,
    benchmark: str = "000300.SH",
    n_quantiles: int = 5,
    direction: str = "long",
    commission: float = 0.0003,
    capital: float = 1_000_000,
    output_dir: str | None = None,
    json_output: bool = False,
) -> int:
    """Run single-factor backtest (extracted for --background support)."""
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.data import get_index_daily, get_stock_daily
    from analysis_v2.factors import FactorAPI

    t_start = time.time()
    proj_root = Path(__file__).parent.parent.parent
    if output_dir:
        out_dir = Path(output_dir)
    else:
        out_dir = proj_root / "data_cache" / "temp" / "backtest"

    if not out_dir.is_absolute():
        out_dir = proj_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not output_dir:
        run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        out_dir = out_dir / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

    log_dir = proj_root / "logs" / "backtest" / out_dir.name
    setup_logging(log_dir=str(log_dir), level="INFO")

    logger.info(
        "backtest run start | factor=%s symbols=%s pool=%s start=%s end=%s "
        "benchmark=%s n_quantiles=%d direction=%s commission=%.4f capital=%.0f",
        factor,
        symbols,
        pool,
        start,
        end,
        benchmark,
        n_quantiles,
        direction,
        commission,
        capital,
    )
    logger.info("output dir: %s", out_dir)

    try:
        api = FactorAPI()

        end_dt = end or DEFAULT_BACKTEST_END
        if not symbols and not pool:
            syms = _load_symbols_from_source(None, proj_root)
        elif symbols and not pool:
            syms = _load_symbols_from_source(symbols, proj_root)
        else:
            syms = _load_symbols_from_source(pool, proj_root, date=end_dt)

        if not syms:
            logger.warning("No symbols resolved from source")
            print("Error: no symbols in universe (check --pool / --symbols)")
            return 1

        logger.info("symbols resolved: %d symbols", len(syms))

        start_dt, end_dt = (
            start or DEFAULT_EARLIEST_DATE,
            end or DEFAULT_BACKTEST_END,
        )
        t0 = time.time()
        factor_data = api.get_factors(
            securities=syms, factors=[factor], start_date=start_dt, end_date=end_dt
        ).data[factor]
        logger.info(
            "factor data loaded | shape=%s date_range=[%s, %s] elapsed=%.1fs",
            factor_data.shape,
            str(factor_data.index[0])[:10] if len(factor_data) > 0 else "N/A",
            str(factor_data.index[-1])[:10] if len(factor_data) > 0 else "N/A",
            time.time() - t0,
        )

        t0 = time.time()
        close_dfs = []
        for sym in syms:
            df = get_stock_daily(sym, start_date=start_dt, end_date=end_dt)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        logger.info(
            "ohlcv loaded | symbols_with_data=%d shape=%s elapsed=%.1fs",
            len(close_dfs),
            ohlcv.shape,
            time.time() - t0,
        )

        bench = None
        if benchmark and benchmark.lower() != "none":
            t0 = time.time()
            bm = get_index_daily(benchmark, start_dt, end_dt)
            if bm is not None and not bm.empty and "close" in bm.columns:
                bench = bm["close"].pct_change().dropna()
                logger.info(
                    "benchmark loaded | %s len=%d elapsed=%.1fs",
                    benchmark,
                    len(bench),
                    time.time() - t0,
                )

        t0 = time.time()
        result = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor_data,
            factor_name=factor,
            initial_capital=capital,
            commission=commission,
            n_quantiles=n_quantiles,
            direction=direction,
            benchmark=bench,
        )
        logger.info(
            "backtest completed | return=%.4f sharpe=%.4f dd=%.4f elapsed=%.1fs",
            result.total_return,
            result.sharpe_ratio,
            result.max_drawdown,
            time.time() - t0,
        )

        t0 = time.time()
        result.save(str(out_dir / f"{factor}_result.json"))
        returns_csv_path = out_dir / f"{factor}_returns.csv"
        equity = pd.Series(result.equity_curve)
        if len(equity) > 1:
            rets = equity.pct_change().dropna()
            rets.to_csv(str(returns_csv_path), index=True, header=["return"])
            logger.info("returns saved: %s", returns_csv_path)
        from analysis_v2.visualization.markdown_report import MarkdownReportGenerator

        report = MarkdownReportGenerator(result)
        report.add_overview().add_benchmark_comparison().add_period_breakdown().add_risk_metrics()
        if result.trade_analysis:
            report.add_trade_analysis()
        report.save(str(out_dir / f"{factor}_report.md"))
        logger.info("results saved | elapsed=%.1fs", time.time() - t0)

        summary = (
            f"\n=== {factor} ===\n"
            f"  Return: {result.total_return:.2%}  Sharpe: {result.sharpe_ratio:.3f}  "
            f"DD: {result.max_drawdown:.2%}\n"
            f"  Output: {out_dir}/"
        )
        logger.info("total elapsed: %.1fs", time.time() - t_start)
        if json_output:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(summary)
        return 0
    except Exception as e:
        logger.error("Backtest failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _cmd_backtest_single(args: argparse.Namespace) -> int:
    from analysis_v2.core.field_mapping import normalize_symbol

    _bench = (
        normalize_symbol(args.benchmark)
        if args.benchmark and args.benchmark.lower() != "none"
        else args.benchmark
    )
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        kwargs = {
            "factor": args.factor,
            "symbols": args.symbols,
            "pool": args.pool,
            "start": args.start,
            "end": args.end,
            "benchmark": _bench,
            "n_quantiles": args.n_quantiles,
            "direction": args.direction,
            "commission": args.commission,
            "capital": args.capital,
            "output_dir": args.output_dir,
            "json_output": getattr(args, "json", False),
        }
        task_id = submit_callable(
            name=f"backtest:{args.factor}",
            fn=_run_backtest_single_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_backtest_single_impl(
        factor=args.factor,
        symbols=args.symbols,
        pool=args.pool,
        start=args.start,
        end=args.end,
        benchmark=_bench,
        n_quantiles=args.n_quantiles,
        direction=args.direction,
        commission=args.commission,
        capital=args.capital,
        output_dir=args.output_dir,
        json_output=getattr(args, "json", False),
    )


def _run_backtest_batch_impl(
    factors: str,
    symbols: str | None = None,
    pool: str | None = None,
    start: str | None = None,
    end: str | None = None,
    n_quantiles: int = 5,
    direction: str = "long",
    json_output: bool = False,
) -> int:
    """Run batch backtest (extracted for --background support)."""
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.data import get_stock_daily
    from analysis_v2.factors import FactorAPI

    t_start = time.time()
    proj_root = Path(__file__).parent.parent.parent
    factors_list = [f.strip() for f in factors.split(",")]

    run_id = f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    log_dir = proj_root / "logs" / "backtest" / run_id
    setup_logging(log_dir=str(log_dir), level="INFO")

    logger.info(
        "batch backtest start | factors=%s n_factors=%d symbols=%s pool=%s start=%s end=%s",
        factors,
        len(factors_list),
        symbols,
        pool,
        start,
        end,
    )

    end_dt = end or DEFAULT_BACKTEST_END
    if not symbols and not pool:
        syms = _load_symbols_from_source(None, proj_root)
    elif symbols and not pool:
        syms = _load_symbols_from_source(symbols, proj_root)
    else:
        syms = _load_symbols_from_source(pool, proj_root, date=end_dt)

    if not syms:
        logger.warning("No symbols resolved from source")
        print("Error: no symbols in universe (check --pool / --symbols)")
        return 1

    logger.info("symbols resolved: %d symbols", len(syms))

    start_dt = start or DEFAULT_EARLIEST_DATE
    try:
        t0 = time.time()
        api = FactorAPI()
        result = api.get_factors(
            securities=syms, factors=factors_list, start_date=start_dt, end_date=end_dt
        )
        logger.info(
            "factors loaded | loaded=%d/%d elapsed=%.1fs",
            len(result.data),
            len(factors_list),
            time.time() - t0,
        )

        t0 = time.time()
        close_dfs = []
        for sym in syms:
            df = get_stock_daily(sym, start_date=start_dt, end_date=end_dt)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        logger.info(
            "ohlcv loaded | symbols_with_data=%d shape=%s elapsed=%.1fs",
            len(close_dfs),
            ohlcv.shape,
            time.time() - t0,
        )

        results = {}
        for f in factors_list:
            if f in result.data:
                t0 = time.time()
                r = single_factor_backtest(
                    ohlcv=ohlcv,
                    factor=result.data[f],
                    factor_name=f,
                    n_quantiles=n_quantiles,
                    direction=direction,
                    bootstrap_samples=100,
                )
                results[f] = r
                logger.info(
                    "factor %s | return=%.4f sharpe=%.4f dd=%.4f elapsed=%.1fs",
                    f,
                    r.total_return,
                    r.sharpe_ratio,
                    r.max_drawdown,
                    time.time() - t0,
                )

        logger.info(
            "batch completed | %d factors total=%.1fs",
            len(results),
            time.time() - t_start,
        )
        if json_output:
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


def _cmd_backtest_batch(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        kwargs = {
            "factors": args.factors,
            "symbols": args.symbols,
            "pool": args.pool,
            "start": args.start,
            "end": args.end,
            "n_quantiles": args.n_quantiles,
            "direction": args.direction,
            "json_output": getattr(args, "json", False),
        }
        task_id = submit_callable(
            name=f"backtest-batch:{args.factors[:30]}",
            fn=_run_backtest_batch_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_backtest_batch_impl(
        factors=args.factors,
        symbols=args.symbols,
        pool=args.pool,
        start=args.start,
        end=args.end,
        n_quantiles=args.n_quantiles,
        direction=args.direction,
        json_output=getattr(args, "json", False),
    )


def _run_backtest_compare_impl(**kwargs) -> int:
    """Run backtest compare from kwargs (for --background support)."""
    from analysis_v2.backtesting import compare_strategies, strategies_to_dataframe
    from analysis_v2.data import get_stock_daily
    from analysis_v2.factors import FactorAPI

    t_start = time.time()
    symbols = (
        [s.strip() for s in kwargs["symbols"].split(",")]
        if kwargs.get("symbols")
        else None
    )
    factor_names = [kwargs["factor1"], kwargs["factor2"]]

    proj_root = Path(__file__).parent.parent.parent
    run_id = f"compare_{factor_names[0]}_vs_{factor_names[1]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    log_dir = proj_root / "logs" / "backtest" / run_id
    setup_logging(log_dir=str(log_dir), level="INFO")

    logger.info(
        "compare backtest start | factor1=%s factor2=%s symbols=%s start=%s end=%s",
        kwargs.get("factor1"),
        kwargs.get("factor2"),
        kwargs.get("symbols"),
        kwargs.get("start"),
        kwargs.get("end"),
    )

    import pandas as pd

    try:
        t0 = time.time()
        api = FactorAPI()
        result = api.get_factors(
            securities=symbols,
            factors=factor_names,
            start_date=kwargs.get("start"),
            end_date=kwargs.get("end"),
        )
        logger.info(
            "factors loaded | loaded=%d/%d elapsed=%.1fs",
            len(result.data),
            len(factor_names),
            time.time() - t0,
        )

        t0 = time.time()
        close_dfs = []
        for sym in symbols or []:
            df = get_stock_daily(
                sym, start_date=kwargs.get("start"), end_date=kwargs.get("end")
            )
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        logger.info(
            "ohlcv loaded | symbols_with_data=%d shape=%s elapsed=%.1fs",
            len(close_dfs),
            ohlcv.shape,
            time.time() - t0,
        )

        factors_dict = {
            name: result.data[name] for name in factor_names if name in result.data
        }
        strategies = {
            name: {"factor_names": [name], "direction": "long"} for name in factors_dict
        }
        t0 = time.time()
        results = compare_strategies(
            ohlcv=ohlcv,
            factors=factors_dict,
            strategies=strategies,
            bootstrap_samples=100,
        )
        df = strategies_to_dataframe(results)
        logger.info(
            "compare completed | strategies=%d elapsed=%.1fs total=%.1fs",
            len(results),
            time.time() - t0,
            time.time() - t_start,
        )

        if kwargs.get("json", False):
            print(df.to_json(orient="records", indent=2))
        else:
            print("\n=== Comparison ===")
            _print_table(df)
        return 0
    except Exception as e:
        logger.error("Compare backtest failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _cmd_backtest_compare(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        task_id = submit_callable(
            name="backtest:compare",
            fn=_run_backtest_compare_impl,
            kwargs={
                "factor1": args.factor1,
                "factor2": args.factor2,
                "symbols": args.symbols,
                "start": args.start,
                "end": args.end,
                "json": getattr(args, "json", False),
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    from analysis_v2.backtesting import compare_strategies, strategies_to_dataframe
    from analysis_v2.core.field_mapping import normalize_symbol
    from analysis_v2.data import get_stock_daily
    from analysis_v2.factors import FactorAPI

    symbols = (
        [normalize_symbol(s.strip()) for s in args.symbols.split(",")]
        if args.symbols
        else None
    )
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


def _run_backtest_walk_forward_impl(
    factor: str,
    symbols: str | None = None,
    start: str | None = None,
    end: str | None = None,
    train: int = 24,
    test: int = 6,
    json_output: bool = False,
) -> int:
    """Run walk-forward backtest (extracted for --background support)."""
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.backtesting.walk_forward import (
        WalkForwardConfig,
        walk_forward_backtest,
    )
    from analysis_v2.data import get_stock_daily
    from analysis_v2.factors import FactorAPI

    t_start = time.time()
    syms = [s.strip() for s in symbols.split(",")] if symbols else None
    start_dt, end_dt = start or DEFAULT_RECOMPUTE_START, end or DEFAULT_BACKTEST_END

    proj_root = Path(__file__).parent.parent.parent
    run_id = (
        f"wf_{factor}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )
    log_dir = proj_root / "logs" / "backtest" / run_id
    setup_logging(log_dir=str(log_dir), level="INFO")

    logger.info(
        "walk-forward backtest start | factor=%s symbols=%s start=%s end=%s train=%d test=%d",
        factor,
        symbols,
        start,
        end,
        train,
        test,
    )

    try:
        t0 = time.time()
        api = FactorAPI()
        result = api.get_factors(
            securities=syms, factors=[factor], start_date=start_dt, end_date=end_dt
        )
        factor_data = result.data[factor]
        logger.info(
            "factor data loaded | shape=%s elapsed=%.1fs",
            factor_data.shape,
            time.time() - t0,
        )

        t0 = time.time()
        close_dfs = []
        for sym in syms or []:
            df = get_stock_daily(sym, start_date=start_dt, end_date=end_dt)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        logger.info(
            "ohlcv loaded | symbols_with_data=%d shape=%s elapsed=%.1fs",
            len(close_dfs),
            ohlcv.shape,
            time.time() - t0,
        )

        total_months = train + test
        if total_months <= 0:
            print("Error: --train + --test must be > 0")
            return 1
        config = WalkForwardConfig(
            n_windows=5,
            train_ratio=train / total_months,
            min_train_days=train * 21,
            min_test_days=test * 21,
            expanding=True,
        )
        t0 = time.time()
        wf_result = walk_forward_backtest(
            ohlcv,
            factor_data,
            config,
            single_factor_backtest,
            factor_name=factor,
            n_quantiles=5,
            direction="long",
        )
        logger.info(
            "walk-forward completed | oos_sharpe=%.4f oos_return=%.4f stability=%.4f elapsed=%.1fs total=%.1fs",
            wf_result.avg_oos_sharpe,
            wf_result.avg_oos_return,
            wf_result.stability_score,
            time.time() - t0,
            time.time() - t_start,
        )

        if json_output:
            print(json.dumps(wf_result.__dict__, indent=2, default=str))
        else:
            print(
                f"\nWalk-Forward: {factor}  OOS Sharpe: {wf_result.avg_oos_sharpe:.3f}  OOS Return: {wf_result.avg_oos_return:.2%}  Stability: {wf_result.stability_score:.3f}"
            )
        return 0
    except Exception as e:
        logger.error("Walk-forward failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _cmd_backtest_walk_forward(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        kwargs = {
            "factor": args.factor,
            "symbols": args.symbols,
            "start": args.start,
            "end": args.end,
            "train": args.train,
            "test": args.test,
            "json_output": getattr(args, "json", False),
        }
        task_id = submit_callable(
            name=f"walk-forward:{args.factor}",
            fn=_run_backtest_walk_forward_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_backtest_walk_forward_impl(
        factor=args.factor,
        symbols=args.symbols,
        start=args.start,
        end=args.end,
        train=args.train,
        test=args.test,
        json_output=getattr(args, "json", False),
    )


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
                f"  Then pass the result JSON file: --returns {TEMP_BACKTEST_DIR / '<factor>_result.json'!s}"
            )
            print(
                f"  Or pass a returns CSV: --returns {TEMP_BACKTEST_DIR / '<factor>_returns.csv'!s}"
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
            "  命名池: HS300/ZZ500/ZZ800/CYBZ/ZXBZ/A/AA/small/small_25\n"
            "  指数代码如 000300.SH → 自动获取成分股\n"
            "  文件路径 → 从文件加载（一行一个代码）"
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
    pr.add_argument("--output-dir", type=str, default=None)
    pr.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pr.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pr.set_defaults(handler=_cmd_backtest_single)

    # ── batch ──
    pb = sub.add_parser("batch", help="批量回测")
    pb.add_argument("--factors", type=str, required=True)
    pb.add_argument("--symbols", type=str, help="逗号分隔的股票代码")
    pb.add_argument(
        "--pool",
        type=str,
        help="股票池: HS300/ZZ500/A等命名池 | 指数代码 | 文件路径 | 省略默认",
    )
    pb.add_argument("--start", type=str)
    pb.add_argument("--end", type=str)
    pb.add_argument("--n-quantiles", type=int, default=5)
    pb.add_argument(
        "--direction", type=str, default="long", choices=["long", "short", "both"]
    )
    pb.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pb.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pb.set_defaults(handler=_cmd_backtest_batch)

    # ── compare ──
    pc = sub.add_parser("compare", help="因子对比")
    pc.add_argument("--factor1", type=str, required=True)
    pc.add_argument("--factor2", type=str, required=True)
    pc.add_argument("--symbols", type=str)
    pc.add_argument("--start", type=str)
    pc.add_argument("--end", type=str)
    pc.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pc.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pc.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pc.set_defaults(handler=_cmd_backtest_compare)

    # ── walk-forward ──
    pw = sub.add_parser("walk-forward", help="步进优化回测")
    pw.add_argument("--factor", type=str, required=True)
    pw.add_argument("--symbols", type=str)
    pw.add_argument("--train", type=int, default=24)
    pw.add_argument("--test", type=int, default=6)
    pw.add_argument("--start", type=str)
    pw.add_argument("--end", type=str)
    pw.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pw.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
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
