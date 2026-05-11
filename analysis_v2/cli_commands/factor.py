"""Factor domain — factor computation, evaluation, expression, validation, stability."""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import re
import subprocess
import sys
import time

import pandas as pd

from analysis_v2.core.config import (
    DEFAULT_COUNT,
)
from analysis_v2.data.abstract_data_source import DataSourceContext

from ._utils import (
    _display_width,
    _print_table,
    _to_human,
    _to_json,
    get_cache_status,
    list_available_factors,
    list_categories,
    read_cached_factors,
    read_cached_range,
    read_factors_by_api,
    read_single_factor,
)

logger = logging.getLogger(__name__)


# ═══ Factor Pool (P0) ═══════════════════════════════════════

def _cmd_pool(args: argparse.Namespace) -> int:
    """Vectorized compute 90+ factors + IC evaluation."""
    try:
        from analysis_v2.factor_compute.pool import run_factor_pool
        result = run_factor_pool(args.cache_dir, args.start, args.end, args.min_dates, args.min_stocks)
        print(f"\nFactor pool done: {len(result)} factors evaluated")
        print(f"  Positive IC_IR: {(result.ic_ir > 0).sum()}")
        print(f"  |IC_IR|>0.05:   {(result.ic_ir.abs() > 0.05).sum()}")
        return 0
    except ImportError as e:
        print(f"Error: factor_compute.pool module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Factor pool failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_composite(args: argparse.Namespace) -> int:
    """Cluster factors + brute-force composite enumeration."""
    try:
        from analysis_v2.evaluation.composite import run_composite_research
        run_composite_research(args.cache_dir, args.start, args.end,
                               args.icir_threshold, args.corr_threshold,
                               max_k=args.max_factors)
        print("\nComposite research complete.")
        return 0
    except ImportError as e:
        print(f"Error: evaluation.composite module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Composite research failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_recompute(args: argparse.Namespace) -> int:
    """Incremental recomputation of missing factor columns."""
    try:
        from analysis_v2.factor_compute.recompute import run_recompute
        result = run_recompute(
            start_date=args.start_date, end_date=args.end_date,
            workers=args.workers, force=args.force, min_days=args.min_days,
            symbols=args.symbols, limit_dates=args.limit_dates,
            skip_alpha=args.skip_alpha, max_symbols=args.max_symbols,
        )
        print(f"Recompute done: {result.get('success', 0)} dates ok, {result.get('error', 0)} errors")
        return 0
    except ImportError as e:
        print(f"Error: factor_compute.recompute module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Recompute failed: %s", e)
        print(f"Error: {e}")
        return 1


# ═══ Factor List ════════════════════════════════════════════

def _cmd_list(args: argparse.Namespace) -> int:
    if getattr(args, "cache", False):
        return _cmd_cache(args)
    if getattr(args, "audit", False):
        return _cmd_audit(args)
    try:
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
    except ImportError as e:
        print(f"Error: factor listing module not available: {e}")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


# ═══ Cache ══════════════════════════════════════════════════

def _cmd_cache(args: argparse.Namespace) -> int:
    try:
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
        if args.date:
            result = read_cached_factors(args.date, symbols=symbols, factors=factors)
        elif args.start and args.end:
            result = read_cached_range(args.start, args.end, symbols=symbols)
        else:
            print("Error: specify --date or --start + --end")
            return 1
        if isinstance(result, int): return result
        if args.json: print(_to_json(result))
        else: _to_human(result, "Cached Factors")
        return 0
    except ImportError as e:
        print(f"Error: cache module not available: {e}")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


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
    if hasattr(args, "timeout") and args.timeout:
        from analysis_v2.data.router import set_default_timeout
        set_default_timeout(float(args.timeout))
    result = read_single_factor(args.name, args.symbol, args.end, args.count)
    if args.json: print(_to_json(result))
    else: _to_human(result, f"Series: {args.name} @ {args.symbol}")
    return 0


# ═══ Factor Compute ════════════════════════════════════════

def _cmd_compute(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.core.config import CACHE_DIR
        from analysis_v2.factor_compute.data import init_data_source
        from analysis_v2.factor_compute.runner import (
            _generate_date_range,
            compute_batch_fast,
            compute_factors,
            compute_isolated,
            get_commercial_symbols,
            resolve_symbol_scope,
        )

        data_dir = str(args.data_dir or CACHE_DIR / "market_data")
        init_data_source(data_dir)

        if args.scope:
            symbols = resolve_symbol_scope(args.scope)
        elif args.symbols:
            symbols = [s.strip() for s in args.symbols.split(",")]
        else:
            symbols = get_commercial_symbols()
        if not symbols: logger.error("No symbols"); return 1

        isolate = getattr(args, "isolate", False)
        fast = getattr(args, "fast", False)

        if args.date:
            dates = [args.date]
        elif args.start and args.end:
            dates = _generate_date_range(args.start, args.end)
        else:
            # auto: 不传 --date 时取最近交易日
            ds = DataSourceContext.get_data_source()
            cal = ds.get_trading_calendar(count=1)
            if len(cal) == 0:
                print("Error: 交易日历为空，无法确定最近交易日"); return 1
            dates = [str(cal[-1].date())]
            logger.info("自动检测到最近交易日: %s", dates[0])

        if isolate:
            result = compute_isolated(dates, symbols, force=args.force, data_dir=data_dir, hot_update=args.hot_update)
        elif fast:
            result = compute_batch_fast(dates, symbols)
        else:
            success = 0
            for date in dates:
                result = compute_factors(date, symbols, force=args.force, data_dir=data_dir, hot_update=args.hot_update, retries=args.retries)
                if result["status"] == "success": success += 1
            logger.info("Done: success=%d/%d", success, len(dates))
            return 0 if success > 0 else 1

        logger.info("Result: %s", result)
        return 0 if result.get("status") == "success" else 1
    except ImportError as e:
        print(f"Error: factor_compute module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Factor compute failed: %s", e)
        print(f"Error: {e}")
        return 1


# ═══ Evaluate ═══════════════════════════════════════════════

def _cmd_evaluate(args: argparse.Namespace) -> int:
    if args.factors: args.factors = [f.strip() for f in args.factors.split(",")]
    if args.periods: args.periods = [int(p.strip()) for p in args.periods.split(",")]
    if args.workers == 0: args.workers = "auto"
    from analysis_v2.evaluation.cli.cmd_evaluate import cmd_evaluate
    return cmd_evaluate(args)


# ═══ Expression ═════════════════════════════════════════════

def _cmd_expr(args: argparse.Namespace) -> int:
    from analysis_v2.factors.expression import (
        compile_formula,
        compute_formula,
        get_available_functions,
        validate_formula,
    )

    expr_action = getattr(args, "expr_action", None)
    if expr_action == "compile":
        if not args.formula: print("Error: formula required"); return 1
        valid, errors, _ = validate_formula(args.formula, strict=True)
        if not valid:
            for e in errors:
                print(f"Error: {e}")
            return 1
        ast = compile_formula(args.formula)
        print(f"OK: {ast}"); return 0
    if expr_action == "compute":
        if not args.formula or not args.symbol: print("Error: --formula and --symbol required"); return 1
        import re
        lower_formula = args.formula.lower()
        simple_match = re.match(r"^([a-z]+)_(\d+)$", lower_formula)
        if simple_match:
            func_name = simple_match.group(1).upper()
            window = simple_match.group(2)
            if func_name in {"MA", "SMA", "EMA", "STD"}:
                print(f"Hint: '{args.formula}' is a factor name. To use it as an expression, try:")
                print(f"  --formula '{func_name}(CLOSE, {window})'")
                print(f"  Or use it directly: analysis-v2 factor compute series --name {args.formula} --symbol {args.symbol}")
                return 1

        from analysis_v2.data import _ensure_initialized, get_stock_daily
        _ensure_initialized()
        ohlcv = get_stock_daily(args.symbol, end_date=args.end, count=args.count)
        if ohlcv is None or ohlcv.empty:
            print(f"No OHLCV data for {args.symbol}")
            return 1
        result = compute_formula(args.formula, ohlcv)
        if args.json: print(_to_json(result))
        else: _to_human(result, f"Expr: {args.formula}")
        return 0
    if expr_action == "functions":
        funcs = get_available_functions()
        print(f"\nFunctions ({len(funcs)}):")
        for name in sorted(funcs): print(f"  {name}")
        return 0
    print("Use: compile, compute, functions"); return 1


# ═══ Validate ═══════════════════════════════════════════════

def _setup_mock_env():
    """Set up mock environment for external dependencies (talib, scipy)."""
    from unittest.mock import MagicMock

    talib_wrapper_mod = MagicMock()
    talib_wrapper_mod._TALIB_AVAILABLE = False
    talib_wrapper_mod.__all__ = []
    import sys
    sys.modules["analysis_v2.indicators.talib_wrapper"] = talib_wrapper_mod

    talib_mod = MagicMock()
    talib_mod.abstract = MagicMock()
    talib_mod.stream = MagicMock()
    sys.modules["talib"] = talib_mod
    sys.modules["talib.abstract"] = talib_mod.abstract
    sys.modules["talib.stream"] = talib_mod.stream

    class MockScipy:
        stats = MagicMock()
        stats.norm = MagicMock()
        stats.norm.pdf = MagicMock(return_value=0.5)
        stats.norm.cdf = MagicMock(return_value=0.5)
        stats.rankdata = MagicMock(return_value=[1, 2, 3])
        stats.linregress = MagicMock(return_value=MagicMock(slope=0.01, intercept=0.1, rvalue=0.5))
        stats.spearmanr = MagicMock(return_value=MagicMock(statistic=0.5, pvalue=0.05))
        stats.mstats = MagicMock()
        signal = MagicMock()
        linalg = MagicMock()
        optimize = MagicMock()
        interpolate = MagicMock()
        sparse = MagicMock()
    sys.modules["scipy"] = MockScipy()


def _cmd_validate(args: argparse.Namespace) -> int:
    mode = getattr(args, "mode", "auto")

    if mode == "mock":
        _setup_mock_env()

    if args.stability:
        try:
            from analysis_v2.factor_compute.validation.stability_audit import (
                run_stability_audit,
            )
            print(run_stability_audit()); return 0
        except ImportError:
            print("Warning: stability audit module not available. Skipping.")
            return 1
    if args.api:
        try:
            from analysis_v2.factor_compute.validation.api_audit import run_api_audit
            print(run_api_audit()); return 0
        except ImportError:
            print("Warning: API audit module not available. Skipping.")
            return 1
    try:
        from analysis_v2.factor_compute.validation.factor_validator import (
            run_validation,
        )
        report = run_validation(random_count=args.random or 20, date_count=args.dates or 3,
                                date=getattr(args, "date", None))
        if args.json: print(json.dumps(report, indent=2))
        else: print(report)
    except ImportError:
        print("Warning: factor validation module not available.")
        print("  Try: analysis-v2 factor list  (to verify factor registry)")
        print("  Try: analysis-v2 factor compute series --name ma_5 --symbol 000001.SZ  (to test single factor)")
        return 1
    return 0


# ═══ Concurrent Validate ═══════════════════════════════════

def _get_trading_days(start: str, end: str) -> list[str]:
    """从 DuckDB 获取交易日列表"""
    try:
        from pathlib import Path

        import duckdb
        base = Path(__file__).resolve().parent.parent.parent / "data_cache" / "market_data" / "daily" / "stock_daily"
        if not base.exists():
            logger.warning("stock_daily cache not found, generating calendar range")
            return pd.bdate_range(start=start, end=end).strftime("%Y-%m-%d").tolist()
        with duckdb.connect() as con:
            rows = con.execute("""
                SELECT DISTINCT date::VARCHAR
                FROM read_parquet(?)
                WHERE date >= ? AND date <= ?
                ORDER BY date
            """, [str(base / "**" / "*.parquet"), start, end]).fetchall()
        return [r[0] for r in rows]
    except ImportError:
        logger.warning("duckdb not available, generating calendar range")
        return pd.bdate_range(start=start, end=end).strftime("%Y-%m-%d").tolist()


def _validate_one_date(date: str, random: int, timeout: int) -> dict:
    """单日期验证 worker — 子进程调用 CLI"""
    t0 = time.time()
    cmd = [
        sys.executable, "-W", "ignore", "-m", "analysis_v2.cli",
        "factor", "eval", "validate",
        "--random", str(random),
        "--date", date,
    ]
    try:
        from pathlib import Path
        result = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=timeout,
            cwd=str(Path(__file__).resolve().parent.parent.parent),
        )
        elapsed = time.time() - t0
        stdout = result.stdout.strip()
        ok = result.returncode == 0
        issues = 0
        status = "?"
        for line in stdout.splitlines():
            m = re.search(r"issues:\s*(\d+)", line)
            if m:
                issues = int(m.group(1))
            if "Status:" in line:
                status = line.split("Status:")[-1].strip()
        return {
            "date": date,
            "elapsed": round(elapsed, 1),
            "ok": ok,
            "issues": issues,
            "status": status,
            "error": None if ok else (result.stderr.strip() or "non-zero exit"),
        }
    except subprocess.TimeoutExpired:
        return {"date": date, "elapsed": round(time.time() - t0, 1), "ok": False, "issues": 0, "status": "?", "error": "TIMEOUT"}
    except Exception as e:
        return {"date": date, "elapsed": round(time.time() - t0, 1), "ok": False, "issues": 0, "status": "?", "error": str(e)}


def _cmd_concurrent_validate(args: argparse.Namespace) -> int:
    """并发多日期因子验证 — 多进程并行跑多个日期的 factor validate"""
    dates = _get_trading_days(args.start, args.end)
    if not dates:
        logger.error("No trading dates found in range %s ~ %s", args.start, args.end)
        return 1

    workers = args.workers or os.cpu_count() or 4
    random = args.random or 20
    timeout = 600

    logger.info("Concurrent validate: %d dates, %d workers, random=%d", len(dates), workers, random)

    t_all = time.time()
    results = []
    with multiprocessing.Pool(workers) as pool:
        tasks = [(d, random, timeout) for d in dates]
        for r in pool.starmap(_validate_one_date, tasks):
            results.append(r)
            status = "OK" if r.get("ok") else "FAIL"
            iss = r.get("issues", "?")
            logger.info("  %s  %s  %4.1fs  issues=%s", status, r["date"], r["elapsed"], iss)

    total = time.time() - t_all
    ok_count = sum(1 for r in results if r.get("ok"))
    fail_count = sum(1 for r in results if not r.get("ok"))
    issues_total = sum(r.get("issues", 0) for r in results)

    print(f"\n{'='*60}")
    print(f"  并发验证完成: {len(results)} 日期, {ok_count} OK, {fail_count} FAIL, 总计 {total:.0f}s")
    print(f"  总问题数: {issues_total}")
    print(f"{'='*60}")

    if fail_count > 0:
        print("\n失败的日期:")
        for r in results:
            if not r.get("ok"):
                err = r.get("error") or "?"
                print(f"  {r['date']}: {err}")
        return 1
    return 0


# ═══ Stability ══════════════════════════════════════════════

def _cmd_stability(args: argparse.Namespace) -> int:
    """Multi-year rolling IC_IR stability analysis."""
    try:
        from analysis_v2.evaluation.ic_stability import run_ic_stability_analysis
        result = run_ic_stability_analysis()
        print(f"IC stability analysis done: {len(result.get('ensemble', result))} candidates")
        return 0
    except ImportError as e:
        print(f"Error: ic_stability module not available: {e}")
        return 1
    except Exception as e:
        logger.error("IC stability analysis failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_compare(args: argparse.Namespace) -> int:
    """商业数据对比流水线"""
    try:
        from analysis_v2.factor_compute.commercial_compare import (
            run_compute_and_compare,
        )
    except ImportError as e:
        print(f"Error: commercial_compare module not available: {e}")
        return 1

    dates = []
    for d in args.dates:
        if ".." in d:
            import datetime
            parts = d.split("..")
            start = datetime.date.fromisoformat(parts[0])
            end = datetime.date.fromisoformat(parts[1])
            step = datetime.timedelta(days=1)
            cur = start
            while cur <= end:
                dates.append(cur.isoformat())
                cur += step
        else:
            dates.append(d)

    combined_metrics = []
    for date in dates:
        result = run_compute_and_compare(
            date=date,
            lookback_start=args.lookback,
            symbols_per_batch=args.batch_size,
            n_workers=args.workers,
            save=not args.no_save,
            compare=not args.no_compare,
        )
        if isinstance(result, dict) and "metrics" in result:
            combined_metrics.append(result["metrics"])

    if len(dates) > 1:
        print(f'\n{"="*90}')
        print(f"Multi-date summary ({len(dates)} dates):")
        print(f'{"="*90}')
        for m in combined_metrics:
            print(f'  {m["date"]}: {m["symbols"]} symbols, {m["elapsed_s"]}s, {m["result_rows"]} rows × {m["result_cols"]} cols')
        from pathlib import Path

        import pandas as pd
        proj_root = Path(__file__).parent.parent.parent
        cache_dir = proj_root / "data_cache" / "temp" / "compare"
        cache_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(combined_metrics).to_csv(str(cache_dir / f"compare_metrics_{dates[0]}_{dates[-1]}.csv"), index=False)
    return 0


def _cmd_factor_diff(args: argparse.Namespace) -> int:
    """对比A/B两套因子数据质量"""
    try:
        from analysis_v2.factor_compute.validation.compare_factors import (
            run_factor_comparison,
        )
    except ImportError:
        print("Error: validation.compare_factors module not available")
        return 1

    if args.all:
        dates = None  # auto-discover
    elif args.dates:
        dates = [d.strip() for d in args.dates.split(",")]
    else:
        dates = None  # default to first/middle/last

    result = run_factor_comparison(dates=dates, output_path=args.output, verbose=True)
    if result.empty:
        print("No factor comparison results")
        return 1
    return 0


def _cmd_comprehensive_validation(args: argparse.Namespace) -> int:
    """全面验证: 跨日稳定性 + IC + 分布对比"""
    try:
        from analysis_v2.factor_compute.validation.comprehensive_validation import (
            run_comprehensive_validation,
        )
    except ImportError:
        print("Error: comprehensive_validation module not available")
        return 1

    result = run_comprehensive_validation(date1=args.date1, date2=args.date2)

    print(f"\n=== Comprehensive Validation: {args.date1} vs {args.date2} ===")
    print(f"Grade: {result['grade']}  ({result['elapsed']:.0f}s)")
    print(f"\n1. Cross-day stability: {result['stability']['n_stable']}/{result['stability']['n_factors']} "
          f"({result['stability']['stable_pct']:.1%})")
    print(f"2. IC sign agreement: {result['ic']['n_sign_agreement']}/{result['ic']['n_factors']} "
          f"({result['ic']['agreement_pct']:.1%})")
    print(f"3. Distribution matched: {result['distribution']['n_matched']} factors with ρ>0.95")

    if args.json:
        import json
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


def _generate_dates_from_range(start: str | None, end: str | None) -> list[str] | None:
    """从 --start/--end 生成日期列表，或 None 表示全部"""
    if start is None and end is None:
        return None
    import duckdb

    from ..core.config import CACHE_DIR
    con = duckdb.connect()
    try:
        path_glob = str(CACHE_DIR / "market_data" / "daily" / "stock_daily" / "**")
        where = []
        if start:
            where.append(f"date >= '{start}'")
        if end:
            where.append(f"date <= '{end}'")
        sql = f"SELECT DISTINCT date::VARCHAR FROM '{path_glob}/*.parquet'"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY date"
        dates = [r[0] for r in con.execute(sql).fetchall()]
    finally:
        con.close()
    return dates


def _cmd_sequential_backfill(args: argparse.Namespace) -> int:
    """顺序回填因子 — 使用 FactorComputer 逐日期计算"""
    try:
        from analysis_v2.factor_compute.backfill import run_sequential_backfill
    except ImportError:
        print("Error: backfill module not available")
        return 1

    dates = args.dates if args.dates else _generate_dates_from_range(args.start, args.end)

    if args.dry_run:
        print(f"[DRY RUN] Sequential backfill would process {len(dates)} dates ({dates[0]} ~ {dates[-1]})")
        return 0

    result = run_sequential_backfill(
        dates=dates,
        symbols=None,
        preload_session=not args.no_preload,
        retries=args.retries,
    )
    print(f"Sequential backfill: {result['processed']} processed, {result['skipped']} skipped, {result['failed']} failed")
    return 0


def _cmd_batch_backfill(args: argparse.Namespace) -> int:
    """分批回填因子 — 按股票分批处理"""
    try:
        from analysis_v2.factor_compute.backfill import run_batch_backfill
    except ImportError:
        print("Error: backfill module not available")
        return 1

    result = run_batch_backfill(
        start_date=args.start,
        end_date=args.end,
        batch_size=args.batch_size,
        retries=args.retries,
        dry_run=args.dry_run,
    )
    print(f"Batch backfill: {result['dates']} dates, {result['batches']} batches in {result['total_time']:.0f}s")
    return 0


def _cmd_backfill_financial(args: argparse.Namespace) -> int:
    """回填缺失的财务因子"""
    try:
        from analysis_v2.factor_compute.complete_financial import (
            backfill_missing_financial,
        )
    except ImportError:
        print("Error: complete_financial module not available")
        return 1

    result = backfill_missing_financial(
        date_filter=args.date,
        dry_run=args.dry_run,
    )
    print(f"Financial backfill: {result['ok']} ok, {result['skip']} skip, {result['fail']} fail")
    return 0


def _cmd_vectorized_financial(args: argparse.Namespace) -> int:
    """向量化计算财务因子"""
    try:
        from analysis_v2.factor_compute.complete_financial import (
            run_vectorized_financial,
        )
    except ImportError:
        print("Error: complete_financial module not available")
        return 1

    result = run_vectorized_financial(
        date=args.date,
        all_dates=args.all_dates,
        dry_run=args.dry_run,
    )
    print(f"Vectorized financial: {result['dates_processed']} dates, {result['symbols_with_data']} symbols, "
          f"{result['total_factors']} factors, {result['total_values']} values")
    return 0


def _cmd_verify_cleaning(args: argparse.Namespace) -> int:
    """因子清洗验证 — 清洗前后相关性对比"""
    try:
        from analysis_v2.data_quality.verify import run_factor_cleaning_verification
    except ImportError:
        print("Error: data_quality.verify module not available")
        return 1

    result = run_factor_cleaning_verification(date=args.date, clean=not args.no_clean)
    print(f"\n=== Factor Cleaning Verification: {result['date']} ===")
    print(f"Common stocks: {result['n_common_stocks']}, Factors: {result['n_factors']}")
    print(f"  PASS: {result['summary']['n_pass']}, WARN: {result['summary']['n_warn']}, "
          f"FAIL: {result['summary']['n_fail']}, BAD: {result['summary']['n_bad']}")

    for group_name, items in result["groups"].items():
        bad = [r for r in items if r["status"] in ("FAIL", "BAD")]
        if bad:
            print(f"\n  {group_name.upper()} — {len(bad)} issues:")
            for r in bad[:10]:
                print(f"    {r['factor']:40s} pearson={r['pearson']:.4f} [{r['status']}]")

    if args.json:
        import json
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


# ═══ Complete Financial ═══════════════════════════════════

def _cmd_complete_financial(args: argparse.Namespace) -> int:
    from analysis_v2.factor_compute.complete_financial import (
        get_dates_for_month,
        run_complete_financial,
    )

    dates = []
    if args.all_month:
        dates = get_dates_for_month(args.all_month)
        print(f"Month {args.all_month}: {len(dates)} dates: {dates[0] if dates else 'N/A'} ~ {dates[-1] if dates else 'N/A'}")
    elif args.date:
        dates = [args.date]
    else:
        import pandas as pd
        dates = [pd.Timestamp.now().strftime("%Y-%m-%d")]

    if args.dry_run:
        print(f"[DRY RUN] Would process {len(dates)} dates")
        for d in dates:
            print(f"  {d}")
        return 0

    result = run_complete_financial(dates, workers=args.workers, dry_run=args.dry_run)
    print(f"Complete: {result['dates']} dates, {result['ok']} factors ok, "
          f"{result['errors']} errors, {result['empty']} empty")
    return 0


# ═══ Backfill ═════════════════════════════════════════════

def _cmd_backfill(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.backfill import run_backfill
    except ImportError:
        print("Error: backfill module not available")
        return 1

    dates = args.dates
    if not dates and args.start and args.end:
        from analysis_v2.core.cache import FactorStore
        from analysis_v2.core.config import FACTOR_CACHE_DIR
        store = FactorStore(FACTOR_CACHE_DIR)
        all_dates = store.list_dates()
        dates = [d for d in all_dates if args.start <= d <= args.end]
    elif not dates:
        print("Error: specify --dates or --start + --end")
        return 1

    if args.dry_run:
        print(f"[DRY RUN] Would backfill {len(dates)} dates")
        for d in dates[:5]:
            print(f"  {d}")
        if len(dates) > 5:
            print(f"  ... and {len(dates) - 5} more")
        return 0

    result = run_backfill(dates)
    print(f"Backfill: {result['ok']} ok, {result['skipped']} skipped / {result['total']} total")
    return 0


# ═══ Full Compare ═════════════════════════════════════════

def _cmd_full_compare(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.evaluation.full_compare import run_full_compare
    except ImportError:
        print("Error: full_compare module not available")
        return 1

    result = run_full_compare(args.date, tolerance=args.tolerance, output=args.output)
    print(f"\nFull compare for {args.date}:")
    print(f"  Overlapping: {result['total_overlapping']}")
    print(f"  MATCH: {result['match']} | DIFF: {result['diff']} | NO_DATA: {result['no_data']}")
    print(f"  Our-only: {result['our_only']} | Comm-only: {result['comm_only']}")
    if args.output:
        print(f"  Report: {args.output}")
    return 0


from ..core.config import DEFAULT_TEST_STOCKS as DEFAULT_AGENT_STOCKS

DEFAULT_AGENT_FACTORS = [
    "ma_5", "ma_10", "ma_20",
    "rsi_6", "rsi_14",
    "macd_dif", "macd_dea",
    "boll_up",
    "atr_14",
    "volume_ratio",
]


def _compute_batch_agent(stock_codes, agent_id, date_str, factors):
    import time as time_module

    from analysis_v2.data import _ensure_initialized
    from analysis_v2.factor_compute.computer import FactorComputer

    start_time = time_module.time()
    results = []

    try:
        _ensure_initialized()
        computer = FactorComputer(factor_names=factors, lookback_days=100)

        for i, stock_code in enumerate(stock_codes):
            stock_start = time_module.time()
            print(f"[Agent-{agent_id}] 计算 {stock_code} ({i+1}/{len(stock_codes)})...")

            try:
                result = computer.compute(date_str, [stock_code])
                elapsed = time_module.time() - stock_start

                if result.df.empty:
                    print(f"[Agent-{agent_id}] {stock_code} - 空数据 ({elapsed:.1f}s)")
                    results.append({
                        "agent_id": agent_id, "stock": stock_code,
                        "status": "empty", "elapsed": elapsed,
                    })
                    continue

                stock_row = result.df[result.df["symbol"] == stock_code]
                factor_values = {}
                if not stock_row.empty:
                    for factor in factors:
                        if factor in stock_row.columns:
                            val = stock_row[factor].iloc[0]
                            if val is not None and not (hasattr(val, "isna") and val.isna()):
                                factor_values[factor] = float(val)
                            else:
                                factor_values[factor] = None
                        else:
                            factor_values[factor] = None

                na_count = sum(1 for v in factor_values.values() if v is None)
                print(f"[Agent-{agent_id}] {stock_code} 完成 - {len(result.df.columns)}列 {na_count}个N/A ({elapsed:.1f}s)")

                results.append({
                    "agent_id": agent_id, "stock": stock_code,
                    "status": "success", "elapsed": elapsed,
                    "factors": factor_values,
                    "errors": result.errors[:3] if result.errors else [],
                    "total_cols": len(result.df.columns),
                })
            except Exception as e:
                elapsed = time_module.time() - stock_start
                print(f"[Agent-{agent_id}] {stock_code} 失败: {e} ({elapsed:.1f}s)")
                results.append({
                    "agent_id": agent_id, "stock": stock_code,
                    "status": "error", "elapsed": elapsed, "error": str(e),
                })

    except ImportError as e:
        print(f"[Agent-{agent_id}] 导入失败: {e}")
        for stock_code in stock_codes:
            results.append({
                "agent_id": agent_id, "stock": stock_code,
                "status": "error", "elapsed": 0, "error": f"ImportError: {e}",
            })
    except Exception as e:
        print(f"[Agent-{agent_id}] 初始化失败: {e}")
        for stock_code in stock_codes:
            results.append({
                "agent_id": agent_id, "stock": stock_code,
                "status": "error", "elapsed": 0, "error": str(e),
            })

    total_elapsed = time_module.time() - start_time
    print(f"[Agent-{agent_id}] 批次完成: {len(stock_codes)}只股票, 总耗时: {total_elapsed:.1f}s")
    return results


def _cmd_agents_run(args: argparse.Namespace) -> int:
    import glob
    import os
    import random
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from concurrent.futures import TimeoutError as FutureTimeout
    from datetime import date, timedelta

    from analysis_v2.core import config as factor_config
    from analysis_v2.core.config import CACHE_DIR

    factor_config.DEFAULT_DATA_SOURCE = "storage"

    if args.stocks:
        stocks = [s.strip() for s in args.stocks.split(",")]
    else:
        stocks = DEFAULT_AGENT_STOCKS
    factors = DEFAULT_AGENT_FACTORS
    num_agents = args.agents
    stocks_per_agent = args.stocks_per_agent
    timeout = args.timeout

    if args.date:
        date_str = args.date
    else:
        random_day = date(2025, 1, 1) + timedelta(days=random.randint(0, 364))
        date_str = random_day.strftime("%Y-%m-%d")

    print("=" * 70)
    print(f"多子Agent并行计算因子 - 日期: {date_str}")
    print("数据源: storage (本地Parquet文件)")
    print(f"股票数: {len(stocks)}只 ({num_agents} agents × {stocks_per_agent} 只/agent)")
    print(f"因子数: {len(factors)}个/股")
    print("=" * 70)

    data_dir = str(CACHE_DIR / "market_data" / "daily" / "stock_daily")
    available_dates = set()
    if os.path.isdir(data_dir):
        for d in sorted(glob.glob(os.path.join(data_dir, "date=*"))):
            try:
                available_dates.add(os.path.basename(d).replace("date=", ""))
            except Exception:
                pass

    if available_dates:
        min_date = min(available_dates)
        max_date = max(available_dates)
        print(f"\n存储中可用日期: {min_date} ~ {max_date} ({len(available_dates)}天)")
        if date_str < min_date or date_str > max_date:
            print(f"⚠️  指定日期 {date_str} 不在存储范围内!")

    batches = [stocks[i:i+stocks_per_agent] for i in range(0, len(stocks), stocks_per_agent)]

    overall_start = time.time()
    all_results = []

    with ThreadPoolExecutor(max_workers=num_agents) as executor:
        futures = {
            executor.submit(_compute_batch_agent, batch, i, date_str, factors): i
            for i, batch in enumerate(batches)
        }

        for future in as_completed(futures, timeout=timeout):
            agent_id = futures[future]
            try:
                batch_results = future.result(timeout=timeout)
                all_results.extend(batch_results)
            except FutureTimeout:
                print(f"[Agent-{agent_id}] 批次超时 (>{timeout}s)")
                for stock in batches[agent_id]:
                    all_results.append({
                        "agent_id": agent_id, "stock": stock,
                        "status": "timeout", "elapsed": timeout, "error": f"timeout > {timeout}s",
                    })
            except Exception as e:
                print(f"[Agent-{agent_id}] 批次执行失败: {e}")
                for stock in batches[agent_id]:
                    all_results.append({
                        "agent_id": agent_id, "stock": stock,
                        "status": "error", "elapsed": 0, "error": str(e),
                    })

    overall_elapsed = time.time() - overall_start

    print("\n" + "=" * 70)
    print("执行结果汇总")
    print("=" * 70)

    success_count = sum(1 for r in all_results if r["status"] == "success")
    error_count = sum(1 for r in all_results if r["status"] == "error")
    empty_count = sum(1 for r in all_results if r["status"] == "empty")
    timeout_count = sum(1 for r in all_results if r["status"] == "timeout")

    print(f"\n成功: {success_count}  失败: {error_count}  空数据: {empty_count}  超时: {timeout_count}")
    print(f"总耗时: {overall_elapsed:.1f}s")
    print(f"平均每只: {overall_elapsed/len(all_results):.1f}s")

    na_by_factor = dict.fromkeys(factors, 0)
    for r in all_results:
        if r["status"] == "success" and "factors" in r:
            for f, v in r["factors"].items():
                if v is None:
                    na_by_factor[f] += 1

    print("\n各因子N/A统计:")
    for f, na_count in sorted(na_by_factor.items(), key=lambda x: -x[1]):
        print(f"  {f}: {na_count}个N/A ({na_count/len(all_results)*100:.1f}%)")

    print("\n" + "=" * 70)
    print("遇到的问题")
    print("=" * 70)

    errors_by_type = {}
    for r in all_results:
        if r["status"] in ("error", "timeout"):
            err = r.get("error", "unknown")
            errors_by_type[err] = errors_by_type.get(err, 0) + 1

    if errors_by_type:
        print("错误类型统计:")
        for err, count in sorted(errors_by_type.items(), key=lambda x: -x[1]):
            print(f"  - {err}: {count}次")

    if empty_count > 0:
        print(f"  - 数据为空: {empty_count}只股票")

    print("\n详细结果 (每只股票):")
    for r in sorted(all_results, key=lambda x: (x["agent_id"], x["stock"])):
        icon = {"success": "✓", "error": "✗", "empty": "?", "timeout": "⏱"}.get(r["status"], "?")
        print(f"  {icon} Agent-{r['agent_id']} {r['stock']}: {r['status']} ({r.get('elapsed', 0):.1f}s)")
        if r["status"] == "success" and r.get("factors"):
            na_vals = [f for f, v in r["factors"].items() if v is None]
            if na_vals:
                print(f"      N/A: {na_vals}")
            else:
                print("      10因子全部有值")

    return 0 if success_count > 0 else 1


# ═══ Perf ══════════════════════════════════════════════════

def _cmd_perf(args: argparse.Namespace) -> int:
    import time

    import pandas as pd

    from analysis_v2.core.config import CACHE_DIR

    data_dir = str(CACHE_DIR / "market_data")

    try:
        from analysis_v2.data.abstract_data_source import DataSourceContext
        from analysis_v2.data.session_cache import SessionDataSource
        from analysis_v2.data.storage import StorageDataSource
        from analysis_v2.factor_compute.computer import (
            _BATCH_COMPUTABLE_FACTORS,
            FactorComputer,
        )
        from analysis_v2.factors.base import FactorRegistry
    except ImportError as e:
        print(f"Error: required module not available: {e}")
        return 1

    # ── Resolve test symbols ──
    symbols_file = CACHE_DIR.parent / "analysis_v2" / "core" / "all_symbols.txt"
    if symbols_file.exists():
        all_syms = [s.strip() for s in symbols_file.read_text().splitlines() if s.strip()]
    else:
        all_syms = ["000001.SZ", "000002.SZ", "600000.SH", "000858.SZ", "600519.SH"]
    symbols = all_syms[:args.stocks]
    TEST_DATE = args.date or pd.Timestamp.now().strftime("%Y-%m-%d")

    print("=" * 60)
    print("Factor Compute Performance Benchmark")
    print("=" * 60)
    print("\nParameters:")
    print(f"  Date: {TEST_DATE}")
    print(f"  Symbols: {len(symbols)}")
    batch_count = len(_BATCH_COMPUTABLE_FACTORS)
    fr_count = len(FactorRegistry.list_factors())
    print(f"  Batch factors: {batch_count}")
    print(f"  FR factors: {fr_count}")

    # ── Initialize data source ──
    t0 = time.time()
    base_ds = StorageDataSource(data_dir)
    session = SessionDataSource(base_ds, symbols, end_date=TEST_DATE)
    DataSourceContext.set_data_source(session)
    init_time = time.time() - t0
    print(f"\nData source init: {init_time:.2f}s")

    # ── 1. Data load ──
    t_data = time.time()
    ds = DataSourceContext.get_data_source()
    raw = ds.get_stock_daily(symbols, start_date="2025-05-01", end_date=TEST_DATE)
    if isinstance(raw, pd.DataFrame):
        daily = raw
    else:
        dfs = [v for v in raw.values() if isinstance(v, pd.DataFrame) and not v.empty]
        daily = pd.concat(dfs) if dfs else pd.DataFrame()
    data_load_time = time.time() - t_data
    print(f"\n[1] Data load: {data_load_time:.2f}s  ({len(daily)} rows)")

    if daily.empty:
        print("  WARNING: No market data available, benchmark may be inaccurate")

    # ── 2. Batch compute via FactorComputer ──
    print(f"\n[2] Batch compute ({batch_count} factors)...")
    t_batch = time.time()
    try:
        batch_computer = FactorComputer(
            factor_names=[f for f in _BATCH_COMPUTABLE_FACTORS
                          if not f.startswith("raw_") and f not in ("close", "open", "high", "low", "volume", "amount")],
        )
        batch_result = batch_computer.compute(TEST_DATE, symbols)
        batch_elapsed = time.time() - t_batch
        batch_ok = sum(1 for e in batch_result.errors) == 0
        n_batch_cols = len([c for c in batch_result.df.columns if c not in ("date", "symbol")]) if not batch_result.df.empty else 0
        print(f"  Result: {n_batch_cols} cols, {len(batch_result.errors)} errors")
        print(f"  Time: {batch_elapsed:.2f}s  ({batch_elapsed/batch_count*1000:.1f}ms/factor)")
    except Exception as e:
        batch_elapsed = time.time() - t_batch
        print(f"  FAILED: {e}")
        print(f"  Time (before failure): {batch_elapsed:.2f}s")
        batch_ok = False
        n_batch_cols = 0

    # ── 3. FR factors sample ──
    batch_cats = {"technical", "volume", "momentum", "volatility", "return_derived"}
    all_fr = FactorRegistry.list_factors()
    fr_only = [f for f in all_fr
               if FactorRegistry.get(f).category not in batch_cats]
    # Exclude alpha/ai/qlib for speed
    fr_only = [f for f in fr_only
               if not f.startswith("alpha") and not f.startswith("ai_") and not f.startswith("qlib_")]
    fr_sample = fr_only[:args.fr_samples]

    print(f"\n[3] FR factors sample ({len(fr_sample)} factors)...")
    t_fr = time.time()
    try:
        fr_computer = FactorComputer(factor_names=fr_sample)
        fr_result = fr_computer.compute(TEST_DATE, symbols)
        fr_elapsed = time.time() - t_fr
        n_fr_cols = len([c for c in fr_result.df.columns if c not in ("date", "symbol")]) if not fr_result.df.empty else 0
        print(f"  Result: {n_fr_cols} cols, {len(fr_result.errors)} errors")
        print(f"  Time: {fr_elapsed:.2f}s  ({fr_elapsed/len(fr_sample)*1000:.1f}ms/factor)")
    except Exception as e:
        fr_elapsed = time.time() - t_fr
        print(f"  FAILED: {e}")
        n_fr_cols = 0

    # ── 4. Summary ──
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    if batch_ok:
        batch_est = (batch_elapsed / batch_count) * batch_count
        print(f"  Batch factors ({batch_count}): {batch_elapsed:.1f}s total, {batch_elapsed/batch_count*1000:.1f}ms avg")
    else:
        batch_est = 0
        print("  Batch factors: FAILED")

    if fr_elapsed > 0 and len(fr_sample) > 0:
        fr_est = (fr_elapsed / len(fr_sample)) * len(fr_only)
        print(f"  FR factors ({len(fr_only)} excl. batch): ~{fr_est:.1f}s estimated ({fr_elapsed/len(fr_sample)*1000:.1f}ms avg)")
    else:
        fr_est = 0
        print("  FR factors: N/A")

    if batch_est > 0 and fr_est > 0:
        ratio = fr_est / batch_est
        print(f"\n  Total estimated: {batch_est + fr_est:.1f}s ({(batch_est + fr_est)/60:.1f}min)")
        print(f"  FR/Batch ratio: {ratio:.1f}x")
        if ratio > 5:
            print("  => FR factors are the main bottleneck")
        elif ratio > 2:
            print("  => FR factors are significantly slower")
        else:
            print("  => Both paths are relatively balanced")

    return 0


# ═══ Audit ════════════════════════════════════════════════

def _cmd_audit(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.audit import run_audit
    except ImportError:
        print("Error: audit module not available")
        return 1

    result = run_audit(date_str=args.date)

    if args.json:
        import json
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print("\n" + "=" * 60)
    print("  因子审计报告")
    print("=" * 60)
    kf = result["key_factors"]
    print(f"\n[1] 关键因子注册: {kf['found']}/{kf['found'] + kf['missing']}")
    if kf["missing_names"]:
        print(f"    缺失 ({len(kf['missing_names'])}): {', '.join(kf['missing_names'][:10])}")
        if len(kf["missing_names"]) > 10:
            print(f"    ... 及 {len(kf['missing_names']) - 10} 个")

    al = result["aliases"]
    print(f"\n[2] 商业别名: {al['ok']} 成功, {al['fail']} 失败")
    if al["fail_names"]:
        print(f"    失败列表: {', '.join(al['fail_names'][:10])}")

    pq = result["parquet"]
    print(f"\n[3] Parquet ({args.date}):")
    if pq["total_cols"] is not None:
        print(f"    我方因子数: {pq['total_cols']}")
        print(f"    商业匹配: {pq['matched']}")
        print(f"    我方缺失: {pq['missing_from_ours']}")
    else:
        print(f"    日期 {args.date} 无 parquet 数据")

    fr = result["financial_risk"]
    print(f"\n[4] 财务/风险因子注册: {fr['registered']}/{fr['registered'] + fr['not_registered']}")
    if fr["not_registered_names"]:
        print(f"    未注册 ({len(fr['not_registered_names'])}): {', '.join(fr['not_registered_names'][:10])}")

    print()
    return 0


# ═══ Verify Mapping ══════════════════════════════════════

def _cmd_verify_mapping(args: argparse.Namespace) -> int:
    import os

    import numpy as np

    date_str = args.date
    date_file = date_str.replace("-", "")
    year = date_str[:4]

    comm_path = f"data_cache/ml_data/factors/{year}/factors_{date_file}.csv"
    our_path = f"data_cache/factors/{year}/{date_str}/factors.parquet"

    if not os.path.exists(comm_path):
        print(f"Commercial data not found for {date_str}")
        return 1

    if not os.path.exists(our_path):
        print(f"Our data not found for {date_str}")
        return 1

    comm = pd.read_csv(comm_path)
    comm["symbol"] = comm["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")

    our = pd.read_parquet(our_path)

    common_stocks = set(comm["symbol"]) & set(our["symbol"])
    print(f"Date: {date_str}")
    print(f"Commercial: {comm.shape[0]} stocks, {comm.shape[1]} cols")
    print(f"Ours:       {our.shape[0]} stocks, {our.shape[1]} cols")
    print(f"Common:     {len(common_stocks)}")
    print()

    our_cols = set(our.columns) - {"date", "symbol"}
    comm_cols = set(comm.columns) - {"instrument", "trade_date", "symbol",
                                      "is_suspended", "is_st", "risk_flag",
                                      "future_return_1d", "label"}

    exact_matches = our_cols & comm_cols
    results = []

    for col in sorted(exact_matches):
        comm_sub = comm[comm["symbol"].isin(common_stocks)][["symbol", col]].copy()
        comm_sub.columns = ["symbol", "comm_val"]
        our_sub = our[our["symbol"].isin(common_stocks)][["symbol", col]].copy()
        our_sub.columns = ["symbol", "our_val"]
        merged = comm_sub.merge(our_sub, on="symbol", how="inner")
        valid = merged.dropna()
        if len(valid) < 3:
            continue
        cvals = valid["comm_val"].values.astype(float)
        ovals = valid["our_val"].values.astype(float)
        abs_diff = np.abs(cvals - ovals)
        denom = np.maximum(np.abs(cvals), np.abs(ovals))
        rel_diff = np.where(denom > 1e-10, abs_diff / denom, abs_diff)
        exact = (abs_diff < 1e-8) | (np.isclose(cvals, ovals, rtol=1e-6))
        near = (~exact) & (rel_diff < 0.01)
        results.append({
            "factor": col,
            "n": len(valid),
            "exact": exact.sum(),
            "near": near.sum(),
            "diff": (~(exact | near)).sum(),
            "exact_pct": exact.sum() / len(valid),
            "mean_rd": rel_diff.mean(),
        })

    results.sort(key=lambda x: x["exact_pct"], reverse=True)
    print(f"{'Factor':<30s} {'N':>5s} {'Exact':>6s} {'Near':>5s} {'Diff':>5s} {'Exact%':>6s} {'RelDiff':>8s}")
    print("-" * 70)
    for r in results:
        print(f"{r['factor']:<30s} {r['n']:>5d} {r['exact']:>6d} {r['near']:>5d} {r['diff']:>5d} {r['exact_pct']:>5.1%} {r['mean_rd']:>8.4f}")

    total_n = sum(r["n"] for r in results)
    total_exact = sum(r["exact"] for r in results)
    print(f"\nTotal: {total_n} points, exact: {total_exact} ({total_exact / total_n * 100:.1f}%)" if total_n > 0 else "")
    return 0


# ═══ Verify Data Quality ═════════════════════════════════

def _cmd_verify_data_quality(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.data_quality.verify import run_verify_data_quality
    except ImportError:
        print("Error: verify_data_quality module not available")
        return 1

    result = run_verify_data_quality(
        sample_symbols=args.symbols,
        tolerance=args.tolerance,
        tables=args.tables,
        output=args.output,
    )

    print("\n" + "=" * 70)
    print("  数据质量验证报告")
    print("=" * 70)
    s = result["summary"]
    print(f"  Total symbols: {s['total_symbols']}")
    print(f"  Sampled: {s['sampled_symbols']}")
    print(f"  Records: {s['total_records']}")
    print(f"  Low coverage fields: {s['low_coverage_count']}")
    print(f"  Time: {s['elapsed_seconds']:.1f}s")

    print("\n  Coverage by table:")
    for table, pct in result["coverage"].items():
        label = {"income": "利润表", "balance": "资产负债表", "cashflow": "现金流量表"}.get(table, table)
        print(f"    {label}: {pct}%")

    for table in result["field_agreement"]:
        if result["field_agreement"][table]:
            print(f"\n  API agreement ({table}):")
            for field, rate in sorted(result["field_agreement"][table].items(),
                                      key=lambda x: x[1], reverse=True)[:10]:
                print(f"    {field}: {rate}%")

    print()
    return 0


# ═══ Dispatch helpers ══════════════════════════════════════

def _cmd_backfill_dispatch(args: argparse.Namespace) -> int:
    mode = args.mode
    if mode == "sequential":
        return _cmd_sequential_backfill(args)
    if mode == "batch":
        return _cmd_batch_backfill(args)
    if mode == "financial":
        return _cmd_backfill_financial(args)
    if mode == "complete":
        return _cmd_complete_financial(args)
    if mode == "vectorized":
        return _cmd_vectorized_financial(args)
    return _cmd_backfill(args)


def _cmd_validate_dispatch(args: argparse.Namespace) -> int:
    ct = args.check_type
    if ct == "default" and getattr(args, "workers", 0) and args.workers > 1 and args.start and args.end:
        return _cmd_concurrent_validate(args)
    if ct == "mapping":
        return _cmd_verify_mapping(args)
    if ct == "quality":
        return _cmd_verify_data_quality(args)
    if ct == "cleaning":
        return _cmd_verify_cleaning(args)
    if ct == "comprehensive":
        return _cmd_comprehensive_validation(args)
    return _cmd_validate(args)


# ═══ Register ═══════════════════════════════════════════════

def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("factor", help="因子管理：列出/计算/评估")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p.add_argument("--verbose", action="store_true", help="详细日志")
    sub = p.add_subparsers(dest="action", required=True)

    # ── factor list (列出因子/缓存/审计) ──
    pl = sub.add_parser("list", help="列出因子（--cache 查看缓存, --audit 审计注册）")
    pl.add_argument("--categories", action="store_true", help="按分类列出")
    pl.add_argument("--category", type=str, help="指定分类")
    pl.add_argument("--cache", action="store_true", help="查看缓存因子")
    pl.add_argument("--audit", action="store_true", help="审计注册/别名/parquet 状态")
    pl.add_argument("--date", type=str, help="缓存/审计日期")
    pl.add_argument("--start", type=str, help="缓存日期范围起始")
    pl.add_argument("--end", type=str, help="缓存日期范围结束")
    pl.add_argument("--symbols", type=str, help="缓存股票过滤, 逗号分隔")
    pl.add_argument("--factors", type=str, help="缓存因子过滤, 逗号分隔")
    pl.add_argument("--status", action="store_true", help="缓存状态概览")
    pl.set_defaults(handler=_cmd_list)

    # ═══ factor compute (计算因子) ═══
    pc = sub.add_parser("compute", help="计算因子")
    sub_c = pc.add_subparsers(dest="compute_action", required=True)

    # ── compute run ──
    pcr = sub_c.add_parser("run", help="离线批量计算")
    pcr.add_argument("--date", type=str)
    pcr.add_argument("--start", type=str)
    pcr.add_argument("--end", type=str)
    pcr.add_argument("--symbols", type=str)
    pcr.add_argument("--scope", choices=["900", "commercial", "all"],
                     help="股票范围快捷方式: 900只/商业列表/全部")
    pcr.add_argument("--isolate", action="store_true", help="进程隔离：每日期启子进程，防内存泄漏")
    pcr.add_argument("--fast", action="store_true", help="使用 FR.compute_factors_batch 备选路径")
    pcr.add_argument("--data-dir", type=str)
    pcr.add_argument("--min-days", type=int, default=60)
    pcr.add_argument("--force", action="store_true")
    pcr.add_argument("--hot-update", action="store_true")
    pcr.add_argument("--retries", type=int, default=0, help="失败重试次数 (0=不重试)")
    pcr.set_defaults(handler=_cmd_compute)

    # ── compute recompute ──
    pcrr = sub_c.add_parser("recompute", help="增量补算缺失因子列")
    pcrr.add_argument("--start-date", default="2022-06-01")
    pcrr.add_argument("--end-date", default="2026-05-04")
    pcrr.add_argument("--workers", type=int, default=4)
    pcrr.add_argument("--force", action="store_true")
    pcrr.add_argument("--min-days", type=int, default=300)
    pcrr.add_argument("--symbols", nargs="*")
    pcrr.add_argument("--limit-dates", type=int, default=0)
    pcrr.add_argument("--skip-alpha", action="store_true")
    pcrr.add_argument("--max-symbols", type=int, default=0)
    pcrr.set_defaults(handler=_cmd_recompute)

    # ── compute pool ──
    pcp = sub_c.add_parser("pool", help="因子池：向量化算90+因子+IC评估")
    pcp.add_argument("--cache-dir", default="data_cache")
    pcp.add_argument("--start", default="2025-05-01")
    pcp.add_argument("--end", default="2026-04-30")
    pcp.add_argument("--min-dates", type=int, default=20)
    pcp.add_argument("--min-stocks", type=int, default=50)
    pcp.set_defaults(handler=_cmd_pool)

    # ── compute composite ──
    pcc = sub_c.add_parser("composite", help="因子组合：聚类去重+枚举寻优")
    pcc.add_argument("--cache-dir", default="data_cache")
    pcc.add_argument("--start", default="2025-05-01")
    pcc.add_argument("--end", default="2026-04-30")
    pcc.add_argument("--icir-threshold", type=float, default=0.1)
    pcc.add_argument("--corr-threshold", type=float, default=0.5)
    pcc.add_argument("--max-factors", type=int, default=30)
    pcc.set_defaults(handler=_cmd_composite)

    # ── compute backfill ──
    pcb = sub_c.add_parser("backfill", help="回填因子（--mode 选择策略）")
    pcb.add_argument("--mode", choices=["raw", "sequential", "batch", "financial", "complete", "vectorized"],
                     default="raw", help="回填策略: raw=默认回填, sequential=逐日期, batch=按股票分批, "
                     "financial=只补财务, complete=补齐parquet, vectorized=向量化财务")
    pcb.add_argument("--start", default=None, help="起始日期 YYYY-MM-DD")
    pcb.add_argument("--end", default=None, help="结束日期 YYYY-MM-DD")
    pcb.add_argument("--date", default=None, help="单个日期 YYYY-MM-DD")
    pcb.add_argument("--dates", type=str, nargs="+", help="指定日期列表")
    pcb.add_argument("--all-month", default=None, help="指定月份所有日期, 如 2026-04")
    pcb.add_argument("--all-dates", action="store_true", help="处理所有日期")
    pcb.add_argument("--batch-size", type=int, default=200, help="每批股票数")
    pcb.add_argument("--workers", type=int, default=2, help="并发 worker 数")
    pcb.add_argument("--no-preload", action="store_true", help="不预加载 SessionDataSource")
    pcb.add_argument("--dry-run", action="store_true", help="只预览，不执行")
    pcb.add_argument("--retries", type=int, default=0, help="每日期失败重试次数 (0=不重试)")
    pcb.set_defaults(handler=_cmd_backfill_dispatch)

    # ── compute api ──
    pca = sub_c.add_parser("api", help="FactorAPI实时查询")
    pca.add_argument("--symbols", type=str, required=True)
    pca.add_argument("--factors", type=str, required=True)
    pca.add_argument("--start", type=str)
    pca.add_argument("--end", type=str)
    pca.add_argument("--count", type=int, default=DEFAULT_COUNT)
    pca.add_argument("--winsorize", action="store_true")
    pca.add_argument("--standardize", action="store_true")
    pca.set_defaults(handler=_cmd_api)

    # ── compute series ──
    pcs = sub_c.add_parser("series", help="单因子时序")
    pcs.add_argument("--name", type=str, required=True)
    pcs.add_argument("--symbol", type=str, required=True)
    pcs.add_argument("--end", type=str)
    pcs.add_argument("--count", type=int, default=DEFAULT_COUNT)
    pcs.add_argument("--timeout", type=float, help="数据源调用超时(秒)")
    pcs.set_defaults(handler=_cmd_series)

    # ── compute expr ──
    pce = sub_c.add_parser("expr", help="表达式引擎 (compile/compute/functions)")
    pce.add_argument("expr_action", choices=["compile", "compute", "functions"])
    pce.add_argument("formula", type=str, nargs="?", default=None, help="公式表达式")
    pce.add_argument("--symbol", type=str)
    pce.add_argument("--end", type=str)
    pce.add_argument("--count", type=int, default=DEFAULT_COUNT)
    pce.set_defaults(handler=_cmd_expr)

    # ═══ factor eval (评估因子) ═══
    pe = sub.add_parser("eval", help="评估因子")
    sub_e = pe.add_subparsers(dest="eval_action", required=True)

    # ── eval ic ──
    pei = sub_e.add_parser("ic", help="IC评估打分")
    pei.add_argument("--factors", type=str)
    pei.add_argument("--periods", type=str)
    pei.add_argument("--workers", type=int, default=0)
    pei.add_argument("--output", type=str, choices=["csv", "json", "html", "all"], default="csv")
    pei.add_argument("--start", type=str)
    pei.add_argument("--end", type=str)
    pei.add_argument("--quick", action="store_true")
    pei.add_argument("--top", type=int)
    pei.add_argument("--config", type=str)
    pei.set_defaults(handler=_cmd_evaluate)

    # ── eval stability ──
    pes = sub_e.add_parser("stability", help="多年滚动IC_IR稳定性分析")
    pes.set_defaults(handler=_cmd_stability)

    # ── eval validate ──
    pev = sub_e.add_parser("validate", help="因子校验（--check-type 选择类型）")
    pev.add_argument("--check-type", choices=["default", "comprehensive", "mapping", "quality", "cleaning"],
                     default="default", help="校验类型: default=标准校验, comprehensive=跨日稳定性+IC+分布, "
                     "mapping=单日映射验证, quality=财报数据质量, cleaning=清洗前后对比")
    pev.add_argument("--random", type=int, default=20, help="随机因子数 (default)")
    pev.add_argument("--dates", type=int, default=3, help="日期数 (default)")
    pev.add_argument("--stability", action="store_true", help="稳定性审计 (default)")
    pev.add_argument("--api", action="store_true", help="API 审计 (default)")
    pev.add_argument("--mode", choices=["mock", "real", "auto"], default="auto",
                     help="mock=模拟外部依赖, real=真实数据, auto=自动")
    pev.add_argument("--date", default=None, help="日期 YYYY-MM-DD (mapping/cleaning)")
    pev.add_argument("--date1", default="2026-04-28", help="第一天 (comprehensive)")
    pev.add_argument("--date2", default="2026-04-29", help="第二天 (comprehensive)")
    pev.add_argument("--symbols", type=int, default=90, help="采样股票数量 (quality)")
    pev.add_argument("--tolerance", type=float, default=0.05, help="比对容差 (quality)")
    pev.add_argument("--tables", nargs="+", choices=["income", "balance", "cashflow"],
                     default=["income", "balance", "cashflow"], help="财报表 (quality)")
    pev.add_argument("--output", type=str, default=None, help="报告输出路径 (quality/cleaning)")
    pev.add_argument("--no-clean", action="store_true", help="跳过商业端清洗 (cleaning)")
    pev.add_argument("--start", type=str, default=None, help="日期范围起始 (用于并发验证)")
    pev.add_argument("--end", type=str, default=None, help="日期范围结束 (用于并发验证)")
    pev.add_argument("--workers", type=int, default=1, help="并发进程数 (默认=1=不并发)")
    pev.set_defaults(handler=_cmd_validate_dispatch)

    # ── eval compare ──
    peco = sub_e.add_parser("compare", help="分批并发算因子 + 与商业数据对比")
    peco.add_argument("dates", type=str, nargs="+", help="日期(s) 如 2026-03-04 或 2026-03-01..2026-03-07")
    peco.add_argument("--lookback", default="2025-06-01", help="回看起始日期")
    peco.add_argument("--batch-size", type=int, default=400, help="每批股票数")
    peco.add_argument("--workers", type=int, default=6, help="并发进程数")
    peco.add_argument("--no-save", action="store_true", help="不保存因子结果")
    peco.add_argument("--no-compare", action="store_true", help="不与商业数据对比")
    peco.set_defaults(handler=_cmd_compare)

    # ── eval diff ──
    ped = sub_e.add_parser("diff", help="对比A/B两套因子数据质量")
    ped.add_argument("--dates", type=str, default=None,
                     help='逗号分隔日期, 如 "2026-01-05,2026-03-05"')
    ped.add_argument("--all", action="store_true", help="对比所有公共日期")
    ped.add_argument("--output", type=str, default=None, help="自定义CSV输出路径")
    ped.set_defaults(handler=_cmd_factor_diff)

    # ── eval full ──
    pef = sub_e.add_parser("full", help="全面因子对比（我方 vs 商业 CSV），含 Markdown 报告")
    pef.add_argument("--date", default="2026-04-29", help="日期 YYYY-MM-DD")
    pef.add_argument("--tolerance", type=float, default=0.01, help="匹配容差")
    pef.add_argument("--output", default=None, help="报告输出路径")
    pef.set_defaults(handler=_cmd_full_compare)

    # ═══ factor agents (多子Agent并行计算) ═══
    pa = sub.add_parser("agents", help="并发启动多个子Agent并行计算因子")
    sub_a = pa.add_subparsers(dest="agents_action", required=True)

    pa_run = sub_a.add_parser("run", help="启动多Agent并行计算")
    pa_run.add_argument("--date", type=str, default=None, help="指定日期 (YYYY-MM-DD)，不指定则随机")
    pa_run.add_argument("--stocks", type=str, default=None,
                       help="逗号分隔的股票列表，不指定则使用默认50只")
    pa_run.add_argument("--agents", type=int, default=10, help="并发Agent数 (default: 10)")
    pa_run.add_argument("--stocks-per-agent", type=int, default=5, help="每Agent股票数 (default: 5)")
    pa_run.add_argument("--timeout", type=int, default=300, help="单批次超时秒数 (default: 300)")
    pa_run.set_defaults(handler=_cmd_agents_run)

    # ═══ factor perf (性能基准测试) ═══
    pp = sub.add_parser("perf", help="因子计算性能基准测试")
    pp.add_argument("--stocks", type=int, default=50, help="测试股票数 (default: 50)")
    pp.add_argument("--date", type=str, default=None, help="测试日期 (default: 最近交易日)")
    pp.add_argument("--fr-samples", type=int, default=50, help="FR因子采样数 (default: 50)")
    pp.set_defaults(handler=_cmd_perf)
