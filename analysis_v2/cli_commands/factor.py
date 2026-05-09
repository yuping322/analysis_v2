"""Factor domain — factor computation, evaluation, expression, validation, stability."""
from __future__ import annotations


import argparse
import json
import logging

import pandas as pd

from analysis_v2.core.config import DEFAULT_COUNT

from ._utils import _to_human, _to_json, _display_width, _print_table, get_cache_status, \
    list_available_factors, list_categories, read_cached_factors, read_cached_range, \
    read_factors_by_api, read_single_factor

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
    if hasattr(args, 'timeout') and args.timeout:
        from analysis_v2.data.router import set_default_timeout
        set_default_timeout(float(args.timeout))
    result = read_single_factor(args.name, args.symbol, args.end, args.count)
    if args.json: print(_to_json(result))
    else: _to_human(result, f"Series: {args.name} @ {args.symbol}")
    return 0


# ═══ Factor Compute ════════════════════════════════════════

def _cmd_compute(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.runner import (
            compute_factors, get_commercial_symbols, _generate_date_range,
            resolve_symbol_scope, compute_isolated, compute_batch_fast,
        )
        from analysis_v2.factor_compute.data import init_data_source
        from analysis_v2.core.config import CACHE_DIR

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
            print("Error: specify --date or --start + --end"); return 1

        if isolate:
            result = compute_isolated(dates, symbols, force=args.force, data_dir=data_dir, hot_update=args.hot_update)
        elif fast:
            result = compute_batch_fast(dates, symbols)
        else:
            success = 0
            for date in dates:
                result = compute_factors(date, symbols, force=args.force, data_dir=data_dir, hot_update=args.hot_update)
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
    from analysis_v2.factors.expression import validate_formula, compile_formula, compute_formula, get_available_functions

    if args.action == "compile":
        if not args.formula: print("Error: formula required"); return 1
        valid, errors, _ = validate_formula(args.formula)
        if not valid:
            print(f"Errors: {errors}"); return 1
        ast = compile_formula(args.formula)
        print(f"OK: {ast}"); return 0
    elif args.action == "compute":
        if not args.formula or not args.symbol: print("Error: --formula and --symbol required"); return 1
        import re
        lower_formula = args.formula.lower()
        simple_match = re.match(r'^([a-z]+)_(\d+)$', lower_formula)
        if simple_match:
            func_name = simple_match.group(1).upper()
            window = simple_match.group(2)
            if func_name in {"MA", "SMA", "EMA", "STD"}:
                print(f"Hint: '{args.formula}' is a factor name. To use it as an expression, try:")
                print(f"  --formula '{func_name}(CLOSE, {window})'")
                print(f"  Or use it directly: analysis-v2 factor series --name {args.formula} --symbol {args.symbol}")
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
    elif args.action == "functions":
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
    sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mod

    talib_mod = MagicMock()
    talib_mod.abstract = MagicMock()
    talib_mod.stream = MagicMock()
    sys.modules['talib'] = talib_mod
    sys.modules['talib.abstract'] = talib_mod.abstract
    sys.modules['talib.stream'] = talib_mod.stream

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
    sys.modules['scipy'] = MockScipy()


def _cmd_validate(args: argparse.Namespace) -> int:
    mode = getattr(args, "mode", "auto")

    if mode == "mock":
        _setup_mock_env()

    if args.stability:
        try:
            from analysis_v2.factor_compute.validation.stability_audit import run_stability_audit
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
        from analysis_v2.factor_compute.validation.factor_validator import run_validation
        report = run_validation(random_count=args.random or 20, date_count=args.dates or 3)
        if args.json: print(json.dumps(report, indent=2))
        else: print(report)
    except ImportError:
        print("Warning: factor validation module not available.")
        print("  Try: analysis-v2 factor list  (to verify factor registry)")
        print("  Try: analysis-v2 factor series --name ma_5 --symbol 000001.SZ  (to test single factor)")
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
        from analysis_v2.factor_compute.commercial_compare import run_compute_and_compare
    except ImportError as e:
        print(f"Error: commercial_compare module not available: {e}")
        return 1

    dates = []
    for d in args.dates:
        if '..' in d:
            import datetime
            parts = d.split('..')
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
        if isinstance(result, dict) and 'metrics' in result:
            combined_metrics.append(result['metrics'])

    if len(dates) > 1:
        print(f'\n{"="*90}')
        print(f'Multi-date summary ({len(dates)} dates):')
        print(f'{"="*90}')
        for m in combined_metrics:
            print(f'  {m["date"]}: {m["symbols"]} symbols, {m["elapsed_s"]}s, {m["result_rows"]} rows × {m["result_cols"]} cols')
        import pandas as pd
        from pathlib import Path
        proj_root = Path(__file__).parent.parent.parent
        cache_dir = proj_root / "data_cache" / "temp" / "compare"
        cache_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(combined_metrics).to_csv(str(cache_dir / f'compare_metrics_{dates[0]}_{dates[-1]}.csv'), index=False)
    return 0


def _cmd_factor_diff(args: argparse.Namespace) -> int:
    """对比A/B两套因子数据质量"""
    try:
        from analysis_v2.factor_compute.validation.compare_factors import run_factor_comparison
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
        from analysis_v2.factor_compute.validation.comprehensive_validation import run_comprehensive_validation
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


def _cmd_sequential_backfill(args: argparse.Namespace) -> int:
    """顺序回填因子 — 使用 FactorComputer 逐日期计算"""
    try:
        from analysis_v2.factor_compute.backfill import run_sequential_backfill
    except ImportError:
        print("Error: backfill module not available")
        return 1

    result = run_sequential_backfill(
        dates=args.dates,
        symbols=None,
        preload_session=not args.no_preload,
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
    )
    print(f"Batch backfill: {result['dates']} dates, {result['batches']} batches in {result['total_time']:.0f}s")
    return 0


def _cmd_backfill_financial(args: argparse.Namespace) -> int:
    """回填缺失的财务因子"""
    try:
        from analysis_v2.factor_compute.complete_financial import backfill_missing_financial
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
        from analysis_v2.factor_compute.complete_financial import run_vectorized_financial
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
    from analysis_v2.factor_compute.complete_financial import run_complete_financial, get_dates_for_month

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
    import pandas as pd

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


# ═══ Register ═══════════════════════════════════════════════

def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("factor", help="因子计算：因子池/评估/表达式/校验/稳定性")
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
    ps.add_argument("--timeout", type=float, help="数据源调用超时(秒)")
    ps.set_defaults(handler=_cmd_series)

    # ── compute ──
    pco = sub.add_parser("compute", help="离线批量算因子")
    pco.add_argument("--date", type=str)
    pco.add_argument("--start", type=str)
    pco.add_argument("--end", type=str)
    pco.add_argument("--symbols", type=str)
    pco.add_argument("--scope", choices=["900", "commercial", "all"], help="股票范围快捷方式: 900只/商业列表/全部")
    pco.add_argument("--isolate", action="store_true", help="进程隔离：每日期启子进程，防内存泄漏")
    pco.add_argument("--fast", action="store_true", help="使用 FR.compute_factors_batch 备选路径")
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
    pv = sub.add_parser("validate", help="因子校验（支持 Mock/Real 模式）")
    pv.add_argument("--random", type=int, default=20)
    pv.add_argument("--dates", type=int, default=3)
    pv.add_argument("--stability", action="store_true")
    pv.add_argument("--api", action="store_true")
    pv.add_argument("--mode", choices=["mock", "real", "auto"], default="auto",
                    help="mock=模拟外部依赖, real=真实数据, auto=自动")
    pv.set_defaults(handler=_cmd_validate)

    # ── stability (P2) ──
    pstb = sub.add_parser("stability", help="多年滚动IC_IR稳定性分析")
    pstb.set_defaults(handler=_cmd_stability)

    # ── compare ──
    pco = sub.add_parser("compare", help="分批并发算因子 + 与商业数据对比")
    pco.add_argument("dates", type=str, nargs="+", help="日期(s) 如 2026-03-04 或 2026-03-01..2026-03-07")
    pco.add_argument("--lookback", default="2025-06-01", help="回看起始日期")
    pco.add_argument("--batch-size", type=int, default=400, help="每批股票数")
    pco.add_argument("--workers", type=int, default=6, help="并发进程数")
    pco.add_argument("--no-save", action="store_true", help="不保存因子结果")
    pco.add_argument("--no-compare", action="store_true", help="不与商业数据对比")
    pco.set_defaults(handler=_cmd_compare)

    # ── diff ──
    pdf = sub.add_parser("diff", help="对比A/B两套因子数据质量")
    pdf.add_argument("--dates", type=str, default=None,
                     help='逗号分隔日期, 如 "2026-01-05,2026-03-05"')
    pdf.add_argument("--all", action="store_true", help="对比所有公共日期")
    pdf.add_argument("--output", type=str, default=None, help="自定义CSV输出路径")
    pdf.set_defaults(handler=_cmd_factor_diff)

    # ═══ Complete Financial ═══════════════════════════════════
    pcf = sub.add_parser("complete-financial", help="补齐财务/风险因子到 parquet")
    pcf.add_argument("--date", default=None, help="单个日期 YYYY-MM-DD")
    pcf.add_argument("--all-month", default=None, help="指定月份所有日期, 如 2026-04")
    pcf.add_argument("--workers", type=int, default=2, help="并发 worker 数")
    pcf.add_argument("--dry-run", action="store_true", help="只列出要计算的因子，不实际执行")
    pcf.set_defaults(handler=_cmd_complete_financial)

    # ═══ Backfill ═════════════════════════════════════════════
    pbf = sub.add_parser("backfill", help="批处理回填：预计算 batch 列并跨日期补齐")
    pbf.add_argument("--start", default=None, help="起始日期 YYYY-MM-DD")
    pbf.add_argument("--end", default=None, help="结束日期 YYYY-MM-DD")
    pbf.add_argument("--dates", type=str, nargs="+", help="指定日期列表")
    pbf.add_argument("--dry-run", action="store_true", help="只列出要处理的日期")
    pbf.set_defaults(handler=_cmd_backfill)

    # ═══ Full Compare ══════════════════════════════════════════
    pfc = sub.add_parser("full-compare", help="全面因子对比（我方 vs 商业 CSV），含 Markdown 报告")
    pfc.add_argument("--date", default="2026-04-29", help="日期 YYYY-MM-DD")
    pfc.add_argument("--tolerance", type=float, default=0.01, help="匹配容差")
    pfc.add_argument("--output", default=None, help="报告输出路径")
    pfc.set_defaults(handler=_cmd_full_compare)

    # ═══ Audit ════════════════════════════════════════════════
    pa = sub.add_parser("audit", help="因子审计：验证注册/别名/parquet 状态")
    pa.add_argument("--date", default="2026-04-29", help="日期 YYYY-MM-DD")
    pa.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pa.set_defaults(handler=_cmd_audit)

    # ═══ Verify Mapping ═══════════════════════════════════════
    pvm = sub.add_parser("verify-mapping", help="单日因子映射验证")
    pvm.add_argument("--date", default="2026-04-29", help="日期 YYYY-MM-DD")
    pvm.set_defaults(handler=_cmd_verify_mapping)

    # ═══ Verify Data Quality ══════════════════════════════════
    pvdq = sub.add_parser("verify-data-quality", help="财报数据质量验证：缓存分析 + API 交叉验证")
    pvdq.add_argument("--symbols", type=int, default=90, help="采样股票数量")
    pvdq.add_argument("--tolerance", type=float, default=0.05, help="比对容差")
    pvdq.add_argument("--tables", nargs="+", choices=["income", "balance", "cashflow"],
                      default=["income", "balance", "cashflow"])
    pvdq.add_argument("--output", type=str, default=None, help="报告输出路径")
    pvdq.set_defaults(handler=_cmd_verify_data_quality)

    # ═══ Comprehensive Validation ═════════════════════════════
    pcv = sub.add_parser("comprehensive-validate", help="全面验证: 跨日稳定性 + IC + 分布对比")
    pcv.add_argument("--date1", default="2026-04-28", help="第一天 YYYY-MM-DD")
    pcv.add_argument("--date2", default="2026-04-29", help="第二天 YYYY-MM-DD")
    pcv.add_argument("--json", action="store_true", help="输出 JSON")
    pcv.set_defaults(handler=_cmd_comprehensive_validation)

    # ═══ Sequential Backfill ══════════════════════════════════
    psb = sub.add_parser("sequential-backfill", help="顺序回填因子: FactorComputer 逐日期计算")
    psb.add_argument("--dates", type=str, nargs="+", help="指定日期列表")
    psb.add_argument("--no-preload", action="store_true", help="不预加载 SessionDataSource")
    psb.set_defaults(handler=_cmd_sequential_backfill)

    # ═══ Batch Backfill ═══════════════════════════════════════
    pbb = sub.add_parser("batch-backfill", help="分批回填因子: 按股票分批处理降低内存")
    pbb.add_argument("--start", default="2026-02-08", help="起始日期")
    pbb.add_argument("--end", default="2026-05-08", help="结束日期")
    pbb.add_argument("--batch-size", type=int, default=200, help="每批股票数")
    pbb.set_defaults(handler=_cmd_batch_backfill)

    # ═══ Backfill Financial ══════════════════════════════════
    pbfi = sub.add_parser("backfill-financial", help="回填缺失的财务因子")
    pbfi.add_argument("--date", default=None, help="单个日期 YYYY-MM-DD")
    pbfi.add_argument("--dry-run", action="store_true", help="只预览，不执行")
    pbfi.set_defaults(handler=_cmd_backfill_financial)

    # ═══ Vectorized Financial ════════════════════════════════
    pvf = sub.add_parser("vectorized-financial", help="向量化计算财务因子(TTM/growth/ratio)")
    pvf.add_argument("--date", default="2026-04-29", help="日期或起始日期")
    pvf.add_argument("--all-dates", action="store_true", help="处理所有日期")
    pvf.add_argument("--dry-run", action="store_true", help="只预览")
    pvf.set_defaults(handler=_cmd_vectorized_financial)

    # ═══ Verify Cleaning ═════════════════════════════════════
    pvc = sub.add_parser("verify-cleaning", help="因子清洗验证: 清洗前后相关性对比")
    pvc.add_argument("--date", default="2026-04-29", help="日期 YYYY-MM-DD")
    pvc.add_argument("--no-clean", action="store_true", help="跳过商业端清洗")
    pvc.add_argument("--json", action="store_true", help="输出 JSON")
    pvc.set_defaults(handler=_cmd_verify_cleaning)
