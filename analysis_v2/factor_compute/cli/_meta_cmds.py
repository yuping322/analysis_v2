"""Factor CLI — meta commands: list, cache, series, api, agents, perf, audit."""

from __future__ import annotations

import argparse
import json
import logging

logger = logging.getLogger(__name__)

# Shared helpers from factor_compute/cli/_utils.py
from analysis_v2.factor_compute.cli._utils import (
    _display_width,
    _print_table,
    _to_human,
    _to_json,
    get_cache_status,
    list_available_factors,
    list_categories,
)

# ═══ list ══════════════════════════════════════════════════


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

                out = [
                    {
                        "category": c,
                        "count": len(FactorRegistry.list_factors(category=c)),
                    }
                    for c in cats
                ]
                print(json.dumps(out, indent=2, ensure_ascii=False))
            else:
                print(f"\nFactor categories ({len(cats)}):")
                from analysis_v2.factors import FactorRegistry

                max_w = max(_display_width(c) for c in cats) if cats else 0
                for c in cats:
                    n = len(FactorRegistry.list_factors(category=c))
                    print(
                        f"  {c}{' ' * max(0, max_w - _display_width(c))}  {n} factors"
                    )
            return 0
        df = list_available_factors(category=args.category)
        if df.empty:
            print("No factors found")
            return 0
        if args.json:
            print(df.to_json(orient="records", indent=2, force_ascii=False))
        else:
            print(f"\nAvailable factors ({len(df)}):")
            for cat, group in df.groupby("category"):
                print(f"\n  [{cat}] ({len(group)} factors)")
                _print_table(group[["factor", "factor_intro", "category"]])
        return 0
    except ImportError as e:
        print(f"Error: factor listing module not available: {e}")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


# ═══ cache ══════════════════════════════════════════════════


def _cmd_cache(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.core.config import FACTOR_CACHE_DIR

        if args.status or (not args.date and not args.start and not args.end):
            df = get_cache_status(date=args.date)
            if df.empty:
                print("No cached data")
                return 0
            if args.json:
                from analysis_v2.factor_compute.cli._utils import read_cached_factors
            else:
                from analysis_v2.factor_compute.cli._utils import read_cached_factors

                print(
                    f"\nCache: {FACTOR_CACHE_DIR}  Dates: {len(df)}  "
                    f"Range: {df.iloc[0]['date']} ~ {df.iloc[-1]['date']}"
                )
                _print_table(df)
            return 0

        from analysis_v2.factor_compute.cli._utils import (
            read_cached_factors,
            read_cached_range,
        )

        symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
        factors = [f.strip() for f in args.factors.split(",")] if args.factors else None
        if args.date:
            result = read_cached_factors(args.date, symbols=symbols, factors=factors)
        elif args.start and args.end:
            result = read_cached_range(args.start, args.end, symbols=symbols)
        else:
            print("Error: specify --date or --start + --end")
            return 1
        if isinstance(result, int):
            return result
        if args.json:
            print(_to_json(result))
        else:
            _to_human(result, "Cached Factors")
        return 0
    except ImportError as e:
        print(f"Error: cache module not available: {e}")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


# ═══ series ════════════════════════════════════════════════


def _cmd_series(args: argparse.Namespace) -> int:
    from analysis_v2.data.router import set_default_timeout
    from analysis_v2.factor_compute.cli._utils import read_single_factor

    if hasattr(args, "timeout") and args.timeout:
        set_default_timeout(float(args.timeout))
    result = read_single_factor(args.name, args.symbol, args.end, args.count)
    if args.json:
        print(_to_json(result))
    else:
        _to_human(result, f"Series: {args.name} @ {args.symbol}")
    return 0


# ═══ api ════════════════════════════════════════════════════


def _cmd_api(args: argparse.Namespace) -> int:
    from analysis_v2.factor_compute.cli._utils import read_factors_by_api

    symbols = [s.strip() for s in args.symbols.split(",")]
    factors = [f.strip() for f in args.factors.split(",")]
    if not symbols or not factors:
        print("Error: --symbols and --factors required")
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


# ═══ agents ════════════════════════════════════════════════


DEFAULT_AGENT_STOCKS = [
    "000001.SZ",
    "000002.SZ",
    "600000.SH",
    "000858.SZ",
    "600519.SH",
    "000651.SZ",
    "600036.SH",
    "601318.SH",
    "600276.SH",
    "601166.SH",
    "000333.SZ",
    "600900.SH",
    "601398.SH",
    "601288.SH",
    "600028.SH",
    "601012.SH",
    "600309.SH",
    "600887.SH",
    "601088.SH",
    "601899.SH",
]

DEFAULT_AGENT_FACTORS = [
    "ma_5",
    "ma_10",
    "ma_20",
    "rsi_6",
    "rsi_14",
    "macd_dif",
    "macd_dea",
    "boll_up",
    "atr_14",
    "volume_ratio",
]


def _cmd_agents_run_internal(args: argparse.Namespace) -> int:
    """Run agents (shared impl for sync and background paths)."""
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
    print(
        f"股票数: {len(stocks)}只 ({num_agents} agents × {stocks_per_agent} 只/agent)"
    )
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

    batches = [
        stocks[i : i + stocks_per_agent]
        for i in range(0, len(stocks), stocks_per_agent)
    ]
    all_results = []

    def compute_batch_agent(stock_codes: list, agent_id: int) -> list:
        import time as _tm

        from analysis_v2.data import _ensure_initialized
        from analysis_v2.factor_compute.computer import FactorComputer

        _start = _tm.time()
        _results = []

        try:
            _ensure_initialized()
            computer = FactorComputer(factor_names=factors, lookback_days=100)
            for i, stock_code in enumerate(stock_codes):
                _st = _tm.time()
                print(
                    f"[Agent-{agent_id}] 计算 {stock_code} ({i + 1}/{len(stock_codes)})..."
                )
                try:
                    result = computer.compute(date_str, [stock_code])
                    elapsed = _tm.time() - _st
                    if result.df.empty:
                        print(
                            f"[Agent-{agent_id}] {stock_code} - 空数据 ({elapsed:.1f}s)"
                        )
                        _results.append(
                            {
                                "agent_id": agent_id,
                                "stock": stock_code,
                                "status": "empty",
                                "elapsed": elapsed,
                            }
                        )
                        continue
                    stock_row = result.df[result.df["symbol"] == stock_code]
                    factor_values = {}
                    if not stock_row.empty:
                        for factor in factors:
                            if factor in stock_row.columns:
                                val = stock_row[factor].iloc[0]
                                if val is not None and not (
                                    hasattr(val, "isna") and val.isna()
                                ):
                                    factor_values[factor] = float(val)
                                else:
                                    factor_values[factor] = None
                            else:
                                factor_values[factor] = None
                    na_count = sum(1 for v in factor_values.values() if v is None)
                    print(
                        f"[Agent-{agent_id}] {stock_code} 完成 - {len(result.df.columns)}列 {na_count}个N/A ({elapsed:.1f}s)"
                    )
                    _results.append(
                        {
                            "agent_id": agent_id,
                            "stock": stock_code,
                            "status": "success",
                            "elapsed": elapsed,
                            "factors": factor_values,
                            "errors": result.errors[:3] if result.errors else [],
                            "total_cols": len(result.df.columns),
                        }
                    )
                except Exception as e:
                    elapsed = _tm.time() - _st
                    print(f"[Agent-{agent_id}] {stock_code} 失败: {e} ({elapsed:.1f}s)")
                    _results.append(
                        {
                            "agent_id": agent_id,
                            "stock": stock_code,
                            "status": "error",
                            "elapsed": elapsed,
                            "error": str(e),
                        }
                    )
        except ImportError as e:
            print(f"[Agent-{agent_id}] 导入失败: {e}")
            for stock_code in stock_codes:
                _results.append(
                    {
                        "agent_id": agent_id,
                        "stock": stock_code,
                        "status": "error",
                        "elapsed": 0,
                        "error": f"ImportError: {e}",
                    }
                )
        except Exception as e:
            print(f"[Agent-{agent_id}] 初始化失败: {e}")
            for stock_code in stock_codes:
                _results.append(
                    {
                        "agent_id": agent_id,
                        "stock": stock_code,
                        "status": "error",
                        "elapsed": 0,
                        "error": str(e),
                    }
                )
        return _results

    overall_start = time.time()

    with ThreadPoolExecutor(max_workers=num_agents) as executor:
        futures = {
            executor.submit(compute_batch_agent, batch, i): i
            for i, batch in enumerate(batches)
        }
        for future in as_completed(futures, timeout=timeout):
            agent_id = futures[future]
            try:
                all_results.extend(future.result(timeout=timeout))
            except FutureTimeout:
                print(f"[Agent-{agent_id}] 批次超时 (>{timeout}s)")
                for stock in batches[agent_id]:
                    all_results.append(
                        {
                            "agent_id": agent_id,
                            "stock": stock,
                            "status": "timeout",
                            "elapsed": timeout,
                            "error": f"timeout > {timeout}s",
                        }
                    )
            except Exception as e:
                print(f"[Agent-{agent_id}] 批次执行失败: {e}")
                for stock in batches[agent_id]:
                    all_results.append(
                        {
                            "agent_id": agent_id,
                            "stock": stock,
                            "status": "error",
                            "elapsed": 0,
                            "error": str(e),
                        }
                    )

    overall_elapsed = time.time() - overall_start

    print("\n" + "=" * 70)
    print("执行结果汇总")
    print("=" * 70)
    success_count = sum(1 for r in all_results if r["status"] == "success")
    error_count = sum(1 for r in all_results if r["status"] == "error")
    empty_count = sum(1 for r in all_results if r["status"] == "empty")
    timeout_count = sum(1 for r in all_results if r["status"] == "timeout")
    print(
        f"\n成功: {success_count}  失败: {error_count}  空数据: {empty_count}  超时: {timeout_count}"
    )
    print(f"总耗时: {overall_elapsed:.1f}s")
    print(f"平均每只: {overall_elapsed / len(all_results):.1f}s")

    na_by_factor = dict.fromkeys(factors, 0)
    for r in all_results:
        if r["status"] == "success" and "factors" in r:
            for f, v in r["factors"].items():
                if v is None:
                    na_by_factor[f] += 1
    print("\n各因子N/A统计:")
    for f, na_count in sorted(na_by_factor.items(), key=lambda x: -x[1]):
        print(f"  {f}: {na_count}个N/A ({na_count / len(all_results) * 100:.1f}%)")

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
        icon = {"success": "✓", "error": "✗", "empty": "?", "timeout": "⏱"}.get(
            r["status"], "?"
        )
        print(
            f"  {icon} Agent-{r['agent_id']} {r['stock']}: {r['status']} ({r.get('elapsed', 0):.1f}s)"
        )
        if r["status"] == "success" and r.get("factors"):
            na_vals = [f for f, v in r["factors"].items() if v is None]
            print(f"      N/A: {na_vals}" if na_vals else "      10因子全部有值")

    return 0 if success_count > 0 else 1


def _run_agents_impl(**kwargs) -> int:
    """Run agents from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_agents_run_internal(ns)


def _cmd_agents_run(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        agent_timeout = args.timeout
        task_id = submit_callable(
            name="factor:agents-run",
            fn=_run_agents_impl,
            kwargs={
                "date": args.date,
                "stocks": args.stocks,
                "agents": args.agents,
                "stocks_per_agent": args.stocks_per_agent,
                "timeout": agent_timeout,
            },
            timeout=max(agent_timeout, 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_agents_run_internal(args)


# ═══ perf ════════════════════════════════════════════════════


def _cmd_perf_internal(args: argparse.Namespace) -> int:
    """Benchmark (shared impl for sync and background paths)."""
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

    symbols_file = CACHE_DIR.parent / "analysis_v2" / "core" / "all_symbols.txt"
    if symbols_file.exists():
        all_syms = [
            s.strip() for s in symbols_file.read_text().splitlines() if s.strip()
        ]
    else:
        all_syms = ["000001.SZ", "000002.SZ", "600000.SH", "000858.SZ", "600519.SH"]
    symbols = all_syms[: args.stocks]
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

    # Init data source
    t0 = time.time()
    base_ds = StorageDataSource(data_dir)
    session = SessionDataSource(base_ds, symbols, end_date=TEST_DATE)
    DataSourceContext.set_data_source(session)
    init_time = time.time() - t0
    print(f"\nData source init: {init_time:.2f}s")

    # Data load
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

    # Batch compute
    print(f"\n[2] Batch compute ({batch_count} factors)...")
    t_batch = time.time()
    try:
        batch_computer = FactorComputer(
            factor_names=[
                f
                for f in _BATCH_COMPUTABLE_FACTORS
                if not f.startswith("raw_")
                and f not in ("close", "open", "high", "low", "volume", "amount")
            ],
        )
        batch_result = batch_computer.compute(TEST_DATE, symbols)
        batch_elapsed = time.time() - t_batch
        batch_ok = sum(1 for e in batch_result.errors) == 0
        n_batch_cols = (
            len([c for c in batch_result.df.columns if c not in ("date", "symbol")])
            if not batch_result.df.empty
            else 0
        )
        print(f"  Result: {n_batch_cols} cols, {len(batch_result.errors)} errors")
        print(
            f"  Time: {batch_elapsed:.2f}s  ({batch_elapsed / batch_count * 1000:.1f}ms/factor)"
        )
    except Exception as e:
        batch_elapsed = time.time() - t_batch
        print(f"  FAILED: {e}")
        print(f"  Time (before failure): {batch_elapsed:.2f}s")
        batch_ok = False
        n_batch_cols = 0

    # FR factors sample
    batch_cats = {"technical", "volume", "momentum", "volatility", "return_derived"}
    all_fr = FactorRegistry.list_factors()
    fr_only = [f for f in all_fr if FactorRegistry.get(f).category not in batch_cats]
    fr_only = [
        f
        for f in fr_only
        if not f.startswith("alpha")
        and not f.startswith("ai_")
        and not f.startswith("qlib_")
    ]
    fr_sample = fr_only[: args.fr_samples]

    print(f"\n[3] FR factors sample ({len(fr_sample)} factors)...")
    t_fr = time.time()
    try:
        fr_computer = FactorComputer(factor_names=fr_sample)
        fr_result = fr_computer.compute(TEST_DATE, symbols)
        fr_elapsed = time.time() - t_fr
        n_fr_cols = (
            len([c for c in fr_result.df.columns if c not in ("date", "symbol")])
            if not fr_result.df.empty
            else 0
        )
        print(f"  Result: {n_fr_cols} cols, {len(fr_result.errors)} errors")
        print(
            f"  Time: {fr_elapsed:.2f}s  ({fr_elapsed / len(fr_sample) * 1000:.1f}ms/factor)"
        )
    except Exception as e:
        fr_elapsed = time.time() - t_fr
        print(f"  FAILED: {e}")
        n_fr_cols = 0

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    if batch_ok:
        batch_est = batch_elapsed
        print(
            f"  Batch factors ({batch_count}): {batch_elapsed:.1f}s total, "
            f"{batch_elapsed / batch_count * 1000:.1f}ms avg"
        )
    else:
        batch_est = 0
        print("  Batch factors: FAILED")

    if fr_elapsed > 0 and len(fr_sample) > 0:
        fr_est = (fr_elapsed / len(fr_sample)) * len(fr_only)
        print(
            f"  FR factors ({len(fr_only)} excl. batch): ~{fr_est:.1f}s estimated "
            f"({fr_elapsed / len(fr_sample) * 1000:.1f}ms avg)"
        )
    else:
        fr_est = 0
        print("  FR factors: N/A")

    if batch_est > 0 and fr_est > 0:
        total_est = batch_est + fr_est
        ratio = fr_est / batch_est
        print(f"\n  Total estimated: {total_est:.1f}s ({total_est / 60:.1f}min)")
        print(f"  FR/Batch ratio: {ratio:.1f}x")
        if ratio > 5:
            print("  => FR factors are the main bottleneck")
        elif ratio > 2:
            print("  => FR factors are significantly slower")
        else:
            print("  => Both paths are relatively balanced")

    return 0


def _run_perf_impl(**kwargs) -> int:
    """Run perf benchmark from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_perf_internal(ns)


def _cmd_perf(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        task_id = submit_callable(
            name="factor:perf",
            fn=_run_perf_impl,
            kwargs={
                "stocks": args.stocks,
                "date": args.date,
                "fr_samples": args.fr_samples,
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_perf_internal(args)


# ═══ audit ══════════════════════════════════════════════════


def _cmd_audit(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.audit import run_audit
    except ImportError:
        print("Error: audit module not available")
        return 1

    result = run_audit(date_str=args.date)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print("\n" + "=" * 60)
    print("  因子审计报告")
    print("=" * 60)
    kf = result["key_factors"]
    print(f"\n[1] 关键因子注册: {kf['found']}/{kf['found'] + kf['missing']}")
    if kf["missing_names"]:
        print(
            f"    缺失 ({len(kf['missing_names'])}): {', '.join(kf['missing_names'][:10])}"
        )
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
    print(
        f"\n[4] 财务/风险因子注册: {fr['registered']}/{fr['registered'] + fr['not_registered']}"
    )
    if fr["not_registered_names"]:
        print(
            f"    未注册 ({len(fr['not_registered_names'])}): {', '.join(fr['not_registered_names'][:10])}"
        )

    print()
    return 0


# ═══ Register subparsers ════════════════════════════════════


def register(sub: argparse._SubParsersAction) -> None:
    # ── list ─────────────────────────────────────────────────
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
    pl.add_argument("--json", action="store_true", help="输出 JSON")
    pl.set_defaults(handler=_cmd_list)

    # ── agents ───────────────────────────────────────────────
    pa = sub.add_parser("agents", help="并发启动多个子Agent并行计算因子")
    sub_a = pa.add_subparsers(dest="agents_action", required=True)
    pa_run = sub_a.add_parser("run", help="启动多Agent并行计算")
    pa_run.add_argument(
        "--date", type=str, default=None, help="指定日期 (YYYY-MM-DD)，不指定则随机"
    )
    pa_run.add_argument(
        "--stocks",
        type=str,
        default=None,
        help="逗号分隔的股票列表，不指定则使用默认50只",
    )
    pa_run.add_argument(
        "--agents", type=int, default=10, help="并发Agent数 (default: 10)"
    )
    pa_run.add_argument(
        "--stocks-per-agent", type=int, default=5, help="每Agent股票数 (default: 5)"
    )
    pa_run.add_argument(
        "--timeout", type=int, default=300, help="单批次超时秒数 (default: 300)"
    )
    pa_run.add_argument("--background", action="store_true", help="作为后台任务提交（返回 task_id）")
    pa_run.set_defaults(handler=_cmd_agents_run)

    # ── perf ─────────────────────────────────────────────────
    pp = sub.add_parser("perf", help="因子计算性能基准测试")
    pp.add_argument("--stocks", type=int, default=50, help="测试股票数 (default: 50)")
    pp.add_argument(
        "--date", type=str, default=None, help="测试日期 (default: 最近交易日)"
    )
    pp.add_argument(
        "--fr-samples", type=int, default=50, help="FR因子采样数 (default: 50)"
    )
    pp.add_argument("--background", action="store_true", help="作为后台任务提交（返回 task_id）")
    pp.add_argument("--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）")
    pp.set_defaults(handler=_cmd_perf)

    # ── audit ────────────────────────────────────────────────
    pau = sub.add_parser("audit", help="因子审计报告")
    pau.add_argument("--date", type=str, required=True, help="日期 YYYY-MM-DD")
    pau.add_argument("--json", action="store_true", help="输出 JSON")
    pau.set_defaults(handler=_cmd_audit)
