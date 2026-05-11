"""Factor CLI — validate commands: default, concurrent, mapping, quality, cleaning, comprehensive."""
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
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


# ═══ setup mock env ═════════════════════════════════════════


def _setup_mock_env() -> None:
    """Set up mock environment for external dependencies (talib, scipy)."""
    from unittest.mock import MagicMock

    talib_wrapper_mod = MagicMock()
    talib_wrapper_mod._TALIB_AVAILABLE = False
    talib_wrapper_mod.__all__ = []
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


# ═══ validate default ═══════════════════════════════════════


def _cmd_validate(args: argparse.Namespace) -> int:
    mode = getattr(args, "mode", "auto")

    if mode == "mock":
        _setup_mock_env()

    if args.stability:
        try:
            from analysis_v2.factor_compute.validation.stability_audit import run_stability_audit
            print(run_stability_audit())
            return 0
        except ImportError:
            print("Warning: stability audit module not available. Skipping.")
            return 1
    if args.api:
        try:
            from analysis_v2.factor_compute.validation.api_audit import run_api_audit
            print(run_api_audit())
            return 0
        except ImportError:
            print("Warning: API audit module not available. Skipping.")
            return 1
    try:
        from analysis_v2.factor_compute.validation.factor_validator import run_validation

        report = run_validation(
            random_count=args.random or 20,
            date_count=args.dates or 3,
            date=getattr(args, "date", None),
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(report)
    except ImportError:
        print("Warning: factor validation module not available.")
        print("  Try: analysis-v2 factor list  (to verify factor registry)")
        return 1
    return 0


# ═══ validate concurrent ═══════════════════════════════════


def _get_trading_days(start: str, end: str) -> list[str]:
    """从 DuckDB 获取交易日列表"""
    try:
        base = (
            Path(__file__)
            .resolve()
            .parent.parent.parent.parent
            / "data_cache"
            / "market_data"
            / "daily"
            / "stock_daily"
        )
        if not base.exists():
            logger.warning("stock_daily cache not found, generating calendar range")
            return pd.bdate_range(start=start, end=end).strftime("%Y-%m-%d").tolist()
        import duckdb
        with duckdb.connect() as con:
            rows = con.execute(
                """
                SELECT DISTINCT date::VARCHAR
                FROM read_parquet(?)
                WHERE date >= ? AND date <= ?
                ORDER BY date
                """,
                [str(base / "**" / "*.parquet"), start, end],
            ).fetchall()
        return [r[0] for r in rows]
    except ImportError:
        logger.warning("duckdb not available, generating calendar range")
        return pd.bdate_range(start=start, end=end).strftime("%Y-%m-%d").tolist()


def _validate_one_date(date: str, random: int, timeout: int) -> dict:
    """单日期验证 worker — 子进程调用 CLI"""
    t0 = time.time()
    cmd = [
        sys.executable,
        "-W", "ignore",
        "-m", "analysis_v2.cli",
        "factor", "eval", "validate",
        "--random", str(random),
        "--date", date,
    ]
    proj_root = Path(__file__).resolve().parent.parent.parent.parent
    try:
        result = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=timeout,
            cwd=str(proj_root),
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
            "date": date, "elapsed": round(elapsed, 1), "ok": ok,
            "issues": issues, "status": status,
            "error": None if ok else (result.stderr.strip() or "non-zero exit"),
        }
    except subprocess.TimeoutExpired:
        return {
            "date": date, "elapsed": round(time.time() - t0, 1),
            "ok": False, "issues": 0, "status": "?", "error": "TIMEOUT",
        }
    except Exception as e:
        return {
            "date": date, "elapsed": round(time.time() - t0, 1),
            "ok": False, "issues": 0, "status": "?", "error": str(e),
        }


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

    print(f"\n{'=' * 60}")
    print(f"  并发验证完成: {len(results)} 日期, {ok_count} OK, {fail_count} FAIL, 总计 {total:.0f}s")
    print(f"  总问题数: {issues_total}")
    print(f"{'=' * 60}")

    if fail_count > 0:
        print("\n失败的日期:")
        for r in results:
            if not r.get("ok"):
                err = r.get("error") or "?"
                print(f"  {r['date']}: {err}")
        return 1
    return 0


# ═══ validate mapping ══════════════════════════════════════


def _cmd_verify_mapping(args: argparse.Namespace) -> int:
    import os

    import numpy as np

    date_str = args.date
    comm_path = f"data_cache/ml_data/factors/{date_str[:4]}/factors_{date_str.replace('-', '')}.csv"
    our_path = f"data_cache/factors/{date_str[:4]}/{date_str}/factors.parquet"

    if not os.path.exists(comm_path):
        print(f"Commercial data not found for {date_str}")
        return 1
    if not os.path.exists(our_path):
        print(f"Our data not found for {date_str}")
        return 1

    comm = pd.read_csv(comm_path)
    comm["symbol"] = (
        comm["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")
    )
    our = pd.read_parquet(our_path)

    common_stocks = set(comm["symbol"]) & set(our["symbol"])
    print(f"Date: {date_str}")
    print(f"Commercial: {comm.shape[0]} stocks, {comm.shape[1]} cols")
    print(f"Ours:       {our.shape[0]} stocks, {our.shape[1]} cols")
    print(f"Common:     {len(common_stocks)}")
    print()

    our_cols = set(our.columns) - {"date", "symbol"}
    comm_cols = set(comm.columns) - {
        "instrument", "trade_date", "symbol",
        "is_suspended", "is_st", "risk_flag",
        "future_return_1d", "label",
    }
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
    print(
        f"{'Factor':<30s} {'N':>5s} {'Exact':>6s} {'Near':>5s} "
        f"{'Diff':>5s} {'Exact%':>6s} {'RelDiff':>8s}"
    )
    print("-" * 70)
    for r in results:
        print(
            f"{r['factor']:<30s} {r['n']:>5d} {r['exact']:>6d} {r['near']:>5d} "
            f"{r['diff']:>5d} {r['exact_pct']:>5.1%} {r['mean_rd']:>8.4f}"
        )

    total_n = sum(r["n"] for r in results)
    total_exact = sum(r["exact"] for r in results)
    if total_n > 0:
        print(f"\nTotal: {total_n} points, exact: {total_exact} ({total_exact / total_n * 100:.1f}%)")
    return 0


# ═══ validate quality ══════════════════════════════════════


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
            for field, rate in sorted(result["field_agreement"][table].items(), key=lambda x: x[1], reverse=True)[:10]:
                print(f"    {field}: {rate}%")

    print()
    return 0


# ═══ validate cleaning ═════════════════════════════════════


def _cmd_verify_cleaning(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.data_quality.verify import run_factor_cleaning_verification
    except ImportError:
        print("Error: data_quality.verify module not available")
        return 1

    result = run_factor_cleaning_verification(date=args.date, clean=not args.no_clean)
    print(f"\n=== Factor Cleaning Verification: {result['date']} ===")
    print(f"Common stocks: {result['n_common_stocks']}, Factors: {result['n_factors']}")
    print(
        f"  PASS: {result['summary']['n_pass']}, WARN: {result['summary']['n_warn']}, "
        f"FAIL: {result['summary']['n_fail']}, BAD: {result['summary']['n_bad']}"
    )

    for group_name, items in result["groups"].items():
        bad = [r for r in items if r["status"] in ("FAIL", "BAD")]
        if bad:
            print(f"\n  {group_name.upper()} — {len(bad)} issues:")
            for r in bad[:10]:
                print(f"    {r['factor']:40s} pearson={r['pearson']:.4f} [{r['status']}]")

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


# ═══ validate comprehensive ════════════════════════════════


def _cmd_comprehensive_validation(args: argparse.Namespace) -> int:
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
    print(
        f"\n1. Cross-day stability: {result['stability']['n_stable']}/{result['stability']['n_factors']} "
        f"({result['stability']['stable_pct']:.1%})"
    )
    print(
        f"2. IC sign agreement: {result['ic']['n_sign_agreement']}/{result['ic']['n_factors']} "
        f"({result['ic']['agreement_pct']:.1%})"
    )
    print(f"3. Distribution matched: {result['distribution']['n_matched']} factors with ρ>0.95")

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


# ═══ Dispatch ══════════════════════════════════════════════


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


# ═══ Register subparsers ════════════════════════════════════


def register(sub: argparse._SubParsersAction) -> None:
    # ── validate ─────────────────────────────────────────────
    pev = sub.add_parser("validate", help="因子校验（--check-type 选择类型）")
    pev.add_argument(
        "--check-type",
        choices=["default", "comprehensive", "mapping", "quality", "cleaning"],
        default="default",
        help="校验类型: default=标准校验, comprehensive=跨日稳定性+IC+分布, "
        "mapping=单日映射验证, quality=财报数据质量, cleaning=清洗前后对比",
    )
    pev.add_argument("--random", type=int, default=20, help="随机因子数 (default)")
    pev.add_argument("--dates", type=int, default=3, help="日期数 (default)")
    pev.add_argument("--stability", action="store_true", help="稳定性审计 (default)")
    pev.add_argument("--api", action="store_true", help="API 审计 (default)")
    pev.add_argument(
        "--mode",
        choices=["mock", "real", "auto"],
        default="auto",
        help="mock=模拟外部依赖, real=真实数据, auto=自动",
    )
    pev.add_argument("--date", default=None, help="日期 YYYY-MM-DD (mapping/cleaning)")
    pev.add_argument("--date1", default="2026-04-28", help="第一天 (comprehensive)")
    pev.add_argument("--date2", default="2026-04-29", help="第二天 (comprehensive)")
    pev.add_argument("--symbols", type=int, default=90, help="采样股票数量 (quality)")
    pev.add_argument("--tolerance", type=float, default=0.05, help="比对容差 (quality)")
    pev.add_argument(
        "--tables",
        nargs="+",
        choices=["income", "balance", "cashflow"],
        default=["income", "balance", "cashflow"],
        help="财报表 (quality)",
    )
    pev.add_argument("--output", type=str, default=None, help="报告输出路径 (quality/cleaning)")
    pev.add_argument("--no-clean", action="store_true", help="跳过商业端清洗 (cleaning)")
    pev.add_argument("--start", type=str, default=None, help="日期范围起始 (用于并发验证)")
    pev.add_argument("--end", type=str, default=None, help="日期范围结束 (用于并发验证)")
    pev.add_argument("--workers", type=int, default=1, help="并发进程数 (默认=1=不并发)")
    pev.set_defaults(handler=_cmd_validate_dispatch)