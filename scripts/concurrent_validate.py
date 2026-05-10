"""
并发因子验证脚本 — 用 multiprocessing 并行跑多个日期的 factor validate

Usage:
    python scripts/concurrent_validate.py --dates 2025-04-01 2025-04-02 2025-04-03
    python scripts/concurrent_validate.py --start 2025-04-01 --end 2025-04-10 --workers 4
    python scripts/concurrent_validate.py --all-april 2025
"""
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("concurrent_validate")

PROJECT_ROOT = Path(__file__).parent.parent


def _get_trading_days(start: str, end: str) -> list[str]:
    """从 DuckDB 查询 stock_daily 获取交易日列表"""
    import duckdb
    base = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
    if not base.exists():
        logger.warning("stock_daily cache not found, generating calendar range")
        import pandas as pd
        return pd.bdate_range(start=start, end=end).strftime("%Y-%m-%d").tolist()
    con = duckdb.connect()
    rows = con.execute(f"""
        SELECT DISTINCT date::VARCHAR
        FROM '{base}/**/*.parquet'
        WHERE date >= '{start}' AND date <= '{end}'
        ORDER BY date
    """).fetchall()
    con.close()
    return [r[0] for r in rows]


def _parse_report(text: str) -> dict:
    issues = 0
    status = "?"
    for line in text.splitlines():
        m = re.search(r"issues:\s*(\d+)", line)
        if m:
            issues = int(m.group(1))
        if "Status:" in line:
            status = line.split("Status:")[-1].strip()
    return {"issues": issues, "status": status, "raw": text}


def _validate_one(date: str, random: int = 20, timeout: int = 300) -> dict:
    """对单个日期跑 factor eval validate，返回结果 dict。"""
    t0 = time.time()
    cmd = [
        sys.executable, "-W", "ignore", "-m", "analysis_v2.cli",
        "factor", "eval", "validate",
        "--random", str(random),
        "--date", date,
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            cwd=str(PROJECT_ROOT),
        )
        elapsed = time.time() - t0
        stdout = result.stdout.strip()
        ok = result.returncode == 0
        data = _parse_report(stdout) if stdout else {}
        if not ok:
            data["error"] = result.stderr.strip() or "non-zero exit"
        return {
            "date": date,
            "elapsed": round(elapsed, 1),
            "ok": ok,
            "data": data,
        }
    except subprocess.TimeoutExpired:
        return {"date": date, "elapsed": round(time.time() - t0, 1), "ok": False, "data": {"error": "TIMEOUT"}}
    except Exception as e:
        return {"date": date, "elapsed": round(time.time() - t0, 1), "ok": False, "data": {"error": str(e)}}


def main():
    parser = argparse.ArgumentParser(description="并发因子验证")
    parser.add_argument("--dates", nargs="+", help="日期列表 YYYY-MM-DD")
    parser.add_argument("--start", help="起始日期")
    parser.add_argument("--end", help="结束日期")
    parser.add_argument("--random", type=int, default=20, help="每日期随机因子数")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4, help="并发进程数（默认=CPU核数）")
    parser.add_argument("--timeout", type=int, default=600, help="单日期超时秒数")
    args = parser.parse_args()

    # 解决 dates
    if args.dates:
        dates = args.dates
    elif args.start and args.end:
        dates = _get_trading_days(args.start, args.end)
    else:
        # 默认: 跑最近 5 个交易日
        import datetime
        today = datetime.date.today()
        dates = _get_trading_days(
            (today - datetime.timedelta(days=10)).isoformat(),
            today.isoformat(),
        )[-5:]

    if not dates:
        logger.error("No trading dates found")
        sys.exit(1)

    logger.info("Dates to validate: %s", dates)
    logger.info("Workers: %d, Random factors per date: %d", args.workers, args.random)

    t_all = time.time()
    results = []

    with multiprocessing.Pool(args.workers) as pool:
        tasks = [(d, args.random, args.timeout) for d in dates]
        for r in pool.starmap(_validate_one, tasks):
            results.append(r)
            status = "OK" if r.get("ok") else "FAIL"
            meta = r.get("data", {})
            iss = meta.get("issues") if isinstance(meta, dict) else "?"
            meta_str = f"issues={iss}" if iss is not None else "?"
            logger.info("  %s  %s  %4.1fs  %s", status, r["date"], r["elapsed"], meta_str)

    total = time.time() - t_all

    ok_count = sum(1 for r in results if r.get("ok"))
    fail_count = sum(1 for r in results if not r.get("ok"))
    issues_total = 0
    for r in results:
        d = r.get("data", {})
        if isinstance(d, dict) and d.get("issues") is not None:
            issues_total += d["issues"]

    print(f"\n{'='*60}")
    print(f"  并发验证完成: {len(results)} 日期, {ok_count} OK, {fail_count} FAIL, 总计 {total:.0f}s")
    print(f"  总问题数: {issues_total}")
    print(f"{'='*60}")

    if fail_count > 0:
        print("\n失败的日期:")
        for r in results:
            if not r.get("ok"):
                err = r.get("data", {})
                if isinstance(err, dict):
                    err_str = err.get("error") or err.get("raw", "")[:120] or "?"
                else:
                    err_str = str(err)[:120]
                print(f"  {r['date']}: {err_str}")
        sys.exit(1)


if __name__ == "__main__":
    main()
