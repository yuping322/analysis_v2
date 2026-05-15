"""2020全年因子计算 - compute_isolated 单日子进程模式

用法:
    python scripts/debug/run_2020_factors.py

输出: data_cache/factors/2020/YYYY-MM-DD/
只写 2020 年数据。

流程:
1. 每天一个子进程（进程隔离，防内存泄漏）
2. 子进程内初始化 SessionDataSource 缓存（数据目录共享）
3. hot_update=True（每次子进程从磁盘读取，无进程内缓存）
4. 每 10 个交易日打印进度汇总
5. 超时 2 小时/天，超时则跳过并记录

时间预估（基于 benchmark）:
    单日 ~70min（batch 28min + individual 42min+）
    243 天 ≈ 284 小时 ≈ 12 天
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from analysis_v2.core.logging_config import setup_logging

setup_logging(level="INFO")
logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent.parent.parent / "data_cache"
DATA_DIR = str(CACHE_DIR / "market_data")
OUTPUT_YEAR_DIR = CACHE_DIR / "factors" / "2020"
OUTPUT_YEAR_DIR.mkdir(parents=True, exist_ok=True)

# 超时（秒）
PER_DAY_TIMEOUT = 7200  # 2h


def _get_2020_dates() -> list[str]:
    import duckdb

    base = str(Path(DATA_DIR) / "daily" / "stock_daily")
    con = duckdb.connect()
    rows = con.execute(
        f"""
        SELECT DISTINCT date
        FROM '{base}/**/*.parquet'
        WHERE date >= '2020-01-01' AND date <= '2020-12-31'
        ORDER BY date
        """
    ).fetchall()
    con.close()
    return [str(r[0]) for r in rows]


def _get_symbols() -> list[str]:
    from analysis_v2.core.symbols import resolve_symbol_scope

    return resolve_symbol_scope("commercial")


def _run_day(helper_path: str, date: str, sym_file: str, python: str) -> dict:
    """Run single day in subprocess, return timing info."""
    t0 = time.time()
    env = dict(os.environ)
    for k in list(env):
        if k.lower() in ("http_proxy", "https_proxy"):
            env.pop(k, None)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"

    try:
        r = subprocess.run(
            [python, helper_path, date, sym_file],
            check=False,
            capture_output=True,
            text=True,
            timeout=PER_DAY_TIMEOUT,
            env=env,
        )
        elapsed = time.time() - t0
        stdout = r.stdout or ""
        stderr = r.stderr or ""

        # Extract result from stdout (may have DuckDB progress noise)
        result = None
        for line in stdout.strip().split("\n"):
            line = line.strip()
            if line.startswith("{") and '"status"' in line:
                try:
                    result = json.loads(line)
                    break
                except Exception:
                    pass

        if r.returncode != 0:
            return {
                "date": date,
                "status": "failed",
                "rc": r.returncode,
                "elapsed": elapsed,
                "stderr_last": stderr[-1000:],
            }
        if result:
            return {
                "date": date,
                "status": result.get("status", "unknown"),
                "symbols": result.get("symbols", 0),
                "factors": result.get("factors", 0),
                "elapsed": elapsed,
            }
        return {
            "date": date,
            "status": "no_result",
            "elapsed": elapsed,
            "stdout_last": stdout[-500:],
        }
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        return {"date": date, "status": "timeout", "elapsed": elapsed}
    except Exception as e:
        elapsed = time.time() - t0
        return {"date": date, "status": "error", "error": str(e), "elapsed": elapsed}


def _build_helper() -> str:
    code = (
        "import sys, os, json; "
        "os.chdir(%r); sys.path.insert(0, '.'); "
        "date = sys.argv[1]; "
        "sym_file = sys.argv[2]; "
        "syms = [ln.strip() for ln in open(sym_file, encoding='utf-8') if ln.strip()]; "
        "from analysis_v2.core.logging_config import setup_logging; "
        "setup_logging(); "
        "from analysis_v2.factor_compute.data import init_data_source; "
        "from analysis_v2.factor_compute.runner import compute_factors; "
        "init_data_source(%r); "
        "r = compute_factors(date, syms, force=True, hot_update=True); "
        "meta = r.get('meta', {}); "
        "print(json.dumps({'status': r.get('status','error'), "
        "'date': date, "
        "'symbols': meta.get('symbol_count', 0), "
        "'factors': meta.get('factor_count', 0)}), flush=True)"
    ) % (str(Path(__file__).parent.parent.parent), DATA_DIR)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, prefix="factor_2020_"
    ) as f:
        f.write(code)
        return f.name


def main():
    dates = _get_2020_dates()
    symbols = _get_symbols()
    python = sys.executable

    print(f"2020 交易日: {len(dates)}")
    print(f"股票数: {len(symbols)}")
    print(f"输出目录: {OUTPUT_YEAR_DIR}")
    print(f"单日超时: {PER_DAY_TIMEOUT}s ({PER_DAY_TIMEOUT/3600:.1f}h)")
    print()

    # Write symbols file
    sym_file = str(CACHE_DIR / "_isolated_2020_syms.txt")
    with open(sym_file, "w") as f:
        f.writelines(s + "\n" for s in symbols)

    # Build helper script
    helper_path = _build_helper()

    total = len(dates)
    results: list[dict] = []
    summary = {"success": 0, "failed": 0, "timeout": 0, "no_result": 0, "error": 0}

    print(f"{'='*80}")
    print(f"{'日期':<12} {'状态':<12} {'耗时':>8} {'股票':>6} {'因子':>6}")
    print(f"{'='*80}")

    t_all_start = time.time()

    for i, date in enumerate(dates):
        r = _run_day(helper_path, date, sym_file, python)
        results.append(r)

        status = r["status"]
        elapsed = r.get("elapsed", 0)
        syms = r.get("symbols", "-")
        facts = r.get("factors", "-")

        summary[status] = summary.get(status, 0) + 1
        if status == "success":
            summary["success"] += 1

        bar = "█" * min(int(elapsed / 60), 60)
        print(f"{date:<12} {status:<12} {elapsed:>7.0f}s  {syms:>6} {facts:>6} {bar}")

        # Progress summary every 10 days
        if (i + 1) % 10 == 0:
            t_elapsed = time.time() - t_all_start
            avg = t_elapsed / (i + 1)
            remaining = avg * (total - i - 1)
            done_pct = (i + 1) / total * 100
            print(
                f"  -- Progress: {i+1}/{total} ({done_pct:.1f}%) | "
                f"Avg: {avg/60:.1f}min/day | "
                f"ETA: {remaining/3600:.1f}h | "
                f"Success: {summary['success']}"
            )
            print(f"{'='*80}")

    t_all = time.time() - t_all_start

    # Cleanup
    os.unlink(helper_path)
    if os.path.exists(sym_file):
        os.unlink(sym_file)

    # Final summary
    print()
    print(f"{'='*80}")
    print(f"总计: {total} 天 | 成功: {summary['success']} | 失败: {summary['failed']} | 超时: {summary['timeout']}")
    print(f"总耗时: {t_all/3600:.1f} 小时")
    print(f"平均每交易日: {t_all/total/60:.1f} 分钟")
    print()

    # Estimate remaining time if incomplete
    if summary["success"] > 0 and summary["success"] < total:
        avg_success = sum(r["elapsed"] for r in results if r["status"] == "success") / max(summary["success"], 1)
        remaining = (total - summary["success"]) * avg_success
        print(f"按成功日均速估算剩余时间: {remaining/3600:.1f} 小时")

    # Save results
    results_file = OUTPUT_YEAR_DIR.parent / "2020_results.json"
    with open(results_file, "w") as f:
        json.dump(
            {
                "summary": summary,
                "total_elapsed_hours": t_all / 3600,
                "avg_per_day_minutes": t_all / total / 60,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"结果已保存: {results_file}")
    return 0 if summary["success"] == total else 1


if __name__ == "__main__":
    sys.exit(main())
